"""Bounded, identifiable evidence. Context text is a frozen snapshot, not a live query."""

import hashlib
import json
import re

from app.guardrails.pii import mask_source
from app.parsers.numbers import numeric_normalizations


def build_context_snapshot(hits: list[dict], max_chars: int, *, normalize_numbers: bool = False) -> dict:
    if max_chars < 256:
        raise ValueError("Context budget must be at least 256 characters")
    sources, seen, duplicates, oversized = [], set(), 0, 0
    seen_ids = set()
    for hit in hits:
        text = hit["text"]
        signature = re.sub(r"\s+", " ", text).strip().casefold()
        if not signature:
            continue
        if signature in seen or hit["chunk_id"] in seen_ids:
            duplicates += 1
            continue
        source = {
            "chunk_id": hit["chunk_id"],
            "document_id": hit["document_id"],
            "page": hit["page"],
            "section": hit["section"],
            "text": text,
            "sku": hit.get("sku"),
            "brand": hit.get("brand"),
        }
        candidate = json.dumps(
            {"sources": [*sources, source]}, ensure_ascii=False, separators=(",", ":")
        )
        if len(candidate) > max_chars:
            oversized += 1
            continue  # Keep whole evidence; never cut a table row or source identifier.
        seen.add(signature)
        seen_ids.add(hit["chunk_id"])
        sources.append(source)
    added, omitted = 0, 0
    if normalize_numbers:
        # Admit raw sources first. Optional annotations must never displace evidence.
        for source in sources:
            annotations = numeric_normalizations(source["text"])
            for index, annotation in enumerate(annotations):
                source.setdefault("numeric_normalizations", []).append(annotation)
                candidate = json.dumps({"sources": sources}, ensure_ascii=False, separators=(",", ":"))
                if len(candidate) > max_chars:
                    source["numeric_normalizations"].pop()
                    if not source["numeric_normalizations"]:
                        del source["numeric_normalizations"]
                    omitted += len(annotations) - index
                    break
                added += 1
    rendered = json.dumps({"sources": sources}, ensure_ascii=False, separators=(",", ":"))
    result = {
        "sources": sources,
        "text": rendered,
        "char_count": len(rendered),
        "max_chars": max_chars,
        "duplicates_removed": duplicates,
        "skipped_for_budget": oversized,
        "sha256": hashlib.sha256(rendered.encode()).hexdigest(),
    }
    if normalize_numbers:
        result.update(numeric_normalization_version=1, numeric_normalizations_added=added,
                      numeric_normalizations_omitted=omitted)
    return result


def claim_fields(card) -> set[str]:
    def escaped(key):
        return key.replace("~", "~0").replace("/", "~1")

    fields = {"/title", "/description"}
    fields.update("/characteristics/" + escaped(key) for key in card.characteristics)
    fields.update(f"/benefits/{index}" for index in range(len(card.benefits)))
    if card.seo.title:
        fields.add("/seo/title")
    if card.seo.description:
        fields.add("/seo/description")
    fields.update(f"/seo/keywords/{index}" for index in range(len(card.seo.keywords)))
    return fields


def claim_values(card) -> dict[str, str]:
    """Resolve only factual paths, excluding sources, confidence and missing fields."""
    data = card.model_dump()
    values = {}
    for path in sorted(claim_fields(card)):
        value = data
        for token in path.split("/")[1:]:
            token = token.replace("~1", "/").replace("~0", "~")
            value = value[int(token)] if isinstance(value, list) else value[token]
        values[path] = value
    return values


def validate_references(
    refs, card, context: dict, existing: dict, *, require_coverage: bool = True
) -> list[str]:
    try:
        rendered_sources = json.loads(context["text"])["sources"]
        checksum = hashlib.sha256(context["text"].encode()).hexdigest()
        if rendered_sources != context["sources"] or checksum != context["sha256"]:
            return ["Saved context snapshot does not match the context sent to the model"]
        version = context.get("numeric_normalization_version")
        if version is not None and (type(version) is not int or version != 1):
            return ["Unsupported numeric normalization version"]
        for source in rendered_sources:
            if "numeric_normalizations" in source:
                actual = source["numeric_normalizations"]
                expected = numeric_normalizations(source["text"])
                if (version != 1 or not isinstance(actual, list)
                        or actual != expected[:len(actual)]):
                    return ["Numeric normalizations do not match the source text"]
    except (ValueError, KeyError, TypeError):
        return ["Malformed saved retrieval context"]
    visible = {source["chunk_id"]: source for source in rendered_sources}
    fields, covered, errors = claim_fields(card), set(), []
    if not refs:
        errors.append("No source references were returned")
    for ref in refs:
        source = visible.get(ref.chunk_id)
        stored = existing.get(ref.chunk_id)
        valid = True
        if stored is None:
            errors.append(f"Unknown chunk_id: {ref.chunk_id}")
            valid = False
        if source is None:
            errors.append(f"Chunk was not in supplied context: {ref.chunk_id}")
            valid = False
        if source is not None and stored is not None:
            if "source_digests" in context:
                digest = evidence_digest(stored)
                if digest != context["source_digests"].get(ref.chunk_id):
                    errors.append(f"Source changed since retrieval: {ref.chunk_id}")
                    valid = False
                stored, _ = mask_source(stored)
            if source["text"] != stored["text"]:
                errors.append(f"Source changed since retrieval: {ref.chunk_id}")
                valid = False
            for key in ["document_id", "page", "section"]:
                value = getattr(ref, key)
                if stored[key] != source[key] or (value is not None and value != source[key]):
                    errors.append(f"Incorrect {key} for source {ref.chunk_id}")
                    valid = False
            if ref.quote is not None:

                def normalize(text):
                    return re.sub(r"\s+", " ", text).strip().casefold()

                if normalize(ref.quote) not in normalize(source["text"]):
                    errors.append(f"Quote not present in context source: {ref.chunk_id}")
                    valid = False
        if not ref.fields:
            errors.append(f"No claim fields assigned to source: {ref.chunk_id}")
            valid = False
        for field in ref.fields:
            if field not in fields:
                errors.append(f"Unknown claim field: {field}")
                valid = False
        if valid:
            covered.update(ref.fields)
    if require_coverage:
        errors.extend(f"No verified citation for {field}" for field in sorted(fields - covered))
    return errors


def evidence_digest(source: dict) -> str:
    fields = [source.get(key) for key in ("text", "document_id", "page", "section", "sku", "brand")]
    return hashlib.sha256(json.dumps(fields, ensure_ascii=False).encode()).hexdigest()



def build_context(hits: list[dict], max_chars: int = 8000, *, normalize_numbers=False):
    """Support both stored source records and metadata-based retrieval records."""
    if not hits or all("document_id" in hit for hit in hits):
        return build_context_snapshot(hits, max_chars, normalize_numbers=normalize_numbers)
    if max_chars < 256:
        raise ValueError("Context budget must be at least 256 characters")
    pieces, seen = [], set()
    for hit in hits:
        safe, _ = mask_source(hit)
        if safe["chunk_id"] in seen:
            continue
        metadata = safe.get("metadata", {})
        header = " | ".join(str(x) for x in (safe["chunk_id"], safe.get("filename"),
                                             metadata.get("page"), metadata.get("section"))
                            if x is not None)
        piece = "[" + header + "]\n" + safe["text"]
        if len("\n\n".join([*pieces, piece])) > max_chars:
            continue
        pieces.append(piece)
        seen.add(safe["chunk_id"])
    return "\n\n".join(pieces)


def context_chunk_ids(context) -> set[str]:
    if isinstance(context, dict):
        return {source["chunk_id"] for source in context.get("sources", [])}
    return set(re.findall(r"^\[([^\s|\]]+)", context, re.M))
