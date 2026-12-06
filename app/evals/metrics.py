"""Deterministic metrics against the supplied golden dataset."""

import re
import unicodedata

from app.rag.context import validate_references
from app.schemas import CardDraft


def normalize(value: str) -> str:
    value = unicodedata.normalize("NFKC", str(value)).casefold().replace("ё", "е")
    value = re.sub(r"(?<=\d),(?=\d)", ".", value)
    value = re.sub(r"(?<=\d)\s+(?=\d{3}(?:\D|$))", "", value)
    return re.sub(r"\s+", " ", value).strip().rstrip(".")



def characteristic_pair(key: str, value: str) -> tuple[str, str]:
    name, normalized_value = normalize(key), normalize(value)
    unit_key = re.fullmatch(r"(.+?),\s*(вт|л|кг)", name)
    if unit_key:
        name, unit = unit_key.groups()
        if not normalized_value.endswith(unit):
            normalized_value += " " + unit
    return name, normalized_value


def characteristic_score(card: dict, expected: dict) -> dict:
    actual = {}
    for key, value in card["characteristics"].items():
        name, normalized_value = characteristic_pair(key, value)
        actual.setdefault(name, set()).add(normalized_value)
    checks = {}
    for key, value in expected.items():
        name, normalized_value = characteristic_pair(key, value)
        checks[key] = actual.get(name) == {normalized_value}
    return {"score": sum(checks.values()) / len(checks) if checks else None,
            "matched": sum(checks.values()), "expected": len(checks), "checks": checks}


def citation_score(card: dict, context: dict, existing: dict, probes: dict) -> dict:
    draft = CardDraft.model_validate(card)
    errors = validate_references(draft.sources, draft, context, existing)
    visible = {source["chunk_id"]: source for source in context["sources"]}
    for key, probe in probes.items():
        paths = {
            "/characteristics/" + actual_key.replace("~", "~0").replace("/", "~1")
            for actual_key in draft.characteristics
            if characteristic_pair(actual_key, "")[0] == characteristic_pair(key, "")[0]
        }
        candidates = [
            visible[ref.chunk_id] for ref in draft.sources
            if paths.intersection(ref.fields) and ref.chunk_id in visible
        ]
        if not any(
            (probe["page"] is None or source["page"] == probe["page"])
            and normalize(probe["text_contains"]) in normalize(source["text"])
            for source in candidates
        ):
            errors.append("Golden source probe failed: " + key)
    return {"score": float(not errors), "errors": errors}
