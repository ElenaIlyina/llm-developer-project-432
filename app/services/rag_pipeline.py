"""RAG stages: each I/O resource is scoped to one short repository operation."""

import asyncio
import itertools
import json
from dataclasses import replace

from openai.types.shared import Reasoning

from app.agents.prompts import (
    output_schema,
    rag_critic_agent,
    rag_critique_prompt,
    rag_generator_agent,
    rag_prompt,
)
from app.agents.review_prompts import (
    citation_repair_prompt,
    content_instructions,
    critic_coverage_prompt,
    source_repair_instructions,
)
from app.core.config import settings
from app.core.logging import get_logger
from app.guardrails.injection import injection_signals, pii_or_instruction, screen_source
from app.guardrails.pii import mask_pii, mask_source
from app.llm.client import run_agent
from app.parsers.common import SKU_PATTERN
from app.rag import embedder, retrieval
from app.rag.context import build_context, claim_fields, evidence_digest, validate_references
from app.rag.reindex import reindex
from app.repositories import chunks, documents, jobs
from app.schemas import CardDraft, CritiqueReport
from app.schemas.rag import CitationPatch, RAGContent, RAGDraft
from app.services.citation_assignments import assign_sources
from app.services.critic_review import review_claims
from app.services.documents import process_document
from app.services.json_utils import EmptyModelResponse, JSONResponseError, parse_json_object
from app.services.price_evidence import check_prices
from app.services.quantity_evidence import check_quantities
from app.services.structured import StructuredOutputError, structured_response

log = get_logger(__name__)


def prepare_documents(document_ids: list[str]) -> None:
    for document_id in document_ids:
        doc = documents.get_document(document_id)
        if doc is None:
            raise ValueError(f"Unknown document: {document_id}")
        if doc["status"] not in {"indexed", "failed"}:
            process_document(document_id, settings.chunk_size, settings.chunk_overlap)
            doc = documents.get_document(document_id)
        if doc["status"] == "failed":
            raise ValueError(f"Document {doc['filename']} failed: {doc['error']}")


def index_documents(document_ids: list[str]) -> None:
    for document_id in document_ids:
        reindex(document_id)


def retrieve_context(
    job_id: str, document_ids: list[str], hint: str | None, max_chars: int, top_k: int
) -> dict:
    query = hint or " ".join(documents.document_title(document_id) for document_id in document_ids)
    filters = {"document_ids": document_ids}
    skus = set(SKU_PATTERN.findall(hint or ""))
    if len(skus) == 1:
        filters["sku"] = next(iter(skus))
    hits = retrieval.search(query, mode="hybrid", limit=top_k, filters=filters)
    context = build_context(hits, max_chars)
    context.update(query=query, document_ids=document_ids, embedding_key=embedder.embedding_key())
    jobs.save_context(job_id, context)
    log.info(
        "rag_context_built",
        job_id=job_id,
        sources=len(context["sources"]),
        chars=context["char_count"],
    )
    return context


async def generate(context: dict, hint: str | None, feedback: list[str] | None = None) -> CardDraft:
    call = screened_model_call if "security_report" in context else run_agent
    if context.get("citation_protocol") in {"per_field_v1", "per_field_v2"}:
        content_agent = rag_generator_agent.clone(
            instructions=content_instructions(context),
            output_type=output_schema(RAGContent),
        )
        draft = await structured_response(
            content_agent, rag_prompt(context, hint, feedback), RAGContent, call=call
        )
        refs, _ = await assign_sources(rag_generator_agent, context, draft, call=call)
        content = draft.model_dump()
        content["sources"] = [ref.model_dump() for ref in refs]
        draft = CardDraft.model_validate(content)
    else:
        draft = await structured_response(
            rag_generator_agent, rag_prompt(context, hint, feedback), RAGDraft, call=call
        )
        draft = await repair_citation_coverage(context, hint, draft)
    if draft.missing_fields:
        data = draft.model_dump()
        data["confidence"] = min(draft.confidence, settings.confidence_threshold * 0.5)
        draft = CardDraft.model_validate(data)
    return draft



async def repair_citation_coverage(context: dict, hint: str | None, draft: CardDraft) -> CardDraft:
    """Repair only references once, without rewriting claims or assigning evidence in code."""
    expected = claim_fields(draft)
    received = {field for ref in draft.sources for field in ref.fields}
    missing, unknown = sorted(expected - received), sorted(received - expected)
    if not missing and not unknown:
        return draft
    prompt = citation_repair_prompt(context, hint, draft, missing, unknown)
    agent = rag_generator_agent.clone(
        name="RAGGenerator.repair.sources",
        instructions=source_repair_instructions(),
        output_type=output_schema(CitationPatch),
    )
    try:
        patch = await structured_response(
            agent, prompt, CitationPatch,
            call=screened_model_call if "security_report" in context else run_agent,
            max_attempts=1,
        )
    except (StructuredOutputError, EmptyModelResponse):
        log.info("rag_citation_repair_invalid", agent=agent.name)
        return draft
    return draft.model_copy(update={"sources": patch.sources})


def check_sources(job_id: str, context: dict, draft: CardDraft) -> dict:
    existing = chunks.get_chunks_by_ids([ref.chunk_id for ref in draft.sources])
    price_errors = []
    if context.get("citation_protocol") == "per_field_v2":
        refs, price_errors = check_prices(draft, context, draft.sources)
        if context.get("fact_review_version") in {1, 2, 3}:
            refs, quantity_errors = check_quantities(draft, context, refs)
            price_errors += quantity_errors
        if price_errors:
            draft = draft.model_copy(update={"sources": refs})
    errors = [*validate_references(draft.sources, draft, context, existing), *price_errors]
    if not errors:
        data = draft.model_dump()
        visible = {source["chunk_id"]: source for source in context["sources"]}
        data["sources"] = [
            {
                **ref.model_dump(),
                **{
                    key: source[key]
                    for key in ("document_id", "page", "section")
                },
            }
            for ref in draft.sources
            for source in [visible[ref.chunk_id]]
        ]
        draft = CardDraft.model_validate(data)
    jobs.save_citation_check(job_id, draft, errors)
    return {"draft": draft.model_dump(), "errors": errors, "valid": not errors}


async def critique(context: dict, hint: str | None, draft: CardDraft) -> CritiqueReport:
    prompt = rag_critique_prompt(context, hint, draft)
    call = screened_model_call if "security_report" in context else run_agent
    critic = rag_critic_agent.clone(
        model=settings.llm_service_model or settings.llm_model,
        model_settings=replace(
            rag_critic_agent.model_settings,
            reasoning=Reasoning(effort="none") if settings.llm_service_disable_thinking else None,
        ),
    )
    if context.get("citation_protocol") == "per_field_v2":
        refs, issues = await review_claims(critic, context, draft, call=call)
        refs, price_issues = check_prices(draft, context, refs)
        if context.get("fact_review_version") in {1, 2, 3}:
            refs, quantity_issues = check_quantities(draft, context, refs)
            price_issues += quantity_issues
        issues = [*issues, *price_issues]
        return CritiqueReport(
            verdict="regenerate" if issues else "approve", issues=issues, sources=refs,
        )
    if context.get("citation_protocol") == "per_field_v1":
        refs, unsupported = await assign_sources(critic, context, draft, call=call, critic=True)
        return CritiqueReport(
            verdict="regenerate" if unsupported else "approve",
            issues=["Unsupported claim: " + path for path in unsupported],
            sources=refs,
        )
    report = await structured_response(critic, prompt, CritiqueReport, call=call)
    if report.verdict == "approve":
        expected = claim_fields(draft)
        received = {field for ref in report.sources for field in ref.fields}
        missing, unknown = sorted(expected - received), sorted(received - expected)
        if missing or unknown:
            # One bounded repair of the critic's report, preserving the original draft.
            repair = critic_coverage_prompt(prompt, report, missing, unknown)
            report = await structured_response(
                critic, repair, CritiqueReport, call=call, max_attempts=1
            )
    return report


def check_critic(job_id: str, context: dict, draft: CardDraft, report: CritiqueReport) -> list[str]:
    all_refs = [*draft.sources, *report.sources]
    existing = chunks.get_chunks_by_ids([ref.chunk_id for ref in all_refs])
    errors = validate_references(draft.sources, draft, context, existing)
    errors += validate_references(
        report.sources, draft, context, existing,
        require_coverage=(
            report.verdict == "approve"
            or context.get("citation_protocol") in {"per_field_v1", "per_field_v2"}
        )
    )
    jobs.save_citation_check(job_id, draft, errors)
    return errors


def no_evidence_card(hint: str | None) -> CardDraft:
    return CardDraft(
        title=(hint or "Недостаточно данных")[:60],
        description="По выбранным документам не найдено подходящих фрагментов.",
        missing_fields=["Характеристики"],
        confidence=0.0,
    )


async def retrieve_screened_context(
    job_id: str, document_ids: list[str], hint: str | None, max_chars: int, top_k: int
) -> dict:
    """Scan selected documents, then rank and render only usable excerpts."""
    query = hint or " ".join(
        await asyncio.gather(*(asyncio.to_thread(documents.document_title, did, max_chars=None)
                               for did in document_ids))
    )
    query, query_findings = mask_pii(query)
    query = query[:1000]
    if injection_signals(query):
        query = "Характеристики товара"
    report = {"masked": [], "excluded": [], "documents_for_review": [],
              "query_masked": query_findings}
    eligible, findings_by_id = {}, {}
    excluded = set()
    for document_id in document_ids:
        count = 0
        for offset in itertools.count(0, 100):
            rows = await asyncio.to_thread(chunks.list_chunks, document_id, 100, offset)
            for row in rows:
                _, findings, reason = await screen_source(row)
                if findings:
                    findings_by_id[row["id"]] = findings
                if reason is None:
                    eligible[row["id"]] = evidence_digest(row)
                else:
                    excluded.add(row["id"])
                    report["excluded"].append(
                        {"document_id": document_id, "chunk_id": row["id"], **reason}
                    )
                    count += 1
                    if count >= settings.rag_injection_review_threshold:
                        report["documents_for_review"].append(
                            {"document_id": document_id, "reason": "injection_threshold",
                             "excluded_chunks": count}
                        )
                        break
            if count >= settings.rag_injection_review_threshold or len(rows) < 100:
                break

    candidates = []
    if not report["documents_for_review"]:
        filters = {"document_ids": document_ids}
        skus = set(SKU_PATTERN.findall(hint or "")) if not query_findings else set()
        if len(skus) == 1:
            filters["sku"] = next(iter(skus))
        hits = await asyncio.to_thread(
            retrieval.search, query, mode="hybrid", limit=top_k, filters=filters
        )
        for hit in hits:
            chunk_id = hit["chunk_id"]
            if chunk_id in excluded:
                continue
            if eligible.get(chunk_id) != evidence_digest(hit):
                excluded.add(chunk_id)
                report["excluded"].append({
                    "document_id": hit["document_id"], "chunk_id": chunk_id,
                    "reason": "source_changed_during_review", "signals": [],
                })
                continue
            candidates.append(hit)
    context = build_context([mask_source(hit)[0] for hit in candidates], max_chars,
                            normalize_numbers=True)
    visible_ids = {source["chunk_id"] for source in context["sources"]}
    report["masked"] = [
        {"chunk_id": chunk_id, "findings": findings}
        for chunk_id, findings in findings_by_id.items()
        if chunk_id in visible_ids or chunk_id in excluded
    ]
    context.update(
        query=query, document_ids=document_ids, embedding_key=embedder.embedding_key(),
        source_digests={hit["chunk_id"]: evidence_digest(hit) for hit in candidates
                        if hit["chunk_id"] in visible_ids},
        security_report=report, citation_protocol="per_field_v2", fact_review_version=3,
    )
    await asyncio.to_thread(jobs.save_context, job_id, context)
    log.info("rag_security_reviewed", job_id=job_id, excluded=len(report["excluded"]),
             masked=len(report["masked"]), documents_for_review=len(report["documents_for_review"]))
    return context


class UnsafeModelOutput(ValueError):
    pass


async def screened_model_call(agent, prompt: str):
    raw = await run_agent(agent, prompt)
    if isinstance(raw, str):
        try:
            parsed = parse_json_object(raw)
        except JSONResponseError:
            parsed = raw
    else:
        parsed = raw.model_dump() if hasattr(raw, "model_dump") else raw
    if pii_or_instruction(raw) or (parsed is not raw and pii_or_instruction(parsed)):
        raise UnsafeModelOutput("Output filter blocked model content")
    return raw


async def record_output_block(job_id: str, context: dict, stage: str) -> None:
    updated = {**context, "security_report": {
        **context["security_report"], "output_blocked": stage,
    }}
    await asyncio.to_thread(jobs.save_context, job_id, updated)
    log.warning("rag_output_blocked", job_id=job_id, stage=stage)


class SourceValidationError(ValueError):
    """The supplied references cannot be verified against the retrieved context."""


async def retrieve_context_async(query: str, doc_ids=None):
    """Programmatic retrieval with the same screening boundary as HTTP generation."""
    import asyncio

    from app.guardrails import guard_context

    hits = await asyncio.to_thread(retrieval.search, query, "hybrid", settings.rag_top_k,
                                   None, {"document_ids": doc_ids} if doc_ids else {})
    safe, report = await guard_context(hits)
    records = [{"chunk_id": hit["chunk_id"], "text": hit["text"],
                "metadata": {"doc_id": hit["document_id"], "page": hit["page"],
                             "section": hit["section"]}}
               for hit in safe]
    return build_context(records, settings.rag_context_max_chars), report


async def run_rag_pipeline(query: str, doc_ids=None, max_attempts: int = 3):
    """Bounded programmatic pipeline returning draft, attempts, verdict, status, guard.

    Text contexts use document-level references. HTTP generation retains the stricter
    per-field snapshot protocol and its separate approval gate.
    """
    import asyncio

    from app.guardrails import guard_output
    from app.rag.context import context_chunk_ids
    from app.services.structured import structured_response

    if not 1 <= max_attempts <= 3:
        raise ValueError("max_attempts must be between 1 and 3")
    context, guard = await retrieve_context_async(query, doc_ids)
    allowed = context_chunk_ids(context)
    if guard.needs_review or not allowed:
        raise SourceValidationError("No safe evidence; manual review required")
    feedback = []
    for attempt in range(1, max_attempts + 1):
        prompt = json.dumps({"query": query, "context": context, "feedback": feedback},
                            ensure_ascii=False)
        draft = await structured_response(rag_generator_agent, prompt, CardDraft, call=run_agent)
        _, output_issues = guard_output(draft.model_dump_json())
        refs = {ref.chunk_id for ref in draft.sources}
        existing = await asyncio.to_thread(chunks.get_chunks_by_ids, list(refs))
        valid = bool(refs) and refs <= allowed and refs <= existing.keys()
        if doc_ids:
            valid = valid and all(row["document_id"] in doc_ids for row in existing.values())
        if not valid or output_issues:
            feedback = ["References must exist in the selected context and document scope", *output_issues]
            if attempt == max_attempts:
                raise SourceValidationError("; ".join(feedback))
            continue
        report = await structured_response(
            rag_critic_agent.clone(name="Critic"),
            json.dumps({"context": context, "draft": draft.model_dump()}, ensure_ascii=False),
            CritiqueReport, call=run_agent)
        if draft.confidence < settings.confidence_threshold:
            return draft, attempt, "awaiting_approval", "needs_review", guard
        if report.verdict == "approve":
            return draft, attempt, "approved", "done", guard
        feedback = report.issues
    return draft, max_attempts, "rejected", "rejected", guard
