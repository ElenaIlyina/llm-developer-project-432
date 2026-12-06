"""Side effects live in activities, never in deterministic workflow code."""

import json
from collections.abc import Awaitable
from typing import TypeVar

from openai import APIStatusError
from pydantic import ValidationError
from temporalio import activity
from temporalio.exceptions import ApplicationError

from app.llm.client import _retryable
from app.repositories import jobs
from app.schemas import CardDraft, SupplierFacts
from app.services import pipeline
from app.services.json_utils import EmptyModelResponse
from app.services.structured import StructuredOutputError

T = TypeVar("T")


async def _model_step(call: Awaitable[T]) -> T:
    try:
        return await call
    except APIStatusError as exc:
        if not _retryable(exc):
            raise ApplicationError(
                f"LLM rejected request: HTTP {exc.status_code}",
                type="PermanentLLMError",
                non_retryable=True,
            ) from exc
        raise
    except (ValidationError, StructuredOutputError, EmptyModelResponse) as exc:
        raise ApplicationError(
            "Invalid structured model output",
            type="InvalidModelOutput",
            non_retryable=True,
        ) from exc


@activity.defn
async def extract_activity(supplier_text: str) -> str:
    facts = await _model_step(pipeline.extract(supplier_text))
    return facts.model_dump_json()


@activity.defn
async def generate_activity(facts_json: str, feedback_json: str | None = None) -> str:
    facts = SupplierFacts.model_validate_json(facts_json)
    feedback = json.loads(feedback_json) if feedback_json else None
    draft = await _model_step(pipeline.generate(facts, feedback))
    return draft.model_dump_json()


@activity.defn
async def critique_activity(facts_json: str, draft_json: str) -> str:
    facts = SupplierFacts.model_validate_json(facts_json)
    draft = CardDraft.model_validate_json(draft_json)
    report = await _model_step(pipeline.critique(facts, draft))
    return report.model_dump_json()


@activity.defn
def status_activity(
    job_id: str,
    status: str,
    attempts: int,
    draft_json: str | None = None,
    error: str | None = None,
) -> None:
    draft = CardDraft.model_validate_json(draft_json) if draft_json else None
    try:
        jobs.update_job(job_id, status, attempts=attempts, result=draft, error=error)
    except KeyError as exc:
        raise ApplicationError("Job not found", non_retryable=True) from exc


@activity.defn
def parse_document_activity(document_id: str, chunk_size: int, chunk_overlap: int) -> dict:
    from app.services.documents import process_document

    try:
        return process_document(document_id, chunk_size, chunk_overlap)
    except KeyError as exc:
        raise ApplicationError("Document not found", non_retryable=True) from exc


@activity.defn
def fail_document_activity(document_id: str, error: str) -> None:
    from app.repositories.documents import mark_failed

    try:
        mark_failed(document_id, error)
    except KeyError as exc:
        raise ApplicationError("Document not found", non_retryable=True) from exc


@activity.defn
def index_document_activity(document_id: str) -> dict:
    from app.rag.reindex import reindex
    from app.repositories.documents import get_document

    count = reindex(document_id)
    doc = get_document(document_id)
    return {"embedded_chunks": count, "embedding_status": doc["embedding_status"]}


@activity.defn
def rag_prepare_activity(document_ids: list[str]) -> None:
    from app.services.rag_pipeline import prepare_documents

    try:
        prepare_documents(document_ids)
    except (ValueError, KeyError) as exc:
        raise ApplicationError(str(exc), non_retryable=True) from exc


@activity.defn
def rag_index_activity(document_ids: list[str]) -> None:
    from app.services.rag_pipeline import index_documents

    index_documents(document_ids)


@activity.defn
def rag_retrieve_activity(
    job_id: str, document_ids: list[str], hint: str | None, max_chars: int, top_k: int
) -> dict:
    from app.services.rag_pipeline import retrieve_context

    return retrieve_context(job_id, document_ids, hint, max_chars, top_k)


@activity.defn
async def rag_generate_activity(context: dict, hint: str | None, feedback: list[str]) -> str:
    from app.services.rag_pipeline import generate

    return (await _model_step(generate(context, hint, feedback))).model_dump_json()


@activity.defn
def rag_validate_activity(job_id: str, context: dict, draft_json: str) -> dict:
    from app.services.rag_pipeline import check_sources

    return check_sources(job_id, context, CardDraft.model_validate_json(draft_json))


@activity.defn
async def rag_critique_activity(context: dict, hint: str | None, draft_json: str) -> str:
    from app.services.rag_pipeline import critique

    return (
        await _model_step(critique(context, hint, CardDraft.model_validate_json(draft_json)))
    ).model_dump_json()


@activity.defn
def rag_review_activity(job_id: str, context: dict, draft_json: str, report_json: str) -> list[str]:
    from app.schemas.cards import CritiqueReport
    from app.services.rag_pipeline import check_critic

    return check_critic(
        job_id,
        context,
        CardDraft.model_validate_json(draft_json),
        CritiqueReport.model_validate_json(report_json),
    )


@activity.defn
def rag_no_evidence_activity(job_id: str, hint: str | None) -> str:
    from app.repositories.jobs import save_citation_check
    from app.services.rag_pipeline import no_evidence_card

    draft = no_evidence_card(hint)
    save_citation_check(job_id, draft, ["No relevant source fragments were found"])
    return draft.model_dump_json()


@activity.defn
async def rag_screen_activity(
    job_id: str, document_ids: list[str], hint: str | None, max_chars: int, top_k: int
) -> dict:
    from app.llm.client import model_job_id
    from app.services.rag_pipeline import retrieve_screened_context

    token = model_job_id.set(job_id)
    try:
        return await retrieve_screened_context(job_id, document_ids, hint, max_chars, top_k)
    finally:
        model_job_id.reset(token)


async def _screened_step(job_id: str, context: dict, stage: str, call: Awaitable) -> str | None:
    from app.llm.client import model_job_id
    from app.services.rag_pipeline import UnsafeModelOutput, record_output_block

    token = model_job_id.set(job_id)
    try:
        output = await _model_step(call)
        return output.model_dump_json()
    except UnsafeModelOutput:
        await record_output_block(job_id, context, stage)
        return None
    except ApplicationError as exc:
        raise ApplicationError(
            "Screened model call failed", type=exc.type, non_retryable=exc.non_retryable
        ) from None
    except Exception:
        raise ApplicationError("Screened model call failed", type="ScreenedModelError") from None
    finally:
        model_job_id.reset(token)


@activity.defn
async def rag_screened_generate_activity(
    job_id: str, context: dict, feedback: list[str]
) -> str | None:
    from app.services.rag_pipeline import generate

    return await _screened_step(job_id, context, "generation", generate(context, None, feedback))


@activity.defn
async def rag_screened_critique_activity(job_id: str, context: dict, draft_json: str) -> str | None:
    from app.services.rag_pipeline import critique

    return await _screened_step(
        job_id, context, "critique", critique(context, None, CardDraft.model_validate_json(draft_json))
    )


@activity.defn
def rag_security_hold_activity(job_id: str, reason: str) -> str:
    from app.services.rag_pipeline import no_evidence_card

    draft = no_evidence_card(None).model_copy(update={
        "description": "Генерация остановлена. Требуется ручная проверка безопасности."
    })
    jobs.save_citation_check(job_id, draft, [reason])
    return draft.model_dump_json()
