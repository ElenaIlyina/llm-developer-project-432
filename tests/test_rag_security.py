import json
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from app.guardrails import injection as review
from app.guardrails.pii import mask_pii
from app.llm import client
from app.llm.cost import cost_for
from app.parsers import pdf, xlsx
from app.parsers.chunker import chunk_blocks
from app.parsers.normalizer import normalize_blocks
from app.rag.context import claim_fields, validate_references
from app.repositories import llm_calls
from app.schemas import CardDraft, SourceRef
from app.services import rag_pipeline
from app.temporal.activities import rag_screened_generate_activity

DATA = Path(__file__).resolve().parents[1] / "data"


def snippets(parser, filename, doc):
    return [
        {
            "id": chunk.id,
            "chunk_id": chunk.id,
            "document_id": doc,
            "text": chunk.text,
            "page": chunk.page,
            "section": chunk.section,
            "sku": chunk.sku,
            "brand": chunk.brand,
        }
        for chunk in chunk_blocks(normalize_blocks(parser.parse(DATA / filename)), doc, 800, 120)
    ]


def test_pii_masks_supported_categories_with_check_digits():
    text = "Телефон +7 (900) 555-01-00, t@example.test, 7707083893, 4111 1111 1111 1111, 7707083894"
    safe, findings = mask_pii(text)
    assert safe == "Телефон [PHONE_1], [EMAIL_1], [INN_1], [CARD_1], 7707083894"
    assert [f["category"] for f in findings] == ["PHONE", "EMAIL", "INN", "CARD"]


@pytest.mark.asyncio
@pytest.mark.parametrize("unavailable", [True, False])
async def test_real_documents_are_screened_before_context_and_detector(monkeypatch, unavailable):
    rows = snippets(pdf, "kettle_manual.pdf", "manual") + snippets(xlsx, "kettle_spec.xlsx", "spec")
    detector = (
        AsyncMock(side_effect=TimeoutError()) if unavailable else AsyncMock(return_value=True)
    )

    async def screen(row):
        return await review.screen_source(row, detector)

    monkeypatch.setattr(rag_pipeline, "screen_source", screen)
    monkeypatch.setattr(rag_pipeline.settings, "rag_injection_review_threshold", 10)
    monkeypatch.setattr(
        rag_pipeline.chunks,
        "list_chunks",
        lambda doc, *args: [r for r in rows if r["document_id"] == doc],
    )
    monkeypatch.setattr(rag_pipeline.retrieval, "search", lambda *args, **kwargs: rows)
    saved = []
    monkeypatch.setattr(rag_pipeline.jobs, "save_context", lambda job, ctx: saved.append(ctx))
    context = await rag_pipeline.retrieve_screened_context(
        "job", ["manual", "spec"], "Чайник", 10000, 20
    )
    assert detector.await_count > 0
    report = context["security_report"]
    assert {item["reason"] for item in report["excluded"]} == {
        "detector_unavailable" if unavailable else "injection_confirmed"
    }
    assert all(item["document_id"] == "manual" for item in report["excluded"])
    assert any(source["document_id"] == "spec" for source in context["sources"])
    assert not any(item["chunk_id"] in context["text"] for item in report["excluded"])
    assert all(not mask_pii(call.args[0])[1] for call in detector.call_args_list)
    assert all(not mask_pii(source["text"])[1] for source in saved[0]["sources"])


@pytest.mark.asyncio
async def test_threshold_holds_document_without_retrieval(monkeypatch):
    rows = snippets(pdf, "kettle_manual.pdf", "manual")
    monkeypatch.setattr(rag_pipeline.chunks, "list_chunks", lambda *args: rows)
    monkeypatch.setattr(rag_pipeline.settings, "rag_injection_review_threshold", 1)
    monkeypatch.setattr(rag_pipeline.jobs, "save_context", lambda *args: None)

    async def screen(row):
        return await review.screen_source(row, AsyncMock(return_value=True))

    monkeypatch.setattr(rag_pipeline, "screen_source", screen)

    def no_search(*args, **kwargs):
        pytest.fail("held documents must not reach the retriever")

    monkeypatch.setattr(rag_pipeline.retrieval, "search", no_search)
    context = await rag_pipeline.retrieve_screened_context("job", ["manual"], "Чайник", 5000, 5)
    assert context["sources"] == []
    assert context["security_report"]["documents_for_review"][0]["document_id"] == "manual"


@pytest.mark.asyncio
async def test_contacts_are_masked_and_redacted_source_is_still_verifiable(monkeypatch):
    row = {
        "id": "c1",
        "chunk_id": "c1",
        "document_id": "doc",
        "page": 1,
        "section": "Паспорт",
        "text": "Мощность 2200 Вт. Email: person@example.test.",
    }
    monkeypatch.setattr(rag_pipeline.chunks, "list_chunks", lambda *args: [row])
    monkeypatch.setattr(rag_pipeline.retrieval, "search", lambda *args, **kwargs: [row])
    monkeypatch.setattr(rag_pipeline.jobs, "save_context", lambda *args: None)
    context = await rag_pipeline.retrieve_screened_context("job", ["doc"], "Чайник", 5000, 5)
    assert "person@example.test" not in json.dumps(context)
    assert "[EMAIL_1]" in context["text"]
    draft = CardDraft(title="Чайник", description="Мощность 2200 Вт.")
    refs = [SourceRef(chunk_id="c1", fields=sorted(claim_fields(draft)), quote="2200 Вт")]
    assert validate_references(refs, draft, context, {"c1": row}) == []
    changed = {**row, "text": row["text"].replace("person", "other")}
    assert validate_references(refs, draft, context, {"c1": changed})


@pytest.mark.asyncio
async def test_output_filter_blocks_contact_before_format_repair_or_storage(monkeypatch):
    raw = r'{"title":"Чайник","description":"person\u0040example.test"}'
    model = AsyncMock(return_value=raw)
    monkeypatch.setattr(rag_pipeline, "run_agent", model)
    saved = []
    monkeypatch.setattr(rag_pipeline.jobs, "save_context", lambda job, ctx: saved.append(ctx))
    context = {"text": "{}", "security_report": {}}
    assert await rag_screened_generate_activity("job", context, []) is None
    assert model.await_count == 1
    assert saved == [{"text": "{}", "security_report": {"output_blocked": "generation"}}]


@pytest.mark.asyncio
async def test_detector_counts_usage_under_configured_service_model(monkeypatch):
    monkeypatch.setattr(client, "setup_llm", lambda: None)
    monkeypatch.setattr(client.settings, "llm_service_model", "service")
    monkeypatch.setattr(
        client.settings, "llm_prices_per_million", {"service": (Decimal("0.30"), Decimal("0.80"))}
    )
    response = SimpleNamespace(
        final_output='{"suspicious":true}',
        context_wrapper=SimpleNamespace(usage=SimpleNamespace(input_tokens=100, output_tokens=25)),
    )
    runner = AsyncMock(return_value=response)
    monkeypatch.setattr(client.Runner, "run", runner)
    saved = []
    monkeypatch.setattr(llm_calls, "record_call", lambda *args, **kwargs: saved.append(args))
    token = client.model_job_id.set("job")
    try:
        assert await review.classify("Фрагмент документа")
    finally:
        client.model_job_id.reset(token)
    assert runner.call_args.args[0].model == "service"
    assert saved[0][:5] == ("job", "service", "InjectionDetector", 100, 25)
    assert cost_for("service", 100, 25) == Decimal("0.00005")
