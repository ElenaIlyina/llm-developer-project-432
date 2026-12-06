from unittest.mock import AsyncMock

import pytest

from app.rag.context import build_context, claim_fields
from app.schemas import CardDraft, CritiqueReport, SourceRef
from app.services import rag_pipeline


def evidence():
    return {
        "chunk_id": "c1",
        "document_id": "doc",
        "page": 1,
        "section": "Спецификация",
        "text": "KTL-1700: Мощность 2200 Вт",
    }


def card():
    draft = CardDraft(
        title="Чайник",
        description="Мощность 2200 Вт.",
        characteristics={"Мощность": "2200 Вт"},
        seo={"title": "Чайник", "description": "Мощность 2200 Вт."},
        missing_fields=["Цвет", "Гарантия", "Страна-производитель"],
        confidence=0.9,
    )
    draft.sources = [SourceRef(chunk_id="c1", fields=sorted(claim_fields(draft)), quote="2200 Вт")]
    return draft


def test_retrieval_is_scoped_and_saved_once_as_frozen_context(monkeypatch):
    calls = []

    def search(query, **kwargs):
        assert kwargs["mode"] == "hybrid"
        assert kwargs["filters"] == {"document_ids": ["doc"], "sku": "KTL-1700"}
        return [evidence()]

    monkeypatch.setattr(rag_pipeline.retrieval, "search", search)
    monkeypatch.setattr(rag_pipeline.jobs, "save_context", lambda *args: calls.append(args))
    context = rag_pipeline.retrieve_context("job", ["doc"], "Чайник KTL-1700", 1000, 5)
    assert calls == [("job", context)]
    assert context["char_count"] <= 1000


def test_without_hint_search_uses_document_title(monkeypatch):
    monkeypatch.setattr(rag_pipeline.documents, "document_title", lambda _: "Паспорт блендера")

    def search(query, **kwargs):
        assert query == "Паспорт блендера"
        return [evidence()]

    monkeypatch.setattr(rag_pipeline.retrieval, "search", search)
    monkeypatch.setattr(rag_pipeline.jobs, "save_context", lambda *args: None)
    assert rag_pipeline.retrieve_context("job", ["doc"], None, 1000, 5)["sources"]


@pytest.mark.asyncio
async def test_generation_and_critic_only_receive_identified_context(monkeypatch):
    context = build_context([evidence()], 1000)
    calls = AsyncMock(
        side_effect=[card(), CritiqueReport(verdict="approve", sources=card().sources)]
    )
    monkeypatch.setattr(rag_pipeline, "run_agent", calls)
    draft = await rag_pipeline.generate(context, "KTL-1700")
    assert draft.confidence < rag_pipeline.settings.confidence_threshold
    assert draft.missing_fields == ["Цвет", "Гарантия", "Страна-производитель"]
    await rag_pipeline.critique(context, "KTL-1700", draft)
    assert [call.args[0].name for call in calls.call_args_list] == ["RAGGenerator", "RAGCritic"]
    assert all('"chunk_id":"c1"' in call.args[1] for call in calls.call_args_list)


def test_successful_validation_enriches_sources_and_persists_verdict(monkeypatch):
    context = build_context([evidence()], 1000)
    saved = []
    monkeypatch.setattr(rag_pipeline.chunks, "get_chunks_by_ids", lambda _: {"c1": evidence()})
    monkeypatch.setattr(rag_pipeline.jobs, "save_citation_check", lambda *args: saved.append(args))
    result = rag_pipeline.check_sources("job", context, card())
    assert result["valid"]
    assert result["draft"]["sources"][0]["document_id"] == "doc"
    assert saved[0][2] == []


def test_critic_cannot_approve_using_a_source_outside_the_supplied_context(monkeypatch):
    context = build_context([evidence()], 1000)
    outside = {**evidence(), "chunk_id": "outside"}
    monkeypatch.setattr(
        rag_pipeline.chunks, "get_chunks_by_ids", lambda _: {"c1": evidence(), "outside": outside}
    )
    saved = []
    monkeypatch.setattr(rag_pipeline.jobs, "save_citation_check", lambda *args: saved.append(args))
    report = CritiqueReport(
        verdict="approve",
        sources=[SourceRef(chunk_id="outside", fields=sorted(claim_fields(card())))],
    )
    errors = rag_pipeline.check_critic("job", context, card(), report)
    assert any("not in supplied context" in error for error in errors)
    assert saved[0][2] == errors


@pytest.mark.asyncio
async def test_retry_explains_invalid_paths_and_lists_missing_citations(monkeypatch):
    import json

    from app.agents.prompts import rag_generator_agent

    context = build_context([evidence()], 1000)
    calls = AsyncMock(return_value=card())
    monkeypatch.setattr(rag_pipeline, "run_agent", calls)
    errors = [
        "Unknown claim field: /brand",
        "Unknown claim field: /model",
        "No verified citation for /description",
        "No verified citation for /characteristics/Бренд",
        "No verified citation for /seo/keywords/0",
    ]
    await rag_pipeline.generate(context, "KTL-1700", errors)
    prompt = calls.call_args.args[1]
    checklist = prompt.split("Пути, для которых нужны подтверждённые ссылки в sources[].fields:\n")[1]
    paths = json.loads(checklist.split("\n", 1)[0])
    assert paths == ["/characteristics/Бренд", "/description", "/seo/keywords/0"]
    assert "Unknown claim field: /brand" in prompt
    assert "/characteristics/Бренд" in rag_generator_agent.instructions
    assert "/characteristics/Модель" in rag_generator_agent.instructions
    assert "путей /brand и /model в карточке нет" in rag_generator_agent.instructions


@pytest.mark.asyncio
async def test_critic_receives_exact_paths_including_escaped_keys(monkeypatch):
    import json

    draft = card()
    draft.characteristics = {"Материал/тип~": "сталь"}
    draft.seo.keywords = ["чайник", "KTL-1700"]
    calls = AsyncMock(return_value=CritiqueReport(verdict="regenerate", issues=["Проверить"]))
    monkeypatch.setattr(rag_pipeline, "run_agent", calls)
    await rag_pipeline.critique(build_context([evidence()], 1000), "KTL-1700", draft)
    prompt = calls.call_args.args[1]
    paths = json.loads(prompt.split("Точный список допустимых путей этой карточки:\n")[1].split("\n", 1)[0])
    assert paths == sorted(claim_fields(draft))
    assert "/characteristics/Материал~1тип~0" in paths
    assert "/seo/keywords/1" in paths


@pytest.mark.asyncio
async def test_generation_repairs_technical_missing_fields_and_empty_seo(monkeypatch):
    valid = card()
    invalid = valid.model_dump()
    invalid["missing_fields"] += ["seo/title", "/seo/description"]
    invalid["seo"] = {}
    calls = AsyncMock(side_effect=[invalid, valid])
    monkeypatch.setattr(rag_pipeline, "run_agent", calls)
    result = await rag_pipeline.generate(build_context([evidence()], 1000), "KTL-1700")
    assert result.missing_fields == valid.missing_fields
    assert result.seo.title and result.seo.description
    assert "missing_fields must name missing product facts" in calls.call_args.args[1]


@pytest.mark.asyncio
@pytest.mark.parametrize("fixed", [True, False])
async def test_critic_repairs_incomplete_approval_once_and_preserves_validation(monkeypatch, fixed):
    draft = card()
    incomplete = CritiqueReport(
        verdict="approve",
        sources=[SourceRef(chunk_id="c1", fields=["/characteristics/Мощность"])],
    )
    complete = CritiqueReport(verdict="approve", sources=draft.sources)
    calls = AsyncMock(side_effect=[incomplete, complete if fixed else incomplete])
    monkeypatch.setattr(rag_pipeline, "run_agent", calls)
    monkeypatch.setattr(rag_pipeline.chunks, "get_chunks_by_ids", lambda _: {"c1": evidence()})
    monkeypatch.setattr(rag_pipeline.jobs, "save_citation_check", lambda *args: None)
    context = build_context([evidence()], 1000)
    original = draft.model_dump()
    report = await rag_pipeline.critique(context, "KTL-1700", draft)
    assert calls.await_count == 2
    assert "/title" in calls.call_args.args[1]
    assert "/description" in calls.call_args.args[1]
    assert draft.model_dump() == original
    errors = rag_pipeline.check_critic("job", context, draft, report)
    assert bool(errors) is not fixed


def test_rag_constraints_preserve_reading_old_card_records():
    from pydantic import ValidationError

    from app.schemas.rag import RAGDraft

    stored = card().model_dump()
    stored["missing_fields"] += ["seo/title"]
    stored["seo"] = {}
    assert CardDraft.model_validate(stored).missing_fields[-1] == "seo/title"
    with pytest.raises(ValidationError):
        RAGDraft.model_validate(stored)


@pytest.mark.asyncio
async def test_generation_cannot_bypass_citation_coverage_by_erasing_seo(monkeypatch):
    invalid = card().model_dump()
    invalid["seo"] = {}
    calls = AsyncMock(side_effect=[invalid, card()])
    monkeypatch.setattr(rag_pipeline, "run_agent", calls)
    result = await rag_pipeline.generate(build_context([evidence()], 1000), "KTL-1700")
    assert result.seo.title and result.seo.description
    assert '"loc": ["seo", "title"]' in calls.call_args.args[1]


@pytest.mark.asyncio
@pytest.mark.parametrize("fixed", [True, False])
async def test_missing_last_seo_keywords_repair_only_sources_once(monkeypatch, fixed):
    draft = card()
    draft.seo.keywords = ["чайник", "KTL-1700", "КеттлПро", "2200 Вт", "1,7 л"]
    complete = SourceRef(chunk_id="c1", fields=sorted(claim_fields(draft)), quote="2200 Вт")
    incomplete = complete.model_copy(update={
        "fields": [field for field in complete.fields
                   if field not in {"/seo/keywords/3", "/seo/keywords/4"}]
    })
    draft.sources = [incomplete]
    snapshot = draft.model_dump(exclude={"sources"})
    calls = AsyncMock(side_effect=[draft, {"sources": [
        (complete if fixed else incomplete).model_dump()
    ]}])
    monkeypatch.setattr(rag_pipeline, "run_agent", calls)
    monkeypatch.setattr(rag_pipeline.chunks, "get_chunks_by_ids", lambda _: {"c1": evidence()})
    monkeypatch.setattr(rag_pipeline.jobs, "save_citation_check", lambda *args: None)
    context = build_context([evidence()], 1000)
    result = await rag_pipeline.generate(context, "KTL-1700")
    assert calls.await_count == 2
    assert calls.call_args.args[0].name == "RAGGenerator.repair.sources"
    assert '"/seo/keywords/3"' in calls.call_args.args[1]
    assert '"/seo/keywords/4"' in calls.call_args.args[1]
    expected = {**snapshot, "confidence": result.confidence}
    assert result.model_dump(exclude={"sources"}) == expected
    checked = rag_pipeline.check_sources("job", context, result)
    assert checked["valid"] is fixed
    if not fixed:
        assert "No verified citation for /seo/keywords/4" in checked["errors"]


@pytest.mark.asyncio
@pytest.mark.parametrize("bad_patch", [{"sources": []}, ""])
async def test_invalid_optional_source_repair_keeps_draft_for_workflow_validation(monkeypatch, bad_patch):
    draft = card()
    draft.sources[0].fields.remove("/title")
    calls = AsyncMock(side_effect=[draft, bad_patch])
    monkeypatch.setattr(rag_pipeline, "run_agent", calls)
    result = await rag_pipeline.generate(build_context([evidence()], 1000), "KTL-1700")
    assert result.title == draft.title
    assert result.sources == draft.sources
    assert calls.await_count == 2
