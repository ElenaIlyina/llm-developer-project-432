import json
from unittest.mock import AsyncMock

import pytest
from pydantic import ValidationError

from app.rag.context import build_context, claim_fields, claim_values
from app.schemas import CardDraft
from app.schemas.rag import RAGDraft
from app.services import rag_pipeline
from app.services.citation_assignments import assign_sources, assignment_schema


def fixture():
    draft = CardDraft(
        title="Чайник KTL-1700", description="Мощность 2200 Вт.",
        characteristics={"Мощность, Вт": "2200"},
        missing_fields=["Гарантия", "Цвет", "Страна-производитель"],
        seo={"title": "Чайник", "description": "2200 Вт",
             "keywords": ["чайник", "KTL-1700", "КеттлПро", "2200 Вт", "1,7 л"]},
    )
    context = build_context([{
        "chunk_id": "c1", "document_id": "doc", "page": 1, "section": "Спецификация",
        "text": "Чайник KTL-1700, КеттлПро, 2200 Вт, 1,7 л",
    }], 1000)
    context["citation_protocol"] = "per_field_v1"
    return draft, context


@pytest.mark.parametrize("name", ["/characteristics/Бренд", "characteristics/Бренд", "~0"])
def test_new_drafts_reject_paths_as_product_labels_but_old_cards_are_readable(name):
    draft, _ = fixture()
    data = draft.model_dump()
    data["characteristics"] = {name: "КеттлПро"}
    assert CardDraft.model_validate(data)
    with pytest.raises(ValidationError, match="product labels"):
        RAGDraft.model_validate(data)


def test_schema_requires_each_keyword_and_only_allows_supplied_source_ids():
    draft, context = fixture()
    schema = assignment_schema(draft, context)
    payload = {path: [1] for path in claim_fields(draft)}
    assert set(schema.model_json_schema()["required"]) == claim_fields(draft)
    assert schema.model_validate(payload)
    del payload["/seo/keywords/4"]
    with pytest.raises(ValidationError):
        schema.model_validate(payload)
    payload["/seo/keywords/4"] = [2]
    with pytest.raises(ValidationError):
        schema.model_validate(payload)


@pytest.mark.asyncio
async def test_generation_binds_sources_without_rewriting_content(monkeypatch):
    draft, context = fixture()
    calls = AsyncMock(side_effect=[
        draft.model_dump(), {path: [1] for path in claim_fields(draft)},
    ])
    monkeypatch.setattr(rag_pipeline, "run_agent", calls)
    result = await rag_pipeline.generate(context, "KTL-1700")
    assert result.model_dump(exclude={"sources"}) == draft.model_dump(exclude={"sources"})
    assert set(result.sources[0].fields) == claim_fields(draft)
    assert calls.call_args.args[0].name == "RAGGenerator.evidence"


@pytest.mark.asyncio
async def test_v2_generator_binding_receives_only_explicit_claims(monkeypatch):
    draft, context = fixture()
    context['citation_protocol'] = 'per_field_v2'
    calls = AsyncMock(side_effect=[draft.model_dump(), {p: [1] for p in claim_fields(draft)}])
    monkeypatch.setattr(rag_pipeline, 'run_agent', calls)
    result = await rag_pipeline.generate(context, 'Чайник')
    payload = json.loads(calls.call_args.args[1])
    assert payload['claims'] == claim_values(draft)
    assert 'card' not in payload
    assert result.model_dump(exclude={'sources'}) == draft.model_dump(exclude={'sources'})
    assert calls.call_args.args[0].model_settings.temperature == 0


def test_rag_schema_requires_nonempty_seo_at_the_provider_boundary():
    schema = RAGDraft.model_json_schema()
    seo = schema['$defs']['RAGSEOBlock']
    assert {'title', 'description'} <= set(seo['required'])
    assert seo['properties']['title']['minLength'] == 1
    assert seo['properties']['description']['minLength'] == 1


def test_rag_schema_requires_fact_sections_while_historical_card_defaults_remain_readable():
    schema = RAGDraft.model_json_schema()
    assert {'characteristics', 'missing_fields'} <= set(schema['required'])
    old = CardDraft(title='Товар', description='Описание')
    assert old.characteristics == {} and old.missing_fields == []


@pytest.mark.asyncio
async def test_missing_keyword_is_repaired_within_bounded_schema_validation(monkeypatch):
    draft, context = fixture()
    complete = {path: [1] for path in claim_fields(draft)}
    incomplete = {key: value for key, value in complete.items() if key != "/seo/keywords/4"}
    calls = AsyncMock(side_effect=[incomplete, complete])
    refs, unsupported = await assign_sources(
        rag_pipeline.rag_generator_agent, context, draft, call=calls
    )
    assert calls.await_count == 2
    assert not unsupported
    assert "/seo/keywords/4" in refs[0].fields


@pytest.mark.asyncio
async def test_unconfirmed_claim_blocks_critic_approval(monkeypatch):
    draft, context = fixture()
    assignments = {path: [1] for path in claim_fields(draft)}
    assignments["/description"] = []
    calls = AsyncMock(return_value=assignments)
    monkeypatch.setattr(rag_pipeline, "run_agent", calls)
    report = await rag_pipeline.critique(context, "KTL-1700", draft)
    assert report.verdict == "regenerate"
    assert "/description" in report.issues[0]
    assert all("/description" not in ref.fields for ref in report.sources)


@pytest.mark.asyncio
async def test_repeated_invalid_assignment_cannot_manufacture_citations():
    draft, context = fixture()
    calls = AsyncMock(return_value={path: ["invented"] for path in claim_fields(draft)})
    refs, unsupported = await assign_sources(
        rag_pipeline.rag_generator_agent, context, draft, call=calls
    )
    assert calls.await_count == 2
    assert refs == [] and set(unsupported) == claim_fields(draft)


@pytest.mark.asyncio
async def test_assignment_supports_multiple_chunks_and_escaped_product_labels():
    draft, context = fixture()
    draft.characteristics["Материал/тип~"] = "сталь"
    context = build_context([*context["sources"], {
        "chunk_id": "c2", "document_id": "doc", "page": 2,
        "section": "Материалы", "text": "Материал сталь",
    }], 2000)
    payload = {path: [1] for path in claim_fields(draft)}
    payload["/characteristics/Материал~1тип~0"] = [2]
    payload["/description"] = [1, 2]
    refs, unsupported = await assign_sources(
        rag_pipeline.rag_generator_agent, context, draft,
        call=AsyncMock(return_value=payload),
    )
    assert not unsupported
    by_id = {ref.chunk_id: ref.fields for ref in refs}
    assert "/description" in by_id["c1"] and "/description" in by_id["c2"]
    assert "/characteristics/Материал~1тип~0" in by_id["c2"]


@pytest.mark.asyncio
async def test_low_confidence_cannot_bypass_missing_critic_evidence(monkeypatch):
    from app.schemas import SourceRef

    draft, context = fixture()
    draft.confidence = 0.1
    draft.sources = [SourceRef(chunk_id="c1", fields=sorted(claim_fields(draft)))]
    assignments = {path: [1] for path in claim_fields(draft)}
    assignments["/description"] = []
    monkeypatch.setattr(rag_pipeline, "run_agent", AsyncMock(return_value=assignments))
    monkeypatch.setattr(rag_pipeline.chunks, "get_chunks_by_ids",
                        lambda _: {"c1": context["sources"][0]})
    monkeypatch.setattr(rag_pipeline.jobs, "save_citation_check", lambda *args: None)
    report = await rag_pipeline.critique(context, "KTL-1700", draft)
    errors = rag_pipeline.check_critic("job", context, draft, report)
    assert report.verdict == "regenerate"
    assert "No verified citation for /description" in errors


def test_important_fields_cannot_disappear_from_content():
    draft, _ = fixture()
    data = draft.model_dump()
    data["missing_fields"] = ["Наличие розетки"]
    with pytest.raises(ValidationError, match="important product field"):
        RAGDraft.model_validate(data)
    data["characteristics"].update({"Гарантия": "24 месяца", "Цвет": "белый"})
    data["missing_fields"] = ["Страна-производитель"]
    assert RAGDraft.model_validate(data)


@pytest.mark.asyncio
async def test_missing_important_fields_are_repaired_before_evidence_assignment(monkeypatch):
    draft, context = fixture()
    invalid = draft.model_dump()
    invalid["missing_fields"] = []
    calls = AsyncMock(side_effect=[
        invalid, draft.model_dump(), {path: [1] for path in claim_fields(draft)},
    ])
    monkeypatch.setattr(rag_pipeline, "run_agent", calls)
    result = await rag_pipeline.generate(context, "KTL-1700")
    assert set(result.missing_fields) == {"Гарантия", "Цвет", "Страна-производитель"}
    assert calls.await_count == 3
    assert calls.call_args.args[0].name == "RAGGenerator.evidence"
