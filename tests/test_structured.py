import json
from unittest.mock import AsyncMock

import pytest

from app.agents.prompts import generator_agent
from app.schemas import CardDraft, SupplierFacts
from app.services import pipeline, structured
from app.services.json_utils import EmptyModelResponse


def raw_card(**changes):
    return {
        "title": "Блендер 800 Вт",
        "description": "Описание, которое нельзя переписывать.",
        "characteristics": {"Мощность": "800 Вт"},
        "benefits": ["Удобный"],
        "seo": {"title": "Блендер", "description": "800 Вт", "keywords": ["блендер"]},
        "confidence": 0.95,
        "missing_fields": [],
        "sources": [],
        **changes,
    }


@pytest.mark.asyncio
async def test_invalid_json_is_sent_back_with_parse_error_and_original_answer():
    call = AsyncMock(side_effect=['{"title":', json.dumps(raw_card())])
    card = await structured.structured_response(
        generator_agent, "source facts", CardDraft, call=call
    )
    assert card.title == "Блендер 800 Вт"
    prompt = call.call_args_list[1].args[1]
    assert "Invalid JSON" in prompt
    assert '{"title":' in prompt
    assert "source facts" in prompt
    assert call.await_count == 2


@pytest.mark.asyncio
async def test_empty_output_fails_without_fabricating_or_repeating_card():
    call = AsyncMock(return_value=" ")
    with pytest.raises(EmptyModelResponse):
        await structured.structured_response(generator_agent, "facts", CardDraft, call=call)
    assert call.await_count == 1


@pytest.mark.asyncio
async def test_invalid_title_is_repaired_without_regenerating_other_fields():
    original = raw_card(title="Очень длинный заголовок " * 10)
    call = AsyncMock(side_effect=[json.dumps(original), '{"title":"Короткий заголовок"}'])
    card = await structured.structured_response(generator_agent, "facts", CardDraft, call=call)
    assert card.title == "Короткий заголовок"
    for field, value in original.items():
        if field != "title":
            assert card.model_dump()[field] == value
    repair_agent, repair_prompt = call.call_args_list[1].args
    assert repair_agent.name == "Generator.repair.title"
    assert "string_too_long" in repair_prompt
    assert original["description"] in repair_prompt
    assert call.await_count == 2


@pytest.mark.asyncio
async def test_patch_cannot_overwrite_description_and_has_shared_budget():
    original = raw_card(title="x" * 61)
    call = AsyncMock(
        side_effect=[
            json.dumps(original),
            '{"title":"Good", "description":"Changed"}',
            '{"title":"Good"}',
        ]
    )
    result = await structured.structured_response(
        generator_agent, "facts", CardDraft, call=call, max_attempts=3
    )
    assert result.description == original["description"]
    assert call.await_count == 3
    assert "extra_forbidden" in call.call_args_list[2].args[1]


@pytest.mark.asyncio
async def test_repair_stops_at_budget_and_keeps_failure_observable():
    call = AsyncMock(return_value="not JSON")
    with pytest.raises(structured.StructuredOutputError, match="after 3 attempts"):
        await structured.structured_response(
            generator_agent, "facts", CardDraft, call=call, max_attempts=3
        )
    assert call.await_count == 3


@pytest.mark.asyncio
async def test_long_title_repair_is_bounded_too():
    call = AsyncMock(side_effect=[json.dumps(raw_card(title="x" * 61))] + ['{"title":""}'] * 2)
    with pytest.raises(structured.StructuredOutputError):
        await structured.structured_response(
            generator_agent, "facts", CardDraft, call=call, max_attempts=3
        )
    assert call.await_count == 3


@pytest.mark.asyncio
async def test_incomplete_facts_force_missing_fields_and_low_confidence(monkeypatch):
    call = AsyncMock(return_value=json.dumps(raw_card(characteristics={"Цвет": "Красный"})))
    monkeypatch.setattr(pipeline, "run_agent", call)
    facts = SupplierFacts(product_name="Товар", missing_fields=["Цвет", "Гарантия"])
    result = await pipeline.generate(facts)
    assert result.characteristics == {}
    assert {"Цвет", "Гарантия"} <= set(result.missing_fields)
    assert result.confidence < pipeline.settings.confidence_threshold


@pytest.mark.asyncio
async def test_scarce_text_returns_card_and_manual_review_verdict(monkeypatch):
    call = AsyncMock(
        side_effect=[
            '{"product_name":"Товар","characteristics":{},"missing_fields":["Характеристики"]}',
            json.dumps(
                raw_card(characteristics={}, confidence=0.2, missing_fields=["Характеристики"])
            ),
            '{"verdict":"regenerate","issues":["Не хватает данных"]}',
        ]
    )
    monkeypatch.setattr(pipeline, "run_agent", call)
    draft, attempts, verdict = await pipeline.run_text_pipeline("Товар. Хороший.")
    assert draft.missing_fields
    assert draft.confidence < pipeline.settings.confidence_threshold
    assert (attempts, verdict) == (1, "awaiting_approval")
    assert call.await_count == 3


@pytest.mark.asyncio
async def test_pipeline_repairs_only_title_without_repeating_extraction(monkeypatch):
    responses = iter(
        [
            {"product_name": "Блендер", "characteristics": {"Мощность": "800 Вт"}},
            raw_card(title="x" * 61),
            {"title": "Короткий заголовок"},
            {"verdict": "approve", "issues": []},
        ]
    )
    names = []

    async def call(agent, prompt):
        names.append(agent.name)
        return json.dumps(next(responses), ensure_ascii=False)

    monkeypatch.setattr(pipeline, "run_agent", call)
    result, attempts, verdict = await pipeline.run_text_pipeline("Блендер 800 Вт")
    assert names == ["Extractor", "Generator", "Generator.repair.title", "Critic"]
    assert result.description == raw_card()["description"]
    assert result.seo.model_dump() == raw_card()["seo"]
    assert (attempts, verdict) == (1, "approved")
