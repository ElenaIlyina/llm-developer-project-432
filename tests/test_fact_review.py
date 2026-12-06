import json
from unittest.mock import AsyncMock

import pytest
from pydantic import ValidationError

from app.agents.prompts import rag_critic_agent
from app.schemas.cards import CardDraft
from app.services.fact_review import batch_schema, review_statements, statements


def setup():
    draft = CardDraft(title="МиксерПро", description="Металлический корпус.")
    context = {
        "sources": [{"chunk_id": "c1", "text": "МиксерПро. Металлическая ножка."}],
        "fact_review_version": 1,
    }
    return draft, context


def decision(subject="корпус", quote="Металлическая ножка."):
    return {
        "subject": subject,
        "property": "материал",
        "value": "металл",
        "supported": True,
        "source_index": 1,
        "quote": quote,
        "reason": "Подтверждено",
    }


@pytest.mark.parametrize(
    "subject,quote",
    [
        ("корпус", "Металлическая ножка."),
        ("ножка", "Металлическая ножка."),
        ("корпус", "Металлический корпус."),
    ],
)
def test_positive_witness_cannot_switch_component_or_invent_quote(subject, quote):
    draft, context = setup()
    atom = next(a for a in statements(draft) if a["field"] == "/description")
    schema = batch_schema([atom], context)
    with pytest.raises(ValidationError):
        schema.model_validate({atom["id"]: decision(subject, quote)})


def test_every_sentence_is_preserved_and_decimal_name_is_not_split():
    atoms = statements(CardDraft(title="Модель 1.7", description="Ножка стальная. Стакан 1,5 л."))
    assert len(atoms) == 3
    assert {a["text"].rstrip(".") for a in atoms} == {
        "Ножка стальная",
        "Стакан 1,5 л",
        "Модель 1.7",
    }


@pytest.mark.asyncio
async def test_repeated_invalid_approval_blocks_whole_field_without_rewriting():
    draft, context = setup()
    before = draft.model_dump()
    atoms = statements(draft)
    payload = {
        a["id"]: (decision() if a["field"] == "/description" else decision("товар", "МиксерПро."))
        for a in atoms
    }
    call = AsyncMock(return_value=payload)
    refs, issues = await review_statements(rag_critic_agent, context, draft, call=call)
    assert call.await_count == 2 and not refs and issues
    assert draft.model_dump() == before


@pytest.mark.asyncio
async def test_one_unsupported_sentence_blocks_otherwise_supported_field():
    draft, context = setup()
    draft.description = "Металлическая ножка. Металлический корпус."

    def response(agent, prompt):
        result = {}
        for atom in json.loads(prompt)["statements"]:
            supported = "корпус" not in atom["text"]
            result[atom["id"]] = {
                "subject": "ножка" if "ножка" in atom["text"] else "товар",
                "property": "материал",
                "value": atom["text"],
                "supported": supported,
                "source_index": 1 if supported else None,
                "quote": "Металлическая ножка."
                if "ножка" in atom["text"]
                else ("МиксерПро." if supported else ""),
                "reason": "Подтверждено" if supported else "Нет данных о корпусе",
            }
        return result

    refs, issues = await review_statements(
        rag_critic_agent, context, draft, call=AsyncMock(side_effect=response)
    )
    assert issues and all("/description" not in r.fields for r in refs)


@pytest.mark.asyncio
async def test_timeout_blocks_unreviewed_fields_without_starting_model(monkeypatch):
    from app.services import fact_review

    draft, context = setup()
    call = AsyncMock()
    monkeypatch.setattr(fact_review, "REVIEW_TIMEOUT_S", 0)
    refs, issues = await fact_review.review_statements(rag_critic_agent, context, draft, call=call)
    assert not refs and any("time budget" in issue for issue in issues)
    call.assert_not_awaited()


@pytest.mark.asyncio
async def test_statement_limit_never_truncates_to_an_approval(monkeypatch):
    from app.services import fact_review

    draft, context = setup()
    call = AsyncMock()
    monkeypatch.setattr(fact_review, "MAX_STATEMENTS", 1)
    refs, issues = await fact_review.review_statements(rag_critic_agent, context, draft, call=call)
    assert not refs and issues
    call.assert_not_awaited()


def test_real_same_component_quote_can_be_approved():
    draft, context = setup()
    context["sources"][0]["text"] = "МиксерПро. Металлический корпус."
    atom = next(a for a in statements(draft) if a["field"] == "/description")
    result = batch_schema([atom], context).model_validate(
        {atom["id"]: decision("корпус", "Металлический корпус.")}
    )
    assert getattr(result, atom["id"]).supported


def test_correct_fact_in_uncited_document_cannot_rescue_wrong_reference():
    draft, context = setup()
    context["sources"].append({"chunk_id": "other", "text": "Металлический корпус."})
    atom = next(a for a in statements(draft) if a["field"] == "/description")
    atom["source_indices"] = [1]
    answer = decision("корпус", "Металлический корпус.")
    answer["source_index"] = 2
    with pytest.raises(ValidationError):
        batch_schema([atom], context).model_validate({atom["id"]: answer})


@pytest.mark.asyncio
@pytest.mark.parametrize("bad_recheck", [False, True])
async def test_already_preserved_order_condition_is_rechecked_once_without_auto_approval(
    bad_recheck,
):
    draft = CardDraft(title="МиксерПро", description="Цена 2190 ₽ при заказе от 100 шт.")
    context = {
        "sources": [{"chunk_id": "c1", "text": "МиксерПро. Цена от 100 шт.: 2 190 ₽."}],
        "fact_review_version": 2,
    }
    atoms = statements(draft)
    data = {}
    for atom in atoms:
        data[atom["id"]] = {
            "subject": "товар",
            "property": "факт",
            "value": atom["text"],
            "supported": atom["field"] != "/description",
            "source_index": 1 if atom["field"] != "/description" else None,
            "quote": "МиксерПро." if atom["field"] != "/description" else "",
            "reason": "Подтверждено"
            if atom["field"] != "/description"
            else "Цена только при заказе от 100 шт.",
        }
    fixed = {k: dict(v) for k, v in data.items()}
    for atom in atoms:
        if atom["field"] == "/description":
            fixed[atom["id"]].update(
                supported=True,
                source_index=1,
                quote="Цена от 100 шт.: 2 190 ₽.",
                reason="Условие сохранено",
            )
    call = AsyncMock(side_effect=[data, {"bad": True} if bad_recheck else fixed])
    refs, issues = await review_statements(rag_critic_agent, context, draft, call=call)
    assert call.await_count == 2
    assert bool(issues) == bad_recheck
    assert any("/description" in ref.fields for ref in refs) != bad_recheck
    assert "stated_minimum_orders" in call.call_args.args[1]


def test_header_conditions_are_kept_in_statement_context():
    draft = CardDraft(
        title="МиксерПро", description="Описание", characteristics={"Цена, шт. от 100": "2190 ₽"}
    )
    atom = next(
        a
        for a in statements(draft, include_labels=True)
        if a["field"].startswith("/characteristics/")
    )
    assert atom["field_text"] == "Цена, шт. от 100: 2190 ₽"


def test_compact_review_keeps_component_binding_without_repeating_fact():
    draft, context = setup()
    context["fact_review_version"] = 3
    atom = next(a for a in statements(draft, compact=True) if a["field"] == "/description")
    assert atom["fact"]["subject"] == ["housing"]
    assert atom["fact"]["value"] == "Металлический корпус"
    schema = batch_schema([atom], context)
    compact = {
        "supported": True,
        "source_index": 1,
        "quote": "Металлическая ножка.",
        "reason": "Подтверждено",
    }
    with pytest.raises(ValidationError):
        schema.model_validate({atom["id"]: compact})
    context["sources"][0]["text"] = "Металлический корпус."
    compact["quote"] = "Металлический корпус."
    assert getattr(schema.model_validate({atom["id"]: compact}), atom["id"]).supported
    properties = schema.model_json_schema()["$defs"]["StatementDecision"]["properties"]
    assert set(properties) == {"supported", "source_index", "quote", "reason"}


@pytest.mark.asyncio
@pytest.mark.parametrize("cited", [False, True])
async def test_compact_statements_always_expose_the_allowed_source_scope(cited):
    from app.rag.context import claim_fields
    from app.schemas.cards import SourceRef

    draft, context = setup()
    context["fact_review_version"] = 3
    context["sources"].append({"chunk_id": "c2", "text": "Другой источник."})
    if cited:
        draft.sources = [SourceRef(chunk_id="c2", fields=sorted(claim_fields(draft)))]

    async def answer(agent, prompt):
        payload = json.loads(prompt)
        assert all(
            atom["source_indices"] == ([2] if cited else [1, 2]) for atom in payload["statements"]
        )
        return {
            atom["id"]: {
                "supported": False,
                "source_index": None,
                "quote": "",
                "reason": "Недостаточно подтверждения",
            }
            for atom in payload["statements"]
        }

    refs, issues = await review_statements(
        rag_critic_agent, context, draft, call=AsyncMock(side_effect=answer)
    )
    assert not refs and issues


@pytest.mark.asyncio
async def test_absent_component_is_rejected_before_a_model_call():
    draft = CardDraft(title="МиксерПро", description="Металлический корпус.")
    context = {
        "fact_review_version": 3,
        "sources": [{"chunk_id": "c1", "text": "Модель МиксерПро; Металлическая ножка."}],
    }
    call = AsyncMock()
    refs, issues = await review_statements(rag_critic_agent, context, draft, call=call)
    assert any("/description" in issue for issue in issues)
    assert all("/description" not in ref.fields for ref in refs)
    call.assert_not_awaited()


@pytest.mark.asyncio
async def test_named_product_counterevidence_goes_to_review_with_selected_identity():
    draft = CardDraft(
        title="Модель А", description="Мощность 800 Вт.", characteristics={"Модель": "А"}
    )
    context = {
        "fact_review_version": 3,
        "sources": [{"chunk_id": "c1", "text": "Модель Б. Мощность 800 Вт."}],
    }

    async def answer(agent, prompt):
        payload = json.loads(prompt)
        assert payload["selected_product"]["model"] == "А"
        return {
            a["id"]: {
                "supported": False,
                "source_index": None,
                "quote": "",
                "reason": "Другой товар",
            }
            for a in payload["statements"]
        }

    call = AsyncMock(side_effect=answer)
    refs, issues = await review_statements(rag_critic_agent, context, draft, call=call)
    assert not refs and issues and call.await_count == 1
