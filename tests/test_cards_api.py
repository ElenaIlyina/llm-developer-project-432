from unittest.mock import AsyncMock

import pytest
from fastapi import HTTPException

from app.routers import cards
from app.schemas.cards import CardDraft, CardFieldRepairIn
from app.schemas.jobs import JobIn
from app.services.json_utils import EmptyModelResponse
from app.services.structured import StructuredOutputError


@pytest.mark.asyncio
async def test_repair_endpoint_accepts_invalid_title_and_returns_valid_card(monkeypatch):
    original = {"title": "x" * 100, "description": "Keep this", "confidence": 0.7}
    repaired = CardDraft(title="Short", description="Keep this", confidence=0.7)
    repair = AsyncMock(return_value=repaired)
    monkeypatch.setattr(cards, "repair_card_field", repair)
    body = CardFieldRepairIn(draft=original, field="title")
    assert await cards.repair_field(body) == repaired
    assert repair.call_args.args[0]["description"] == "Keep this"


@pytest.mark.asyncio
@pytest.mark.parametrize("error", [EmptyModelResponse("empty"), StructuredOutputError("invalid")])
async def test_sync_card_exposes_model_output_error_as_502(monkeypatch, error):
    monkeypatch.setattr(cards, "run_pipeline", AsyncMock(side_effect=error))
    with pytest.raises(HTTPException) as exc:
        await cards.create_card(JobIn(supplier_text="Товар"))
    assert exc.value.status_code == 502
