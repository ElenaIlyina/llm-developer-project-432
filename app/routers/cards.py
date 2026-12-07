"""Синхронный вариант: весь пайплайн внутри запроса (шаг 1 практики)."""

from fastapi import APIRouter, HTTPException

from app.schemas import CardDraft, JobIn
from app.schemas.cards import CardFieldRepairIn
from app.services.json_utils import EmptyModelResponse
from app.services.pipeline import run_text_pipeline as run_pipeline
from app.services.structured import StructuredOutputError, repair_card_field

router = APIRouter(tags=["cards"])


@router.post("/cards", response_model=CardDraft)
async def create_card(body: JobIn) -> CardDraft:
    try:
        draft, _attempts, _verdict = await run_pipeline(body.supplier_text)
        return draft
    except (StructuredOutputError, EmptyModelResponse) as exc:
        raise HTTPException(502, str(exc)) from exc


@router.post("/cards/repair-field", response_model=CardDraft)
async def repair_field(body: CardFieldRepairIn) -> CardDraft:
    try:
        return await repair_card_field(body.draft, body.field, body.instruction)
    except (StructuredOutputError, EmptyModelResponse) as exc:
        raise HTTPException(502, str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
