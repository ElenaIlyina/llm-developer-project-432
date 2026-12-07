"""Стадии пайплайна: extract → generate → critique.

Стадии переиспользуются синхронным HTTP-обработчиком и Temporal activities.
"""

from app.agents.prompts import (
    critic_agent,
    critique_prompt,
    extract_prompt,
    extractor_agent,
    generate_prompt,
    generator_agent,
)
from app.core.config import settings
from app.core.logging import get_logger
from app.llm.client import run_agent
from app.schemas import CardDraft, CritiqueReport, SupplierFacts
from app.services.structured import structured_response

log = get_logger(__name__)


async def extract(supplier_text: str) -> SupplierFacts:
    log.info("step_extract_start")
    return await structured_response(
        extractor_agent,
        extract_prompt(supplier_text),
        SupplierFacts,
        call=run_agent,
    )


async def generate(facts: SupplierFacts, feedback: list[str] | None = None) -> CardDraft:
    prompt = generate_prompt(facts, feedback)
    log.info("step_generate_start", has_feedback=bool(feedback))
    draft = await structured_response(generator_agent, prompt, CardDraft, call=run_agent)
    # Carry known gaps into the result even if the generator omits or overstates them.
    data = draft.model_dump()
    data["characteristics"] = dict(facts.characteristics)
    data["sources"] = []  # Plain-text input has no verified document/chunk identities yet.
    present = {name.casefold() for name in facts.characteristics}
    missing = [name for name in draft.missing_fields if name.casefold() not in present]
    missing += [name for name in facts.missing_fields if name.casefold() not in present]
    if not facts.characteristics and not missing:
        missing.append("Характеристики")
    data["missing_fields"] = missing
    if missing:
        data["confidence"] = min(draft.confidence, settings.confidence_threshold * 0.5)
    return CardDraft.model_validate(data)


async def critique(facts: SupplierFacts, draft: CardDraft) -> CritiqueReport:
    log.info("step_critique_start")
    return await structured_response(
        critic_agent,
        critique_prompt(facts, draft),
        CritiqueReport,
        call=run_agent,
    )


async def run_text_pipeline(
    supplier_text: str, max_attempts: int = 3, *, review_unknown_confidence: bool = True
):
    """Полный цикл: extract → (generate → critique → feedback)* → итог.

    Возвращает (итоговый черновик, число генераций, вердикт).
    """
    if not 1 <= max_attempts <= 3:
        raise ValueError("max_attempts must be between 1 and 3")
    facts = await extract(supplier_text)
    feedback: list[str] = []
    draft: CardDraft | None = None
    attempts = 0
    verdict = "rejected"

    while attempts < max_attempts:
        attempts += 1
        draft = await generate(facts, feedback or None)
        report = await critique(facts, draft)
        if draft.confidence < settings.confidence_threshold and (
            review_unknown_confidence or draft.confidence > 0 or draft.missing_fields
        ):
            verdict = "awaiting_approval"
            break
        if report.verdict == "approve":
            verdict = "approved"
            break
        feedback = report.issues
        log.info("pipeline_regenerate", attempt=attempts, issues=report.issues)

    return draft, attempts, verdict



async def run_pipeline(supplier_text: str, max_attempts: int = 3):
    """Public four-part result; approval is the critic verdict, not publication."""
    draft, attempts, verdict = await run_text_pipeline(supplier_text, max_attempts, review_unknown_confidence=False)
    status = {"approved": "done", "awaiting_approval": "needs_review", "rejected": "rejected"}[verdict]
    return draft, attempts, verdict, status
