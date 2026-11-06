"""Стадии пайплайна: extract → generate → critique.

Каждая функция — один агент-шаг. Один и тот же код работает в трёх runtime:
- FastAPI-эндпоинт (шаг 1 практики),
- Celery-воркер (шаги 2-3),
- Temporal activity (шаг 4).
Это и есть выигрыш слоистой архитектуры.
"""
from typing import TypeVar

from pydantic import BaseModel

from app.agents.prompts import critic_agent, extractor_agent, generator_agent
from app.core.logging import get_logger
from app.llm.client import run_agent
from app.schemas import CardDraft, CritiqueReport, SupplierFacts

log = get_logger(__name__)

T = TypeVar("T", bound=BaseModel)


def _coerce(raw, model: type[T]) -> T:
    """Привести то, что вернула модель, к нужной Pydantic-схеме.

    Agents SDK при working strict-schema отдаёт готовый объект, иначе — строку.
    Строку сначала очищаем от markdown-обёртки, затем парсим.
    """
    if isinstance(raw, model):
        return raw
    return model.model_validate_json(_ensure_json(raw))


def _facts_prompt(facts: SupplierFacts) -> str:
    return "Факты о товаре:\n" + facts.model_dump_json(indent=2)


def _draft_prompt(facts: SupplierFacts, draft: CardDraft) -> str:
    return (
        _facts_prompt(facts)
        + "\n\nЧерновик карточки для проверки:\n"
        + draft.model_dump_json(indent=2)
    )


def _feedback_prompt(facts: SupplierFacts, feedback: list[str]) -> str:
    lines = "\n".join(f"- {item}" for item in feedback)
    return _facts_prompt(facts) + "\n\nЗамечания критика, учти:\n" + lines


async def extract(supplier_text: str) -> SupplierFacts:
    log.info("step_extract_start")
    raw = await run_agent(extractor_agent, supplier_text)
    return _coerce(raw, SupplierFacts)


async def generate(facts: SupplierFacts, feedback: list[str] | None = None) -> CardDraft:
    prompt = _feedback_prompt(facts, feedback) if feedback else _facts_prompt(facts)
    log.info("step_generate_start", has_feedback=bool(feedback))
    raw = await run_agent(generator_agent, prompt)
    return _coerce(raw, CardDraft)


async def critique(facts: SupplierFacts, draft: CardDraft) -> CritiqueReport:
    log.info("step_critique_start")
    raw = await run_agent(critic_agent, _draft_prompt(facts, draft))
    return _coerce(raw, CritiqueReport)


def _ensure_json(text) -> str:
    """Локальные модели иногда оборачивают JSON в ```json ... ``` — срезаем."""
    s = str(text).strip()
    if s.startswith("```"):
        if "\n" in s:
            s = s.split("\n", 1)[1]
        s = s.rsplit("```", 1)[0]
    return s.strip()


async def run_pipeline(supplier_text: str, max_attempts: int = 3):
    """Полный цикл: extract → (generate → critique → feedback)* → итог.

    Возвращает (итоговый черновик, число генераций, вердикт).
    """
    facts = await extract(supplier_text)
    feedback: list[str] = []
    draft: CardDraft | None = None
    attempts = 0
    verdict = "rejected"

    while attempts < max_attempts:
        attempts += 1
        draft = await generate(facts, feedback or None)
        report = await critique(facts, draft)
        if report.verdict == "approve":
            verdict = "approved"
            break
        feedback = report.issues
        log.info("pipeline_regenerate", attempt=attempts, issues=report.issues)

    return draft, attempts, verdict
