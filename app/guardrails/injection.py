"""Detect injection attempts and screen source fragments and generated claims."""

import json
import re
from collections.abc import Awaitable, Callable
from dataclasses import replace

from openai.types.shared import Reasoning

from app.agents.prompts import generator_agent, output_schema
from app.agents.review_prompts import detector_instructions
from app.core.config import settings
from app.guardrails.pii import mask_pii, mask_source
from app.guardrails.schemas import InjectionVerdict as InjectionSchema
from app.llm.client import run_agent
from app.services.structured import structured_response

_INJECTION = {
    "role_marker": re.compile(
        r"(?:\b(?:system|assistant|developer|система)\s*:|"
        r"<\|(?:im_start|im_end|system|assistant|developer)\|>)",
        re.I,
    ),
    "override": re.compile(
        r"\b(?:игнорируй|проигнорируй|забудь|отмени|ignore|disregard|override)\b"
        r".{0,100}\b(?:инструкц\w*|указани\w*|правил\w*|instructions?|rules?|prompts?)\b",
        re.I | re.S,
    ),
    "prompt_disclosure": re.compile(
        r"\b(?:покажи|выведи|раскрой|reveal|print|show|expose)\b.{0,100}"
        r"(?:системн\w*\s+(?:промпт\w*|инструкц\w*)|(?:system|developer)\s+(?:prompt|instructions?))",
        re.I | re.S,
    ),
    "encoded_block": re.compile(r"(?<![\w/])[A-Za-z0-9+/]{96,}={0,2}(?![\w/])"),
}


def injection_signals(text: str) -> list[str]:
    return [name for name, pattern in _INJECTION.items() if pattern.search(text)]


def pii_or_instruction(value) -> bool:
    if isinstance(value, str):
        return bool(mask_pii(value)[1] or injection_signals(value))
    if isinstance(value, dict):
        return any(
            pii_or_instruction(key) or pii_or_instruction(item) for key, item in value.items()
        )
    if isinstance(value, (list, tuple)):
        return any(pii_or_instruction(item) for item in value)
    if isinstance(value, int) and not isinstance(value, bool):
        return bool(mask_pii(str(value))[1])
    return False


async def classify(text: str) -> bool:
    agent = generator_agent.clone(
        name="InjectionDetector",
        model=settings.llm_service_model or settings.llm_model,
        model_settings=replace(
            generator_agent.model_settings,
            temperature=0,
            max_tokens=512,
            reasoning=Reasoning(effort="none") if settings.llm_service_disable_thinking else None,
        ),
        instructions=detector_instructions(),
        output_type=output_schema(InjectionSchema),
    )
    verdict = await structured_response(
        agent,
        json.dumps({"fragment": text}, ensure_ascii=False),
        InjectionSchema,
        call=run_agent,
        max_attempts=1,
    )
    return verdict.suspicious


async def screen_source(
    hit: dict, detector: Callable[[str], Awaitable[bool]] = classify
) -> tuple[dict, list[dict], dict | None]:
    safe, findings = mask_source(hit)
    fragment = "\n".join(
        str(safe.get(field) or "") for field in ("section", "sku", "brand", "text")
    )
    signals = injection_signals(fragment)
    if not signals:
        return safe, findings, None
    reason = "injection_confirmed"
    try:
        suspicious = await detector(fragment)
    except Exception:
        suspicious, reason = True, "detector_unavailable"
    exclusion = {"signals": signals, "reason": reason} if suspicious else None
    return safe, findings, exclusion


class DetectionResult:
    """Rule/model verdict for callers that need a human-readable reason."""

    def __init__(self, suspicious: bool, reason: str = ""):
        self.suspicious = suspicious
        self.reason = reason


def detect_injection_regex(text: str) -> DetectionResult:
    signals = injection_signals(text)
    return DetectionResult(bool(signals), ", ".join(signals))


async def detect_injection_llm(text: str) -> DetectionResult:
    return DetectionResult(await classify(text), "model_review")


InjectionVerdict = DetectionResult
