"""Public screening API for retrieved chunks and serialized model output."""

import re
from dataclasses import dataclass, field

from app.core.config import settings
from app.guardrails.pii import mask_pii, mask_source


@dataclass
class GuardReport:
    masked_pii: int = 0
    suspicious_chunks: list[str] = field(default_factory=list)
    exclusions: list[dict] = field(default_factory=list)

    @property
    def needs_review(self) -> bool:
        return len(self.suspicious_chunks) > settings.suspicious_chunk_limit


async def detect_injection_llm(text: str):
    from app.guardrails.injection import detect_injection_llm as detect

    return await detect(text)


async def guard_context(chunks: list[dict]) -> tuple[list[dict], GuardReport]:
    from app.guardrails.injection import injection_signals

    safe, report = [], GuardReport()
    for chunk in chunks:
        cleaned, findings = mask_source(chunk)
        report.masked_pii += len(findings)
        text = "\n".join(str(cleaned.get(k) or "") for k in ("text", "section", "sku", "brand"))
        if injection_signals(text):
            reason = "injection_confirmed"
            try:
                suspicious = (await detect_injection_llm(text)).suspicious
            except Exception:
                suspicious, reason = True, "detector_unavailable"
            if suspicious:
                report.suspicious_chunks.append(chunk["chunk_id"])
                report.exclusions.append({"chunk_id": chunk["chunk_id"], "reason": reason})
                continue
        safe.append(cleaned)
    return safe, report


def guard_output(text: str) -> tuple[str, list[str]]:
    from app.guardrails.injection import injection_signals

    cleaned, findings = mask_pii(text)
    issues = ["Personal data masked"] if findings else []
    if injection_signals(cleaned):
        issues.append("Instruction traces in model output")
    if re.search(r"(?<![\d.,])1\s*(?:рубл(?:ь|я|ей)|₽)", cleaned, re.I):
        issues.append("One-ruble price requires source verification")
    return cleaned, issues
