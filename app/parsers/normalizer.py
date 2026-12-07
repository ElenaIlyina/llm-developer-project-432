import re
import unicodedata
from collections import defaultdict
from dataclasses import replace

from app.parsers.types import Block


def normalize_text(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).replace("\r\n", "\n").replace("\r", "\n")
    text = text.replace("\u00ad", "")
    text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", "", text)
    text = re.sub(r"([^\W\d_])[-‐]\s*\n\s*([^\W\d_])", r"\1\2", text)
    text = re.sub(r"[^\S\n]+", " ", text)
    text = "\n".join(line.strip() for line in text.splitlines())
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def _signature(line: str) -> str:
    return re.sub(
        r"\b(?:стр\.?|page)\s*\d+(?:\s*(?:из|of|/)\s*\d+)?", "page #", line, flags=re.IGNORECASE
    )


def normalize_blocks(blocks: list[Block]) -> list[Block]:
    # Only repeated edge lines on physical pages are candidates, not repeated body text.
    pages = {block.page for block in blocks if block.page_kind == "physical"}
    occurrences = defaultdict(set)
    for block in blocks:
        if block.page_kind != "physical" or block.kind != "text":
            continue
        lines = [line for line in normalize_text(block.text).splitlines() if line]
        for line in lines[:2] + lines[-2:]:
            if len(line) <= 200:
                occurrences[_signature(line)].add(block.page)
    threshold = max(2, len(pages) // 2 + 1)
    repeated = {line for line, seen in occurrences.items() if len(seen) >= threshold}
    result = []
    for block in blocks:
        text = normalize_text(block.text)
        if block.page_kind == "physical" and block.kind == "text":
            lines = text.splitlines()
            edge = set(range(min(2, len(lines)))) | set(range(max(0, len(lines) - 2), len(lines)))
            text = "\n".join(
                line
                for index, line in enumerate(lines)
                if index not in edge or _signature(line) not in repeated
            ).strip()
        if text:
            result.append(
                replace(block, text=text, section=normalize_text(block.section) or "Основной текст")
            )
    return result


clean_text = normalize_text
normalize = normalize_blocks
