"""Detect and mask contacts, valid tax identifiers and card numbers."""

import re
from collections import Counter

_SEP = r"[ .\-\u00a0\u202f]"
_PHONE_SEP = r"[ .\-\t\r\n\u00a0\u202f]"
_PHONE = re.compile(
    rf"(?<![\w+])(?:\+7|8|7){_PHONE_SEP}*\(?[0-9]{{3}}\)?"
    rf"{_PHONE_SEP}*[0-9]{{3}}{_PHONE_SEP}*[0-9]{{2}}{_PHONE_SEP}*[0-9]{{2}}(?!\w)"
    r"|(?<![\w+])\+(?:[0-9][ ()\t\r\n\.\-\u00a0\u202f]*){7,14}[0-9](?!\w)"
)
_EMAIL = re.compile(r"(?<![\w.+-])[\w.%+\-]+@[\w-]+(?:\.[\w-]+)+", re.I)
_INN = re.compile(r"(?<!\w)(?:[0-9]{12}|[0-9]{10})(?!\w)")
_CARD = re.compile(rf"(?<!\w)[0-9](?:{_SEP}?[0-9]){{12,18}}(?!\w)")


def valid_inn(value: str) -> bool:
    digits = list(map(int, value))

    def check(weights, position):
        return sum(d * w for d, w in zip(digits, weights)) % 11 % 10 == digits[position]

    if len(set(digits)) < 2:
        return False
    if len(digits) == 10:
        return check((2, 4, 10, 3, 5, 9, 4, 6, 8), 9)
    return (
        len(digits) == 12
        and check((7, 2, 4, 10, 3, 5, 9, 4, 6, 8), 10)
        and check((3, 7, 2, 4, 10, 3, 5, 9, 4, 6, 8), 11)
    )


def valid_card(value: str) -> bool:
    digits = [int(char) for char in value if char.isdecimal()]
    if len(set(digits)) < 2:
        return False
    return (
        sum(
            (digit * 2 - 9 * (digit > 4)) if i % 2 else digit
            for i, digit in enumerate(reversed(digits))
        )
        % 10
        == 0
    )


class PIIEntity(dict):
    """Serializable finding with attribute access for API consumers."""

    @property
    def kind(self) -> str:
        return self["category"].lower()


def contains_pii(text: str) -> bool:
    return bool(mask_pii(text)[1])


_inn_checksum = valid_inn


def mask_pii(text: str) -> tuple[str, list[dict]]:
    matches = []
    for kind, pattern, valid in (
        ("EMAIL", _EMAIL, None),
        ("CARD", _CARD, valid_card),
        ("PHONE", _PHONE, None),
        ("INN", _INN, valid_inn),
    ):
        for match in pattern.finditer(text):
            if valid is None or valid(match.group()):
                matches.append((match.start(), match.end(), kind))
    output, findings, counts, end = [], [], Counter(), 0
    for start, stop, kind in sorted(matches, key=lambda span: (span[0], -span[1])):
        if start < end:
            continue
        counts[kind] += 1
        label = f"[{kind}_{counts[kind]}]"
        output.extend((text[end:start], label))
        findings.append(PIIEntity(category=kind, label=label))
        end = stop
    output.append(text[end:])
    return "".join(output), findings


def mask_source(source: dict) -> tuple[dict, list[dict]]:
    safe, findings = source.copy(), []
    for field in ("text", "section", "sku", "brand"):
        if isinstance(source.get(field), str):
            safe[field], found = mask_pii(source[field])
            findings.extend({"field": field, **item} for item in found)
    return safe, findings
