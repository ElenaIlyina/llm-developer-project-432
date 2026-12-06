"""Equivalent spellings of explicit quantities, with offsets in unchanged text."""

import re
import unicodedata
from decimal import Decimal

SPACE = r"[ \u00a0\u202f]"
NUMBER = rf"[+−-]?(?:\d{{1,3}}(?:{SPACE}\d{{3}})+|\d+)(?:[.,]\d+)?"
RUBLE = r"(?:₽|(?i:руб(?:лей|ля|ль)?\.?|rub))"
UNIT = (
    RUBLE + r"|(?i:киловатт(?:а|ов)?|квт|kw|ватт(?:а|ов)?|вт|w|"
    r"миллилитр(?:а|ов)?|мл|ml|литр(?:а|ов)?|л|l|"
    r"килограмм(?:а|ов)?|кг|kg|гц|hz)|В|V|°[ \t]*[CСcс]"
)
SUFFIX = re.compile(
    rf"(?<![\w.,+−–—-])(?P<raw>(?P<number>{NUMBER}){SPACE}*(?P<unit>{UNIT}))(?!\w)"
)
PREFIX = re.compile(
    rf"(?<!\w)(?P<raw>(?P<unit>{RUBLE}){SPACE}*(?P<number>{NUMBER}))"
    rf"(?!\w|[.,]\d|{SPACE}\d|[-–—]\d)"
)
HEADER_PREFIX = re.compile(
    rf",{SPACE}*(?P<raw>(?P<unit>{UNIT}){SPACE}+(?P<number>{NUMBER}))"
    rf"(?!\w|[.,]\d|{SPACE}\d|[-–—]\d)"
)
RANGE_BEFORE = re.compile(rf"{NUMBER}(?:{SPACE}*(?:{UNIT}))?{SPACE}*(?:[-–—]|до){SPACE}*$")
RANGE_AFTER = re.compile(rf"^{SPACE}*(?:[-–—]|до){SPACE}*[+−-]?\d")
MAX_ANNOTATIONS = 64


def _unit(raw: str) -> tuple[str, str]:
    key = unicodedata.normalize("NFKC", raw).casefold().replace(" ", "").rstrip(".")
    if key == "₽" or key.startswith("руб") or key == "rub":
        return "RUB", "₽"
    if key in {"квт", "kw"} or key.startswith("киловатт"):
        return "кВт", "кВт"
    if key in {"вт", "w"} or key.startswith("ватт"):
        return "Вт", "Вт"
    if key in {"мл", "ml"} or key.startswith("миллилитр"):
        return "мл", "мл"
    if key in {"л", "l"} or key.startswith("литр"):
        return "л", "л"
    if key in {"кг", "kg"} or key.startswith("килограмм"):
        return "кг", "кг"
    if key in {"гц", "hz"}:
        return "Гц", "Гц"
    if key in {"в", "v"}:
        return "В", "В"
    return "°C", "°C"


def numeric_tokens(text: str) -> list[dict]:
    """Recognize explicit units; never merge identifiers or infer currency/units."""
    candidates = sorted(
        (match for pattern in (SUFFIX, PREFIX, HEADER_PREFIX) for match in pattern.finditer(text)),
        key=lambda match: (match.start("raw"), -match.end("raw")),
    )
    result, end = [], 0
    for match in candidates:
        start, stop = match.span("raw")
        if start < end:
            continue
        if match.re is HEADER_PREFIX and re.search(
            r"\b(?:модель|артикул|sku|версия)\s*$", text[max(0, match.start()-80):match.start()], re.I
        ):
            continue
        if (match.re is HEADER_PREFIX and match["unit"] in {"В", "V"}
                and not re.search(r"напряж|питани|вольтаж", text[max(0, match.start()-80):match.start()], re.I)):
            continue
        if (RANGE_BEFORE.search(text[max(0, start - 120):start])
                or RANGE_AFTER.search(text[stop:stop + 120])):
            continue
        number = unicodedata.normalize("NFKC", match['number']).replace("−", "-")
        number = re.sub(r"\s", "", number).replace(",", ".")
        unit, display_unit = _unit(match['unit'])
        if unit == "RUB" and "." in number and len(number.split(".")[1]) > 2:
            continue  # A comma with three digits could be a foreign thousands separator.
        value = format(Decimal(number), "f")
        if "." in value:
            value = value.rstrip("0").rstrip(".")
        if Decimal(value) == 0:
            value = "0"
        result.append({
            "raw": text[start:stop],
            "normalized": value + " " + display_unit,
            "value": value, "unit": unit,
            "char_start": start, "char_end": stop,
        })
        end = stop
    return result


def numeric_normalizations(text: str) -> list[dict]:
    return [item for item in numeric_tokens(text)
            if item["raw"] != item["normalized"]][:MAX_ANNOTATIONS]
