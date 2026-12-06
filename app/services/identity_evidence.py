"""Prove literal identity fields from uniquely labelled source values, without inference."""

import re
import unicodedata

from app.parsers.common import SKU_PATTERN

NEXT_LABEL = r"бренд|модель|артикул|sku|мощность|материал|цена|вес|объём|цвет|гарантия|питание|количество|страна"
LABEL = re.compile(
    r"(?:^|[;\n:.])\s*(бренд|модель|артикул|sku)\b\s*:?\s*([^;\n|]+?)"
    r"(?=\.\s+(?:" + NEXT_LABEL + r")\b|[;\n|]|$)",
    re.I,
)
KINDS = {"бренд": "brand", "модель": "model", "артикул": "sku", "sku": "sku"}
FIELDS = {
    "/characteristics/Бренд": "brand",
    "/characteristics/Модель": "model",
    "/characteristics/Артикул": "sku",
    "/characteristics/SKU": "sku",
}
RESERVED = {
    "бренд",
    "модель",
    "артикул",
    "sku",
    "мощность",
    "объём",
    "вес",
    "цвет",
    "материал",
    "гарантия",
    "питание",
    "страна-производитель",
}


def normalized(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split()).rstrip(" .")


def identity_quote(atom, source):
    text = source["text"]
    if len(set(SKU_PATTERN.findall(text))) > 1:
        return None
    labelled = {}
    spans = []
    for match in LABEL.finditer(text):
        kind = KINDS[match[1].casefold()]
        value = normalized(match[2])
        if value in RESERVED:
            return None  # Empty vertical cells must not consume the next field's label.
        if not value:
            continue
        labelled.setdefault(kind, set()).add(value)
        spans.append((value, kind, match.start(), match.end()))
    # Never combine identity fields from an ambiguous catalogue chunk.
    if not labelled or any(len(values) > 1 for values in labelled.values()):
        return None
    field, value = atom["field"], normalized(atom["text"])
    kind = FIELDS.get(field)
    used = []
    if kind:
        used = [span for span in spans if span[1] == kind and span[0] == value]
    elif field in {"/title", "/seo/title"}:
        remaining = value
        for span in sorted(spans, key=lambda x: len(x[0]), reverse=True):
            pattern = r"(?<!\w)" + re.escape(span[0]) + r"(?!\w)"
            remaining, count = re.subn(pattern, " ", remaining)
            if count:
                used.append(span)
        if re.sub(r"[\s,;:«»\"\'()—–-]", "", remaining):
            return None
    elif field.startswith("/seo/keywords/"):
        used = [span for span in spans if span[0] == value]
    else:
        # An entire clause such as "Модель 1.7", without any extra predicate.
        statement = re.fullmatch(r"(бренд|модель|артикул|sku)\s*:?\s+(.+)", value, re.I)
        if statement:
            kind = KINDS[statement[1].casefold()]
            used = [span for span in spans if span[1] == kind and span[0] == statement[2]]
    if not used:
        return None
    quote = text[min(span[2] for span in used) : max(span[3] for span in used)].strip()
    return quote if len(quote) <= 600 else None


def compatible_product(product, source):
    """Counterevidence about model identity prevents automatic field approval."""
    sku = product.get("sku")
    source_sku = source.get("sku")
    if sku and source_sku:
        return normalized(sku) == normalized(source_sku)
    models = {
        normalized(m[2])
        for m in LABEL.finditer(source["text"])
        if KINDS[m[1].casefold()] == "model" and normalized(m[2])
    }
    if len(models) > 1:
        return False
    if not models:
        return True  # No contrary named identity; the document scope still applies.
    if product.get("model"):
        return normalized(product["model"]) in models
    return bool(identity_quote({"field": "/title", "text": product.get("title", "")}, source))
