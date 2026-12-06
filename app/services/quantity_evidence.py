"""Compare explicit quantities to cited evidence using exact decimal unit conversions."""

import re
from decimal import Decimal

from app.parsers.common import SKU_PATTERN
from app.parsers.numbers import NUMBER, numeric_tokens
from app.rag.context import claim_values

# Canonical dimensions are deliberately small; no inferred measurements or rounding.
UNITS = {
    "RUB": ("price", Decimal(1), "RUB"),
    "Вт": ("power", Decimal(1), "Вт"),
    "кВт": ("power", Decimal(1000), "Вт"),
    "л": ("volume", Decimal(1), "л"),
    "мл": ("volume", Decimal("0.001"), "л"),
    "кг": ("mass", Decimal(1), "кг"),
    "В": ("voltage", Decimal(1), "В"),
    "Гц": ("frequency", Decimal(1), "Гц"),
    "°C": ("temperature", Decimal(1), "°C"),
}
COUNT = r"\d+(?:[ \u00a0\u202f]\d{3})*"
PRICE_ORDER = re.compile(
    r"\b(?:от\s+(" + COUNT + r")\s*(?:шт\b|штук\b)|шт\.?\s+от\s+(" + COUNT + r")(?!\w))", re.I
)


def minimum_orders(text):
    return {
        str(int(re.sub(r"\s", "", m.group(1) or m.group(2)))) for m in PRICE_ORDER.finditer(text)
    }


def quantities(text):
    result = set()
    for item in numeric_tokens(text):
        if item["unit"] in UNITS:
            dimension, multiplier, _ = UNITS[item["unit"]]
            result.add((dimension, Decimal(item["value"]) * multiplier))
    # A year abbreviation cannot become mass just because weight occurs nearby.
    label = r"\b(?:вес(?:а|ом)?|масс(?:а|ы|ой))(?:\s+(?:изделия|товара|нетто|брутто))?"
    gram = r"(?:грамм(?:а|ов)?|g|г)(?!\w)"
    patterns = [
        label + r"\s*[:=]?\s*(?P<n>" + NUMBER + r")\s*" + gram,
        label + r"\s*,\s*" + gram + r"\.?\s*[:=]?\s*(?P<n>" + NUMBER + r")(?!\w)",
    ]
    for pattern in patterns:
        for match in re.finditer(pattern, text, re.I):
            value = re.sub(r"\s", "", match["n"]).replace(",", ".").replace("−", "-")
            result.add(("mass", Decimal(value) / 1000))
    return result


def _field_text(path, value):
    if not path.startswith("/characteristics/"):
        return value
    key = path.split("/", 2)[2].replace("~1", "/").replace("~0", "~")
    return key + " " + value


def target_sku(draft, context):
    explicit = [
        value
        for key, value in draft.characteristics.items()
        if key.casefold() in {"артикул", "sku"}
    ]
    text = " ".join(explicit) if explicit else context.get("query", "") or draft.title
    found = set(SKU_PATTERN.findall(text))
    return next(iter(found)) if len(found) == 1 else None


def check_quantities(draft, context, refs):
    visible = {s["chunk_id"]: s for s in context["sources"]}
    conflicts = {}
    sku = target_sku(draft, context)
    for path, value in claim_values(draft).items():
        cited = [visible[r.chunk_id] for r in refs if path in r.fields and r.chunk_id in visible]
        if sku and any(s.get("sku") and s["sku"].casefold() != sku.casefold() for s in cited):
            conflicts[path] = f"Evidence product check: {path}: cited source belongs to another SKU"
            continue
        wanted = quantities(_field_text(path, value))
        available = set().union(*(quantities(s["text"]) for s in cited))
        missing = wanted - available
        if missing:
            detail = ", ".join(f"{amount} ({dimension})" for dimension, amount in sorted(missing))
            conflicts[path] = f"Numeric quantity check: {path}: {detail} absent from cited evidence"
        # Quantity conditions are part of a price, never a free-standing marketing fact.
        if any(t["unit"] == "RUB" for t in numeric_tokens(_field_text(path, value))):
            required = set().union(*(minimum_orders(s["text"]) for s in cited))
            stated = minimum_orders(_field_text(path, value))
            if required and not required <= stated:
                conflicts[path] = (
                    f"Price condition check: {path}: preserve minimum order "
                    + ", ".join(sorted(required))
                    + " шт."
                )
    return [
        r.model_copy(update={"fields": [p for p in r.fields if p not in conflicts]})
        for r in refs
        if any(p not in conflicts for p in r.fields)
    ], list(conflicts.values())
