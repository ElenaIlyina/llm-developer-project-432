"""Prove simple labelled measurements; leave prose, qualifiers and ambiguity to review."""

import re

from app.parsers.common import SKU_PATTERN
from app.parsers.numbers import NUMBER, UNIT
from app.services.identity_evidence import KINDS, LABEL, RESERVED, normalized
from app.services.quantity_evidence import PRICE_ORDER, minimum_orders, quantities

DIMENSIONS = {
    "мощность": {"power"},
    "объем": {"volume"},
    "вес": {"mass"},
    "питание": {"voltage", "frequency"},
    "напряжение": {"voltage"},
    "частота": {"frequency"},
    "температура": {"temperature"},
    "цена": {"price"},
}
GRAM = r"(?:грамм(?:а|ов)?|g|г)(?!\w)"
MEASURE = re.compile(r"(?<!\w)" + NUMBER + r"\s*(?:" + UNIT + "|" + GRAM + r")(?!\w)", re.I)
HEADER = re.compile(r",\s*(?:" + UNIT + "|" + GRAM + r")\.?\s*[:=]?\s*$", re.I)


def parse_measurement(text):
    text = re.sub(r":\s*(?=[+−-]?\d)", " ", text)
    values = quantities(text)
    if not values:
        return None
    orders = minimum_orders(text)
    clean = PRICE_ORDER.sub(" ", text)
    number = re.search(NUMBER, clean)
    if number is None:
        return None
    prefix, tail = clean[: number.start()], clean[number.start() :]
    header = HEADER.search(prefix)
    if header:
        prefix = prefix[: header.start()]
        tail = re.sub(NUMBER, " ", tail, count=1)
    property_name = normalized(prefix).replace("ё", "е").strip(" ,:—–-")
    property_name = re.sub(r"^масса\b", "вес", property_name)
    if not re.fullmatch(r"[а-яa-z -]+", property_name):
        return None
    root = property_name.split(" ", 1)[0]
    if root not in DIMENSIONS or not {dimension for dimension, value in values} <= DIMENSIONS[root]:
        return None
    tail = MEASURE.sub(" ", tail)
    if root == "цена" and orders:
        tail = re.sub(r"\bпри\s+заказе\b", " ", tail, flags=re.I)
    tail = re.sub(r"\bи\b", " ", tail, flags=re.I)
    if not re.fullmatch(r"[\s,.:;()\[\]—–+-]*", tail):
        return None
    return property_name, frozenset(values), frozenset(orders)


def quantity_quote(atom, source):
    text = source["text"]
    if len(set(SKU_PATTERN.findall(text))) > 1:
        return None
    # Identically labelled identities must not refer to different products.
    identities = {}
    for match in LABEL.finditer(text):
        value = normalized(match[2])
        if value in RESERVED:
            return None
        if value:
            identities.setdefault(KINDS[match[1].casefold()], set()).add(value)
    if any(len(values) > 1 for values in identities.values()):
        return None
    claim = atom["field_text"] if atom["field"].startswith("/characteristics/") else atom["text"]
    wanted = parse_measurement(claim)
    if wanted is None:
        return None
    # Preserve the original offsets, including vertical PDF label/value pairs.
    spans = []
    start = 0
    for match in re.finditer(r"[;\n]|\.(?=\s|$)", text):
        if text[start : match.start()].strip():
            spans.append((start, match.start()))
        start = match.end()
    if text[start:].strip():
        spans.append((start, len(text)))
    candidates = list(spans) + [(a[0], b[1]) for a, b in zip(spans, spans[1:])]
    parsed = []
    for start, end in candidates:
        quote = text[start:end].strip()
        if len(quote) <= 600:
            value = parse_measurement(quote)
            if value:
                parsed.append((value, quote))
    relevant = [item for item in parsed if item[0][0] == wanted[0] and item[0][2] == wanted[2]]
    if len({item[0][1] for item in relevant}) != 1:
        return None
    return next((quote for value, quote in relevant if value == wanted), None)
