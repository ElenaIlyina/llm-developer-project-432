"""Reject explicit RUB amount conflicts without inferring or rewriting prices."""

import re
from decimal import Decimal

from app.parsers.numbers import numeric_tokens
from app.rag.context import claim_values
from app.services.critic_review import normalized

NUMBER = r"-?(?:\d{1,3}(?: \d{3})+|\d+)(?:[.,]\d{1,2})?"
RUBLE = r"(?:₽|руб(?:лей|ля|ль)?\.?|rub)"


def ruble_amounts(text):
    return {Decimal(item["value"]) for item in numeric_tokens(text) if item["unit"] == "RUB"}


def check_prices(draft, context, refs):
    """Check only recognizable RUB prices against the model's chosen sources."""
    visible = {source["chunk_id"]: source for source in context["sources"]}
    conflicts = {}
    for path, value in claim_values(draft).items():
        label = path.split("/", 2)[2] if path.startswith("/characteristics/") else ""
        label = label.replace("~1", "/").replace("~0", "~")
        price_label = bool(re.search(r"\b(?:цена|стоимость)\b", normalized(label)))
        if re.search(r"\d\s*[-–—]\s*\d", value):
            continue
        amounts = ruble_amounts(value)
        if not amounts and price_label and re.search(RUBLE, normalized(label)):
            plain = normalized(value)
            if re.fullmatch(NUMBER, plain):
                amounts = {Decimal(plain.replace(" ", "").replace(",", "."))}
        if len(amounts) != 1:
            continue  # Ranges, other currencies and conversions require semantic review.
        cited = [visible[ref.chunk_id] for ref in refs
                 if path in ref.fields and ref.chunk_id in visible]
        available = set().union(*(ruble_amounts(source["text"]) for source in cited))
        if available and not amounts <= available:
            conflicts[path] = (
                "Numeric price check: " + path + ": amount "
                + str(next(iter(amounts))) + " RUB differs from cited amounts "
                + ", ".join(str(amount) for amount in sorted(available)) + " RUB"
            )
    verified = []
    for ref in refs:
        fields = [path for path in ref.fields if path not in conflicts]
        if fields:
            verified.append(ref.model_copy(update={"fields": fields}))
    return verified, list(conflicts.values())
