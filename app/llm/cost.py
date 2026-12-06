"""Calculate API token costs using configured per-million prices."""

from decimal import Decimal

from app.core.config import settings


def cost_for(model: str, input_tokens: int, output_tokens: int) -> Decimal | None:
    prices = settings.llm_prices_per_million.get(model)
    if prices is None:
        return None
    input_price, output_price = prices
    return (input_price * input_tokens + output_price * output_tokens) / Decimal(1_000_000)
