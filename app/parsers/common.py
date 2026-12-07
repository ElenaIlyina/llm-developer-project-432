import re

from app.parsers.normalizer import normalize_text
from app.parsers.types import Block

SKU_PATTERN = re.compile(r"\b[A-ZА-ЯЁ][A-ZА-ЯЁ0-9]{1,11}[-–][A-ZА-ЯЁ0-9]+(?:-[A-ZА-ЯЁ0-9]+)*\b")


def metadata_from_text(text: str) -> tuple[str | None, str | None]:
    sku = SKU_PATTERN.search(text)
    brand = re.search(r"(?:Бренд|Brand)\s*[:\n]\s*([^\n;]+)", text, flags=re.IGNORECASE)
    if brand is None:
        brand = re.search(r"(?:Модель|Model)\s*[:\n]\s*([^\W\d_][\w-]*)", text, flags=re.IGNORECASE)
    return (
        sku.group().replace("–", "-") if sku else None,
        brand.group(1).strip() if brand else None,
    )


def table_row(
    headers: list[str], values: list[str], *, page: int, section: str, page_kind: str, row: int
) -> Block:
    pairs = [(key, normalize_text(value).replace("\n", " ")) for key, value in zip(headers, values)]
    sku = next(
        (value for key, value in pairs if key.casefold() in {"артикул", "sku"} and value), None
    )
    brand = next(
        (value for key, value in pairs if key.casefold() in {"бренд", "brand"} and value), None
    )
    if brand is None:
        model = next(
            (value for key, value in pairs if key.casefold() in {"модель", "model"} and value), ""
        )
        match = re.match(r"([^\W\d_][\w-]*)\s+\d", model)
        brand = match.group(1) if match else None
    body = "; ".join(
        f"{key} {value}"
        for key, value in pairs
        if value and not (sku and key.casefold() in {"артикул", "sku"})
    )
    if sku:
        body = f"{sku}: {body}"
    return Block(
        text=body,
        page=page,
        section=section,
        kind="table_row",
        page_kind=page_kind,
        sku=sku,
        brand=brand,
        headers=tuple(headers),
        metadata={"row": row},
        rows=(tuple(headers), tuple(values)),
    )
