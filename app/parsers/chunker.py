import hashlib
from itertools import groupby

from app.parsers.common import metadata_from_text
from app.parsers.types import Block, Chunk


def chunk_blocks(
    blocks: list[Block], document_id: str, size: int = 800, overlap: int = 120
) -> list[Chunk]:
    if not 0 <= overlap < size:
        raise ValueError("Chunk overlap must be nonnegative and less than size")
    result = []
    skus = {block.sku for block in blocks if block.sku}
    brands = {block.brand for block in blocks if block.brand}
    document_sku = next(iter(skus)) if len(skus) == 1 else None
    document_brand = next(iter(brands)) if len(brands) == 1 else None

    def add(text: str, block: Block, metadata: dict):
        ordinal = len(result)
        identity = f"{document_id}:{ordinal}:{text}:{block.page}:{block.section}"
        chunk_id = hashlib.sha256(identity.encode()).hexdigest()[:32]
        sku, brand = metadata_from_text(text)
        result.append(
            Chunk(
                chunk_id,
                document_id,
                ordinal,
                text,
                block.page,
                block.section,
                block.sku or sku or document_sku,
                block.brand or brand or document_brand,
                {**block.metadata, "kind": block.kind, "page_kind": block.page_kind, **metadata},
            )
        )

    # Never merge different provenance or product identities into a text chunk.
    def key(block):
        return (block.page, block.section, block.kind, block.page_kind, block.sku, block.brand)

    for _, grouped in groupby(blocks, key=key):
        group = list(grouped)
        if group[0].kind == "table":
            for block in group:
                add(block.text, block, {"rows": [list(row) for row in block.rows]})
            continue
        if group[0].kind == "table_row":
            for block in group:
                header = "Колонки: " + " | ".join(block.headers)
                # One complete row per chunk: size is a soft limit for indivisible rows.
                add(header + "\n" + block.text, block, {"headers": list(block.headers)})
            continue
        text = "\n\n".join(block.text for block in group)
        start = 0
        while start < len(text):
            end = min(start + size, len(text))
            piece = text[start:end]
            if piece.strip():
                add(piece, group[0], {"char_start": start, "char_end": end})
            if end == len(text):
                break
            start = end - overlap
    return result
