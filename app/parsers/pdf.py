from pathlib import Path

from pypdf import PdfReader
from pypdf.errors import PyPdfError

from app.parsers.common import metadata_from_text
from app.parsers.types import Block, DocumentParseError


def parse(path: Path) -> list[Block]:
    try:
        reader = PdfReader(path)
        if reader.is_encrypted:
            raise DocumentParseError("Encrypted PDF is not supported")
        blocks = []
        for number, page in enumerate(reader.pages, 1):
            text = page.extract_text() or ""
            sku, brand = metadata_from_text(text)
            blocks.append(
                Block(
                    text=text,
                    page=number,
                    section=f"Страница {number}",
                    sku=sku,
                    brand=brand,
                    metadata={"format": "pdf"},
                )
            )
        if not any(block.text.strip() for block in blocks):
            raise DocumentParseError("PDF has no text layer (scanned document); OCR is not enabled")
        return blocks
    except DocumentParseError:
        raise
    except (PyPdfError, ValueError, TypeError, KeyError) as exc:
        raise DocumentParseError(f"Cannot parse PDF: {type(exc).__name__}") from exc
