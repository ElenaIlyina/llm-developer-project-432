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


PdfNoTextLayer = DocumentParseError


def parse_pdf(data: bytes) -> list[Block]:
    """Read PDF bytes, retaining physical pages and geometric table rows."""
    from io import BytesIO

    import pdfplumber

    blocks = parse(BytesIO(data))
    with pdfplumber.open(BytesIO(data)) as document:
        for page_no, page in enumerate(document.pages, 1):
            for rows in page.extract_tables():
                clean = tuple(tuple(cell or "" for cell in row) for row in rows)
                text = "\n".join(" | ".join(row) for row in clean)
                sku, brand = metadata_from_text(text)
                blocks.append(Block(text, page_no, f"Страница {page_no}", kind="table",
                                    sku=sku, brand=brand, rows=clean,
                                    metadata={"format": "pdf"}))
    return blocks
