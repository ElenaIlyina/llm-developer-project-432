from pathlib import Path
from zipfile import BadZipFile

from docx import Document
from docx.opc.exceptions import PackageNotFoundError
from docx.oxml.ns import qn
from docx.table import Table
from docx.text.paragraph import Paragraph
from lxml.etree import XMLSyntaxError

from app.parsers.common import metadata_from_text, table_row
from app.parsers.normalizer import normalize_text
from app.parsers.types import Block, DocumentParseError


def _paragraph_parts(paragraph: Paragraph) -> list[str]:
    parts = [""]
    for element in paragraph._p.iter():
        if element.tag == qn("w:t"):
            parts[-1] += element.text or ""
        elif element.tag == qn("w:tab"):
            parts[-1] += "\t"
        elif element.tag == qn("w:br"):
            if element.get(qn("w:type")) == "page":
                parts.append("")
            else:
                parts[-1] += "\n"
    return parts


def parse(path: Path) -> list[Block]:
    try:
        document = Document(str(path) if isinstance(path, Path) else path)
        blocks, page, section = [], 1, "Основной текст"
        for item in document.iter_inner_content():
            if isinstance(item, Paragraph):
                if item.paragraph_format.page_break_before:
                    page += 1
                style = (item.style.name if item.style else "").casefold()
                if style.startswith(("heading", "заголовок")) and item.text.strip():
                    section = normalize_text(item.text)
                parts = _paragraph_parts(item)
                for index, text in enumerate(parts):
                    if index:
                        page += 1
                    if text.strip():
                        sku, brand = metadata_from_text(text)
                        blocks.append(
                            Block(
                                text,
                                page,
                                section,
                                page_kind="logical",
                                sku=sku,
                                brand=brand,
                                metadata={"format": "docx"},
                            )
                        )
                if item._p.find("./" + qn("w:pPr") + "/" + qn("w:sectPr")) is not None:
                    section_type = item._p.find(
                        "./" + qn("w:pPr") + "/" + qn("w:sectPr") + "/" + qn("w:type")
                    )
                    if section_type is None or section_type.get(qn("w:val")) != "continuous":
                        page += 1
            elif isinstance(item, Table):
                rows = [[normalize_text(cell.text) for cell in row.cells] for row in item.rows]
                if not rows:
                    continue
                headers = rows[0]
                if not all(headers):
                    raise DocumentParseError("DOCX table has missing column headers")
                for number, values in enumerate(rows[1:], 2):
                    if any(values):
                        blocks.append(
                            table_row(
                                headers,
                                values,
                                page=page,
                                section=section,
                                page_kind="logical",
                                row=number,
                            )
                        )
        if not blocks:
            raise DocumentParseError("DOCX contains no readable text")
        return blocks
    except DocumentParseError:
        raise
    except (PackageNotFoundError, BadZipFile, XMLSyntaxError, KeyError, ValueError) as exc:
        raise DocumentParseError(f"Cannot parse DOCX: {type(exc).__name__}") from exc



def parse_docx(data: bytes) -> list[Block]:
    """Read DOCX bytes and expose adjacent table rows as complete tables."""
    from io import BytesIO
    from itertools import groupby

    blocks = parse(BytesIO(data))
    result = []
    for _, group in groupby(blocks, key=lambda b: (b.kind, b.page, b.section, b.headers)):
        group = list(group)
        first = group[0]
        if first.kind == "table_row":
            from dataclasses import replace

            result.append(replace(first, kind="table", text="\n".join(b.text for b in group),
                                  rows=(first.headers, *(b.rows[-1] for b in group))))
        else:
            result.extend(group)
    return result
