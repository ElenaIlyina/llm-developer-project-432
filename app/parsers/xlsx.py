from pathlib import Path
from zipfile import BadZipFile

from openpyxl import load_workbook
from openpyxl.utils.exceptions import InvalidFileException

from app.parsers.common import table_row
from app.parsers.normalizer import normalize_text
from app.parsers.types import Block, DocumentParseError


def parse(path: Path) -> list[Block]:
    try:
        # File-like input also supports content-addressed storage without an .xlsx suffix.
        with path.open("rb") as stream:
            book = load_workbook(stream, read_only=True, data_only=True, keep_links=False)
            try:
                blocks = []
                for page, sheet in enumerate(book.worksheets, 1):
                    rows = sheet.iter_rows(values_only=True)
                    first = next(rows, None)
                    if first is None:
                        continue
                    headers = [
                        normalize_text(str(value)) if value is not None else "" for value in first
                    ]
                    # Empty columns after the last header are allowed only when their data is empty.
                    while headers and not headers[-1]:
                        headers.pop()
                    if not headers or not all(headers):
                        raise DocumentParseError(
                            f"Missing first-row column headers in sheet {sheet.title}"
                        )
                    for number, row in enumerate(rows, 2):
                        if not any(value is not None and str(value).strip() for value in row):
                            continue
                        if any(value is not None for value in row[len(headers) :]):
                            raise DocumentParseError(
                                f"Data without column headers in sheet {sheet.title}"
                            )
                        values = [
                            "" if value is None else str(value) for value in row[: len(headers)]
                        ]
                        values += [""] * (len(headers) - len(values))
                        blocks.append(
                            table_row(
                                headers,
                                values,
                                page=page,
                                section=sheet.title,
                                page_kind="sheet",
                                row=number,
                            )
                        )
                if not blocks:
                    raise DocumentParseError("XLSX contains no data rows")
                return blocks
            finally:
                book.close()
    except DocumentParseError:
        raise
    except (InvalidFileException, BadZipFile, KeyError, ValueError) as exc:
        raise DocumentParseError(f"Cannot parse XLSX: {type(exc).__name__}") from exc
