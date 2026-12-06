from pathlib import Path

import pytest
from docx import Document
from openpyxl import Workbook

from app.parsers import docx, pdf, xlsx
from app.parsers.normalizer import normalize_blocks
from app.parsers.types import DocumentParseError

DATA = Path(__file__).resolve().parents[1] / "data"


@pytest.mark.parametrize(
    "name,expected",
    [
        ("blender_passport.pdf", "800 Вт"),
        ("kettle_manual.pdf", "2200 Вт"),
    ],
)
def test_supplied_pdf_text_and_page_provenance(name, expected):
    blocks = normalize_blocks(pdf.parse(DATA / name))
    assert expected in "\n".join(block.text for block in blocks)
    assert all(block.page > 0 and block.section for block in blocks)
    assert all(block.page_kind == "physical" for block in blocks)
    if name == "blender_passport.pdf":
        assert {block.page for block in blocks} == {1, 2}
        assert not any("supplies@" in block.text for block in blocks)
        assert "24 месяца" in " ".join(block.text for block in blocks)


def test_scanned_pdf_has_explicit_refusal_reason():
    with pytest.raises(DocumentParseError, match="no text layer.*OCR"):
        pdf.parse(DATA / "boiler_scan.pdf")


def test_supplied_docx_preserves_sections_and_table_values():
    blocks = docx.parse(DATA / "blender_kp.docx")
    rows = [block for block in blocks if block.kind == "table_row"]
    assert {block.sku for block in rows} == {"BLD-500", "BLD-800", "BLD-1200"}
    row = next(block for block in rows if block.sku == "BLD-800")
    assert row.section == "Прайс-лист (опт)"
    assert "Мощность 800 Вт" in row.text
    assert "Цена, шт. от 100 2 190 ₽" in row.text
    assert row.brand == "МиксерПро"
    assert all(block.page == 1 and block.page_kind == "logical" for block in blocks)
    assert any(block.section == "Ваш менеджер" for block in blocks)


def test_supplied_xlsx_uses_first_row_as_headers_and_preserves_products():
    blocks = xlsx.parse(DATA / "kettle_spec.xlsx")
    assert len(blocks) == 3
    row = next(block for block in blocks if block.sku == "KTL-1700")
    assert row.text.startswith("KTL-1700:")
    assert "Мощность, Вт 2200" in row.text
    assert "Объём, л 1,7" in row.text
    assert row.brand == "КеттлПро"
    assert row.page_kind == "sheet" and row.page == 1
    assert row.section == "Спецификация"
    assert row.metadata["row"] == 2


def test_docx_page_breaks_and_headings_are_not_inferred_from_file_name(tmp_path):
    path = tmp_path / "other.docx"
    document = Document()
    document.add_heading("Каталог насосов", 1)
    document.add_paragraph("Параметры насоса")
    document.add_page_break()
    document.add_heading("Гарантия", 2)
    document.add_paragraph("36 месяцев")
    document.save(path)
    blocks = docx.parse(path)
    warranty = next(block for block in blocks if "36 месяцев" in block.text)
    assert (warranty.page, warranty.section) == (2, "Гарантия")


def test_other_xlsx_sheets_and_unlabelled_data(tmp_path):
    path = tmp_path / "other.xlsx"
    book = Workbook()
    sheet = book.active
    sheet.title = "Насосы"
    sheet.append(["Артикул", "Бренд", "Напор, м"])
    sheet.append(["PMP-100", "Вода", 42])
    second = book.create_sheet("Клапаны")
    second.append(["SKU", "Размер"])
    second.append(["VAL-20", "20 мм"])
    book.save(path)
    blocks = xlsx.parse(path)
    assert blocks[0].text == "PMP-100: Бренд Вода; Напор, м 42"
    assert (blocks[1].page, blocks[1].section) == (2, "Клапаны")
    sheet["C1"] = None
    book.save(path)
    with pytest.raises(DocumentParseError, match="without column headers"):
        xlsx.parse(path)
