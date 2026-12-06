from app.parsers.chunker import chunk_blocks
from app.parsers.common import table_row
from app.parsers.normalizer import normalize_blocks, normalize_text
from app.parsers.types import Block


def test_dehyphenation_ligatures_and_whitespace():
    assert normalize_text("мощ-\nность\u00a0 800\tВт\n\n\nﬁlter") == "мощность 800 Вт\n\nfilter"


def test_two_pages_do_not_lose_unique_body_lines():
    blocks = [
        Block("Поставщик — стр. 1\nМощность 800 Вт\nТолько на первой\nКонец 1", 1, "Текст"),
        Block("Поставщик — стр. 2\nГарантия 12 месяцев\nТолько на второй\nКонец 2", 2, "Текст"),
    ]
    result = normalize_blocks(blocks)
    assert len(result) == 2
    assert "Мощность 800 Вт" in result[0].text
    assert "Гарантия 12 месяцев" in result[1].text
    assert all("Поставщик" not in block.text for block in result)


def test_single_page_and_middle_body_repetitions_are_preserved():
    only = Block("Важный заголовок\nТело\nВажный конец", 1, "Секция")
    assert normalize_blocks([only]) == [only]
    blocks = [
        Block(
            f"Верх {page}\nСтрока {page}\nОбщая характеристика\nЕщё {page}\nНиз {page}",
            page,
            "Секция",
        )
        for page in [1, 2]
    ]
    assert all("Общая характеристика" in block.text for block in normalize_blocks(blocks))


def test_fixed_windows_overlap_and_do_not_cross_provenance():
    blocks = [Block("abcdefghijklmnopqrstuvwxyz", 1, "A"), Block("1234567890", 2, "B")]
    chunks = chunk_blocks(blocks, "doc", size=10, overlap=3)
    assert [chunk.text for chunk in chunks[:4]] == [
        "abcdefghij",
        "hijklmnopq",
        "opqrstuvwx",
        "vwxyz",
    ]
    assert chunks[0].text[-3:] == chunks[1].text[:3]
    assert chunks[-1].page == 2 and chunks[-1].section == "B"
    assert len({chunk.id for chunk in chunks}) == len(chunks)
    assert [chunk.id for chunk in chunk_blocks(blocks, "doc", 10, 3)] == [
        chunk.id for chunk in chunks
    ]


def test_table_row_is_indivisible_and_header_is_repeated_in_every_chunk():
    rows = [
        table_row(
            ["Артикул", "Описание"],
            [sku, "Очень длинное описание " * 10],
            page=1,
            section="Каталог",
            page_kind="sheet",
            row=i,
        )
        for i, sku in enumerate(["ABC-100", "ABC-200"], 2)
    ]
    chunks = chunk_blocks(rows, "doc", size=40, overlap=5)
    assert len(chunks) == 2
    for chunk, sku in zip(chunks, ["ABC-100", "ABC-200"]):
        assert chunk.text.startswith("Колонки: Артикул | Описание\n" + sku + ":")
        assert chunk.sku == sku
        assert len(chunk.text) > 40
        assert chunk.metadata["headers"] == ["Артикул", "Описание"]


def test_known_single_document_identity_is_carried_to_other_pages():
    chunks = chunk_blocks(
        [
            Block("Модель насоса", 1, "Описание", sku="PMP-100", brand="Насос"),
            Block("Гарантия 36 месяцев", 2, "Гарантия"),
        ],
        "doc",
    )
    assert chunks[1].sku == "PMP-100" and chunks[1].brand == "Насос"
