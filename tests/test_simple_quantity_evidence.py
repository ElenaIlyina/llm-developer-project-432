import pytest

from app.services.simple_quantity_evidence import quantity_quote


def verify(claim, source, field="/description"):
    return quantity_quote({"field": field, "text": claim, "field_text": claim}, {"text": source})


@pytest.mark.parametrize(
    "claim,source",
    [
        ("Объём 1500 мл", "Модель М. Объём 1,5 л."),
        ("Мощность 0,8 кВт", "Мощность, Вт 800"),
        ("Вес 1,2 кг", "Вес 1200 г."),
        ("Питание 220 В, 50 Гц", "Питание\n220 В, 50 Гц"),
        ("Цена 2190 ₽ при заказе от 100 шт.", "Цена, шт. от 100 2 190 ₽"),
        ("Объём мерного стакана 1,5 л", "Объём мерного стакана\n1500 мл"),
        ("Температура 80 °C", "Температура\n80 °C"),
    ],
)
def test_same_label_value_units_conditions_have_real_witness(claim, source):
    quote = verify(claim, source)
    assert quote and quote in source


@pytest.mark.parametrize(
    "claim,source",
    [
        ("Объём 1,5 л", "Объём мерного стакана 1,5 л"),
        ("Вес нетто 1,2 кг", "Вес брутто 1,2 кг"),
        ("Мощность 800 Вт", "Мощность 800 Вт; Мощность 1200 Вт"),
        ("Мощность 800 Вт / 2", "Мощность 800 Вт"),
        ("Мощность 1800 Вт", "Мощность 800 Вт"),
        ("Цена 2190 ₽", "Цена 2190 ₽ от 100 шт."),
        ("Мощность 800 Вт и большой ресурс", "Мощность 800 Вт"),
        ("Цена 2190 ₽ со скидкой", "Цена 2190 ₽"),
    ],
)
def test_other_component_qualifier_missing_condition_and_extra_assertion_need_review(claim, source):
    assert verify(claim, source) is None


def test_header_unit_and_vertical_source_preserve_quantity():
    assert verify("Мощность, Вт: 800", "Мощность\n800 Вт", "/characteristics/Мощность, Вт")
