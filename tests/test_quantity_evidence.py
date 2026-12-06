import pytest

from app.schemas.cards import CardDraft, SourceRef
from app.services.quantity_evidence import check_quantities


def check(claim, evidence, key="Мощность", **metadata):
    draft = CardDraft(title="Модель BLD-800", description="Описание", characteristics={key: claim})
    context = {"sources": [{"chunk_id": "c1", "text": evidence, **metadata}]}
    path = "/characteristics/" + key.replace("~", "~0").replace("/", "~1")
    ref = SourceRef(chunk_id="c1", fields=[path])
    return check_quantities(draft, context, [ref])


@pytest.mark.parametrize(
    "value,source,key",
    [
        ("0,8 кВт", "Мощность 800 Вт.", "Мощность"),
        ("800 Вт", "Мощность 0.8 кВт.", "Мощность"),
        ("1500 мл", "Объём 1,5 л.", "Объём"),
        ("1.2 кг", "Вес 1,20 кг.", "Вес"),
        ("1.2 кг", "Вес 1200 г.", "Вес"),
        ("1200 г", "Вес 1.2 кг.", "Вес"),
        ("1.2 кг", "Масса, г 1 200", "Вес"),
        ("1200", "Вес 1.2 кг.", "Вес, г"),
        ("220 В, 50 Гц", "Питание 220 В, 50 Гц.", "Питание"),
        ("800", "Мощность, Вт 800", "Мощность, Вт"),
        ("2190 ₽", "Цена, шт. от 100 2 190 ₽", "Цена, шт. от 100"),
    ],
)
def test_equivalent_units_and_header_values(value, source, key):
    refs, errors = check(value, source, key)
    assert not errors and refs


@pytest.mark.parametrize(
    "value,source,key",
    [
        ("1800 Вт", "Мощность 800 Вт.", "Мощность"),
        ("1500 л", "Объём 1500 мл.", "Объём"),
        ("2 кг", "Вес 1.2 кг.", "Вес"),
        ("110 В, 50 Гц", "Питание 220 В, 50 Гц.", "Питание"),
        ("800 Вт", "Технических характеристик нет.", "Мощность"),
        ("2190 ₽", "Цена от 100 шт.: 2190 ₽.", "Цена"),
        ("2190 ₽", "Цены нет.", "Цена"),
        ("2190 ₽ от 10 шт.", "Цена от 100 шт.: 2190 ₽.", "Цена"),
    ],
)
def test_conflicts_and_missing_price_conditions_remove_approval(value, source, key):
    refs, errors = check(value, source, key)
    assert errors and not refs


def test_other_sku_cannot_confirm_same_number():
    assert check("800 Вт", "Мощность 800 Вт.", sku="BLD-500")[1]


def test_uncited_source_cannot_rescue_wrong_value():
    draft = CardDraft(title="BLD-800", description="Мощность 1800 Вт.")
    context = {
        "sources": [{"chunk_id": "c1", "text": "800 Вт"}, {"chunk_id": "other", "text": "1800 Вт"}]
    }
    ref = SourceRef(chunk_id="c1", fields=["/description"])
    assert check_quantities(draft, context, [ref])[1]


def test_year_after_weight_is_not_a_second_mass_value():
    refs, errors = check("2.02 кг", "Вес 1.2 кг, дата выпуска 2020 г.", "Вес")
    assert errors and not refs


@pytest.mark.parametrize("condition,valid", [("от 1000 шт.", True), ("от 1 шт.", False)])
def test_thousands_separator_in_minimum_order_does_not_lose_digits(condition, valid):
    refs, errors = check("2190 ₽ " + condition, "Цена, шт. от 1 000 2190 ₽", "Цена")
    assert bool(errors) != valid
    assert bool(refs) == valid
