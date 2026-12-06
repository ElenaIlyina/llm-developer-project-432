import pytest

from app.services.identity_evidence import identity_quote


@pytest.mark.parametrize(
    "field,value",
    [
        ("/characteristics/Модель", "1.7"),
        ("/characteristics/Бренд", "КеттлПро"),
        ("/title", "КеттлПро 1.7"),
        ("/description", "Модель 1.7"),
        ("/seo/keywords/0", "КеттлПро"),
    ],
)
def test_labelled_literal_identity_has_real_quote(field, value):
    source = {"text": "Бренд КеттлПро; Модель 1.7."}
    quote = identity_quote({"field": field, "text": value}, source)
    assert quote and quote in source["text"]


@pytest.mark.parametrize(
    "text", ["Чайник КеттлПро 1.7", "Мощный КеттлПро 1.7", "КеттлПро 11.7", "КеттлПро 1.7 из стали"]
)
def test_extra_claims_and_partial_numbers_are_not_proved(text):
    assert (
        identity_quote({"field": "/title", "text": text}, {"text": "Бренд КеттлПро; Модель 1.7."})
        is None
    )


def test_ambiguous_models_cannot_be_combined():
    assert (
        identity_quote(
            {"field": "/title", "text": "КеттлПро 1.7"},
            {"text": "Бренд КеттлПро; Модель 1.7; Модель 1.0"},
        )
        is None
    )


def test_vertical_identity_labels_work_without_claiming_material():
    source = {"text": "Модель\nМиксерПро 800\nАртикул\nBLD-800\nМатериал\nсталь"}
    assert identity_quote({"field": "/title", "text": "МиксерПро 800 BLD-800"}, source)
    assert identity_quote({"field": "/description", "text": "Материал сталь"}, source) is None


def test_empty_vertical_cell_is_not_the_following_field_name():
    assert (
        identity_quote(
            {"field": "/characteristics/Модель", "text": "Артикул"},
            {"text": "Модель\nАртикул\nBLD-800"},
        )
        is None
    )


def test_labelled_identity_stops_before_the_next_property_sentence():
    assert identity_quote(
        {"field": "/title", "text": "МиксерПро 800"},
        {"text": "Модель МиксерПро 800. Мощность 800 Вт."},
    )
    assert (
        identity_quote(
            {"field": "/title", "text": "МиксерПро 800"},
            {"text": "Модель МиксерПро 800. Модель МиксерПро 500."},
        )
        is None
    )


def test_abbreviation_inside_identity_is_not_truncated():
    source = {"text": "Модель Тест им. Петрова."}
    assert identity_quote({"field": "/title", "text": "Тест им. Петрова"}, source)
    assert identity_quote({"field": "/title", "text": "Тест им"}, source) is None


def test_other_named_model_without_sku_cannot_receive_automatic_proof():
    from app.services.identity_evidence import compatible_product

    assert not compatible_product(
        {"title": "Модель А", "model": "А", "sku": None}, {"text": "Модель Б. Мощность 800 Вт."}
    )
    assert compatible_product(
        {"title": "Модель А", "model": "А", "sku": None}, {"text": "Модель А. Мощность 800 Вт."}
    )
