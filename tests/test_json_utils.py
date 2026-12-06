import pytest

from app.services.json_utils import EmptyModelResponse, JSONResponseError, parse_json_object


@pytest.mark.parametrize(
    "text",
    [
        '{"title":"Блендер"}',
        '```json\n{"title":"Блендер"}\n```',
        'Вот карточка:\n{"title":"Блендер"}\nПроверьте её перед публикацией.',
    ],
)
def test_supported_json_wrappers(text):
    assert parse_json_object(text) == {"title": "Блендер"}


@pytest.mark.parametrize(
    "text",
    [
        "мусор",
        '{"title":',
        '{"broken": {"nested":"valid"},}',
        '[{"title":"not an object"}]',
        '{"a":1} {"b":2}',
        '{"confidence":NaN}',
        '{"title":"one","title":"two"}',
    ],
)
def test_garbage_malformed_and_ambiguous_responses_are_errors(text):
    with pytest.raises(JSONResponseError):
        parse_json_object(text)


@pytest.mark.parametrize("text", ["", "  \n  "])
def test_empty_response_is_explicit_error(text):
    with pytest.raises(EmptyModelResponse, match="empty response"):
        parse_json_object(text)


def test_braces_inside_strings_are_not_confused_with_response_boundaries():
    assert parse_json_object('Ответ: {"text":"Use {x} and [y]"} Конец.') == {
        "text": "Use {x} and [y]"
    }
