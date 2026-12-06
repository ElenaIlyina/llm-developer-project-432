import pytest
from pydantic import ValidationError

from app.schemas.cards import CardDraft, SEOBlock, SourceRef


def card(**changes):
    return CardDraft(title="Блендер", description="Мощность 800 Вт.", **changes)


def test_empty_characteristics_become_missing_and_fields_are_normalized():
    result = card(characteristics={" Мощность ": " 800 Вт ", "Цвет": " ", "Гарантия": None})
    assert result.characteristics == {"Мощность": "800 Вт"}
    assert result.missing_fields == ["Цвет", "Гарантия"]


def test_present_and_missing_are_mutually_exclusive_case_insensitively():
    with pytest.raises(ValidationError, match="both a characteristic and missing"):
        card(characteristics={" Цвет ": "Красный"}, missing_fields=["цвет"])


@pytest.mark.parametrize("confidence", [-0.01, 1.01, float("nan"), float("inf")])
def test_confidence_must_be_finite_and_in_range(confidence):
    with pytest.raises(ValidationError):
        card(confidence=confidence)


@pytest.mark.parametrize("title", ["", " ", "А" * 61])
def test_title_constraints(title):
    with pytest.raises(ValidationError):
        CardDraft(title=title, description="Description")


def test_nested_seo_and_source_constraints():
    with pytest.raises(ValidationError):
        SEOBlock(description="x" * 161)
    with pytest.raises(ValidationError):
        SourceRef(chunk_id=" ")
    with pytest.raises(ValidationError):
        SourceRef(chunk_id="chunk-1", page=0)
    result = card(
        seo={"title": "Блендер", "keywords": ["800 Вт"]},
        sources=[{"chunk_id": "chunk-1", "page": 1}],
    )
    assert result.sources[0].page == 1
    assert result.seo.keywords == ["800 Вт"]


def test_legacy_card_has_safe_defaults_for_new_fields():
    result = card()
    assert result.confidence == 0.0
    assert result.sources == []
    assert result.seo == SEOBlock()
