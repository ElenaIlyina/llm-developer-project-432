import pytest

from app.rag.context import build_context, claim_fields, validate_references
from app.schemas import CardDraft, SourceRef


def hit(chunk_id="c1", text="Мощность 800 Вт", document_id="doc"):
    return {
        "chunk_id": chunk_id,
        "document_id": document_id,
        "text": text,
        "page": 1,
        "section": "Характеристики",
    }


def draft():
    return CardDraft(
        title="Блендер",
        description="800 Вт",
        characteristics={"Мощность": "800 Вт"},
        confidence=0.9,
    )


def reference(chunk_id="c1", **changes):
    return SourceRef(
        chunk_id=chunk_id, fields=sorted(claim_fields(draft())), quote="800 Вт", **changes
    )


def test_context_deduplicates_other_documents_and_counts_exact_rendered_size():
    context = build_context(
        [
            hit(),
            hit("duplicate", " Мощность  800 Вт ", "another"),
            hit("c2", "Гарантия 12 месяцев"),
        ],
        1000,
    )
    assert [source["chunk_id"] for source in context["sources"]] == ["c1", "c2"]
    assert context["duplicates_removed"] == 1
    assert context["char_count"] == len(context["text"]) <= 1000
    assert '"chunk_id":"c1"' in context["text"]


def test_oversized_source_is_not_sliced_and_small_sources_can_still_fit():
    context = build_context([hit("huge", "word " * 2000), hit()], 300)
    assert [source["chunk_id"] for source in context["sources"]] == ["c1"]
    assert context["skipped_for_budget"] == 1
    assert context["sources"][0]["text"] == hit()["text"]


def test_nonexistent_and_existing_but_unseen_links_are_both_rejected():
    context = build_context([hit()], 1000)
    existing = {"c1": {"id": "c1", **hit()}, "outside": {"id": "outside", **hit("outside")}}
    errors = validate_references([reference("fake")], draft(), context, existing)
    assert any("Unknown chunk_id" in error for error in errors)
    errors = validate_references([reference("outside")], draft(), context, existing)
    assert any("not in supplied context" in error for error in errors)
    assert not any("Unknown chunk_id" in error for error in errors)


def test_real_visible_source_with_claim_coverage_is_valid():
    context = build_context([hit()], 1000)
    assert validate_references([reference()], draft(), context, {"c1": hit()}) == []


@pytest.mark.parametrize("change", [{"page": 2}, {"document_id": "other"}, {"section": "wrong"}])
def test_metadata_cannot_be_fabricated(change):
    context = build_context([hit()], 1000)
    assert validate_references([reference(**change)], draft(), context, {"c1": hit()})


def test_unsupported_claim_paths_quotes_and_stale_text_are_errors():
    context = build_context([hit()], 1000)
    ref = SourceRef(chunk_id="c1", fields=["/title"], quote="1000 Вт")
    errors = validate_references([ref], draft(), context, {"c1": hit()})
    assert any("Quote not present" in error for error in errors)
    assert any("/description" in error for error in errors)
    assert validate_references([reference()], draft(), context, {"c1": hit(text="Changed")})


def test_membership_is_checked_against_actually_rendered_context_not_just_manifest():
    context = build_context([hit()], 1000)
    context["sources"].append(hit("injected"))
    errors = validate_references(
        [reference("injected")], draft(), context, {"injected": hit("injected")}
    )
    assert any("snapshot" in error for error in errors)
