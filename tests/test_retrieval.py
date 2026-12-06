from unittest.mock import Mock

import pytest

from app.rag import embedder, retrieval
from app.rag.calibrate import choose_threshold
from app.repositories import chunks


def test_keyword_mode_does_not_load_embedding_model(monkeypatch):
    encode = Mock(side_effect=AssertionError("model must not load"))
    search = Mock(return_value=[{"chunk_id": "hit", "score": 1.0}])
    monkeypatch.setattr(embedder, "embed_query", encode)
    monkeypatch.setattr(chunks, "search_keyword", search)
    assert retrieval.search("KTL-1700", mode="keyword")[0]["chunk_id"] == "hit"
    encode.assert_not_called()


def test_hybrid_uses_calibrated_candidate_cutoff_and_all_filters(monkeypatch):
    search = Mock(return_value=[])
    monkeypatch.setattr(embedder, "embed_query", lambda _: [1.0] + [0.0] * 767)
    monkeypatch.setattr(chunks, "search_hybrid", search)
    filters = {"document_ids": ["doc"], "sku": "KTL-1700", "brand": "КеттлПро", "page": 1}
    retrieval.search("мотор", min_score=0.6, filters=filters)
    assert search.call_args.kwargs["min_similarity"] == retrieval.settings.retrieval_min_similarity
    assert search.call_args.kwargs["min_score"] == 0.6
    assert search.call_args.kwargs["filters"] == filters


def test_unknown_filter_is_not_interpolated_into_sql():
    with pytest.raises(ValueError):
        chunks._filter_sql({"arbitrary_sql": "x"})


def test_empty_queries_and_unknown_modes_fail_before_embedding():
    with pytest.raises(ValueError):
        retrieval.search(" ")
    with pytest.raises(ValueError):
        retrieval.search("test", mode="unknown")


def test_calibration_selects_gap_without_claiming_all_scores_are_relevance():
    result = choose_threshold([(0.8, True), (0.7, True), (0.2, False), (0.1, False)])
    assert 0.2 < result["threshold"] < 0.7
    assert result["precision"] == result["recall"] == 1.0


def test_saved_calibration_uses_current_default_embedding_contract():
    import json
    from pathlib import Path

    from app.core.config import Settings

    report = json.loads(
        (Path(__file__).resolve().parents[1] / "evals/retrieval_calibration.json").read_text()
    )
    # Artifact validation does not instantiate SentenceTransformer.
    from types import SimpleNamespace

    defaults = SimpleNamespace(
        **{name: field.default for name, field in Settings.model_fields.items()}
    )
    assert report["model"] == defaults.embedding_model
    assert report["dimension"] == defaults.embedding_dim
    assert report["query_prefix"] == defaults.embedding_query_prefix
    assert report["query_count"] == 10 and report["chunk_count"] > 0
    pairs = [
        (hit["score"], hit["relevant"]) for query in report["queries"] for hit in query["hits"]
    ]
    chosen = defaults.retrieval_min_similarity
    assert (
        sum(score >= chosen and relevant for score, relevant in pairs)
        == report["selection"]["true_positive"]
    )
    assert (
        sum(score >= chosen and not relevant for score, relevant in pairs)
        == report["selection"]["false_positive"]
    )
