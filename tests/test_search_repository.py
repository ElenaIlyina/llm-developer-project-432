import os
import uuid

import psycopg
import pytest
from psycopg import sql
from psycopg.conninfo import make_conninfo

from app.core import db, migrate
from app.parsers.types import Chunk
from app.rag import embedder, reindex
from app.repositories import chunks, documents


def vector(a, b):
    return [a, b] + [0.0] * 766


@pytest.fixture
def search_data(monkeypatch):
    url = os.getenv("TEST_DATABASE_URL")
    if not url:
        pytest.skip("Set TEST_DATABASE_URL to test pgvector and full-text search")
    schema = "retrieval_" + uuid.uuid4().hex
    with psycopg.connect(url, autocommit=True) as admin:
        admin.execute(sql.SQL("CREATE SCHEMA {}").format(sql.Identifier(schema)))
        scoped = make_conninfo(url, options=f"-csearch_path={schema},public")
        migrate.migrate(scoped)
        monkeypatch.setattr(db.settings, "database_url", scoped)
        db.close_pool()
        db.open_pool()
        try:
            doc = documents.create_document(
                sha256="1" * 64, filename="synthetic.pdf", format="pdf", size_bytes=1
            )
            documents.mark_parsing(doc["id"])
            rows = [
                Chunk("a", doc["id"], 0, "Другой товар", 1, "Описание", "A-001", "Alpha", {}),
                Chunk(
                    "b",
                    doc["id"],
                    1,
                    "Насос насос насос",
                    2,
                    "Характеристики",
                    "PMP-2",
                    "Alpha",
                    {},
                ),
                Chunk("c", doc["id"], 2, "Насос", 1, "Описание", "PMP-3", "Beta", {}),
                Chunk("d", doc["id"], 3, "Насос", 3, "Описание", "PMP-4", "Beta", {}),
            ]
            documents.save_indexed(doc["id"], rows)
            chunks.write_embeddings(
                [{"id": row.id, "text": row.text} for row in rows[:3]],
                [vector(1, 0), vector(0.8, 0.6), vector(0, 1)],
                "fixture",
            )
            yield doc
        finally:
            db.close_pool()
            admin.execute(sql.SQL("DROP SCHEMA {} CASCADE").format(sql.Identifier(schema)))


@pytest.mark.integration
def test_vector_cutoff_and_keyword_exact_sku(search_data):
    result = chunks.search_vector(vector(1, 0), "fixture", min_score=0.9)
    assert [row["chunk_id"] for row in result] == ["a"]
    assert result[0]["score"] == pytest.approx(1.0)
    assert chunks.search_vector(vector(1, 0), "other-model") == []
    result = chunks.search_keyword("PMP-3", min_score=1.0)
    assert [row["chunk_id"] for row in result] == ["c"]


@pytest.mark.integration
def test_hybrid_union_and_rrf_rank_match_formula(search_data):
    result = chunks.search_hybrid("насос", vector(1, 0), "fixture", min_similarity=0.5, rrf_k=60)
    assert [row["chunk_id"] for row in result] == ["b", "a", "c", "d"]
    assert result[0]["score"] == pytest.approx((1 / 62 + 1 / 61) / (2 / 61))
    assert result[1]["score"] == pytest.approx(0.5)
    assert result[2]["score"] == pytest.approx((1 / 62) / (2 / 61))
    assert result[3]["vector_score"] is None  # Lexical-only hit with no embedding is retained.
    filtered = chunks.search_hybrid(
        "насос", vector(1, 0), "fixture", min_similarity=0.5, min_score=0.9
    )
    assert [row["chunk_id"] for row in filtered] == ["b"]


@pytest.mark.integration
def test_filters_apply_to_both_candidate_lists(search_data):
    result = chunks.search_hybrid(
        "насос",
        vector(1, 0),
        "fixture",
        min_similarity=0.5,
        filters={"document_ids": [search_data["id"]], "brand": "alpha", "page": 2},
    )
    assert [row["chunk_id"] for row in result] == ["b"]
    assert (
        chunks.search_hybrid("насос", vector(1, 0), "fixture", filters={"document_ids": []}) == []
    )
    assert chunks.search_keyword("насос", filters={"section": "Unknown"}) == []


@pytest.mark.integration
def test_reindex_replaces_wrong_model_vectors_and_second_run_is_empty(search_data, monkeypatch):
    calls = []

    def encode(texts):
        calls.append(texts)
        return [vector(1, 0) for _ in texts]

    monkeypatch.setattr(embedder, "embed_documents", encode)
    assert reindex.reindex() == 4
    assert len(calls) == 1
    assert reindex.reindex() == 0
    assert len(calls) == 1
    key = embedder.embedding_key()
    assert documents.embedding_summary(search_data["id"], key) == {"total": 4, "embedded": 4}
    assert documents.get_document(search_data["id"])["embedding_status"] == "ready"


@pytest.mark.integration
def test_keyword_branch_recovers_exact_sku_when_fixed_query_vector_misses(search_data):
    semantic = chunks.search_vector(vector(1, 0), "fixture", min_score=0.9, limit=1)
    assert semantic[0]["chunk_id"] == "a"
    hybrid = chunks.search_hybrid("PMP-3", vector(1, 0), "fixture", min_similarity=0.9)
    assert hybrid[0]["chunk_id"] == "c"
    assert hybrid[0]["lexical_score"] == pytest.approx(1.0)
