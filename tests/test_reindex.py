from unittest.mock import Mock

import pytest

from app.rag import embedder, reindex


def test_batches_resume_and_second_run_does_not_encode_anything(monkeypatch):
    remaining = [
        {"id": "a", "document_id": "doc", "text": "first"},
        {"id": "b", "document_id": "doc", "text": "second"},
    ]

    def pending(key, size, document_id, after):
        return list(remaining)

    def write(rows, vectors, key):
        remaining.clear()
        return len(rows)

    encode = Mock(return_value=[[1.0] + [0.0] * 767] * 2)
    state, finalize = Mock(), Mock()
    monkeypatch.setattr(reindex.chunks, "pending_embeddings", pending)
    monkeypatch.setattr(reindex.chunks, "write_embeddings", write)
    monkeypatch.setattr(embedder, "embed_documents", encode)
    monkeypatch.setattr(reindex.documents, "set_embedding_state", state)
    monkeypatch.setattr(
        reindex.documents, "embedding_summary", lambda *a: {"total": 2, "embedded": 2}
    )
    monkeypatch.setattr(reindex.documents, "finalize_embeddings", finalize)
    assert reindex.reindex() == 2
    assert reindex.reindex() == 0
    encode.assert_called_once_with(["first", "second"])
    assert state.call_args.args[1] == "ready"
    assert finalize.call_count == 2


def test_embedding_error_is_recorded_without_losing_parsed_chunks(monkeypatch):
    state = Mock()
    monkeypatch.setattr(
        reindex.chunks,
        "pending_embeddings",
        lambda *a: [{"id": "a", "document_id": "doc", "text": "text"}],
    )
    monkeypatch.setattr(
        embedder, "embed_documents", Mock(side_effect=RuntimeError("model unavailable"))
    )
    monkeypatch.setattr(reindex.documents, "set_embedding_state", state)
    monkeypatch.setattr(reindex.documents, "finalize_embeddings", Mock())
    with pytest.raises(RuntimeError):
        reindex.reindex()
    assert state.call_args.args[1] == "failed"
