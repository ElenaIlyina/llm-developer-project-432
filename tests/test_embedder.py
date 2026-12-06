from concurrent.futures import ThreadPoolExecutor

import pytest

from app.rag import embedder


@pytest.fixture
def fake_model(monkeypatch):
    calls, loads = [], []
    monkeypatch.setattr(embedder.settings, "embedding_dim", 768)
    monkeypatch.setattr(
        embedder.settings, "embedding_query_prefix", "task: search result | query: "
    )
    monkeypatch.setattr(embedder.settings, "embedding_document_prefix", "title: none | text: ")

    class Model:
        def get_embedding_dimension(self):
            return 768

        def encode(self, texts, **kwargs):
            calls.append((texts, kwargs))
            return [[2.0] + [0.0] * 767 for _ in texts]

    def load():
        loads.append(1)
        return Model()

    monkeypatch.setattr(embedder, "_model", None)
    monkeypatch.setattr(embedder, "_model_config", None)
    monkeypatch.setattr(embedder, "_create_model", load)
    return calls, loads


def test_query_and_document_prefixes_batching_and_normalization(fake_model):
    calls, loads = fake_model
    assert embedder.embed_documents([]) == []
    assert not loads
    vectors = embedder.embed_documents(["Блендер", "Чайник"])
    query = embedder.embed_query("мотор")
    assert calls[0][0] == ["title: none | text: Блендер", "title: none | text: Чайник"]
    assert calls[1][0] == ["task: search result | query: мотор"]
    assert calls[0][1]["prompt"] == ""
    assert calls[0][1]["batch_size"] == embedder.settings.embedding_batch_size
    assert vectors[0] == query == [1.0] + [0.0] * 767
    assert len(loads) == 1


def test_concurrent_queries_load_model_once(fake_model):
    _, loads = fake_model
    with ThreadPoolExecutor(max_workers=4) as pool:
        assert len(list(pool.map(embedder.embed_query, ["a", "b", "c", "d"]))) == 4
    assert len(loads) == 1


@pytest.mark.parametrize("values", [[0.0] * 768, [float("nan")] * 768, [1.0, 0.0]])
def test_invalid_vectors_are_rejected(values):
    with pytest.raises(ValueError):
        embedder.validate_vector(values)


def test_changed_prefix_changes_embedding_contract(monkeypatch):
    before = embedder.embedding_key()
    monkeypatch.setattr(embedder.settings, "embedding_query_prefix", "different: ")
    assert embedder.embedding_key() != before
