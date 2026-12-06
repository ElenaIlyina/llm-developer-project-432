"""Lazy CPU model, explicit model-card prefixes, normalized batch embeddings."""

import hashlib
import json
import math
import threading

from app.core.config import settings

_lock = threading.RLock()
_model = None
_model_config = None


def embedding_key() -> str:
    contract = {
        "model": settings.embedding_model,
        "revision": settings.embedding_revision,
        "dimension": settings.embedding_dim,
        "query_prefix": settings.embedding_query_prefix,
        "document_prefix": settings.embedding_document_prefix,
    }
    return hashlib.sha256(json.dumps(contract, sort_keys=True).encode()).hexdigest()


def _create_model():
    # Unit tests and keyword-only search never import torch or load model weights.
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(
        settings.embedding_model_path or settings.embedding_model,
        device="cpu",
        revision=settings.embedding_revision if not settings.embedding_model_path else None,
        local_files_only=settings.embedding_local_files_only,
        trust_remote_code=False,
        model_kwargs={"dtype": "float32"},
    )


def _get_model():
    global _model, _model_config
    config = (embedding_key(), settings.embedding_model_path, settings.embedding_local_files_only)
    with _lock:
        if _model is None or _model_config != config:
            candidate = _create_model()
            dimension = getattr(candidate, "get_embedding_dimension", None)
            if dimension is None:  # Compatibility with earlier supported 5.x releases.
                dimension = candidate.get_sentence_embedding_dimension
            actual = dimension()
            if actual < settings.embedding_dim:
                raise ValueError(
                    f"Model dimension {actual} is below configured {settings.embedding_dim}"
                )
            _model, _model_config = candidate, config
        return _model


def validate_vector(vector, dimension: int | None = None) -> list[float]:
    values = [float(value) for value in vector]
    expected = settings.embedding_dim if dimension is None else dimension
    if len(values) != expected:
        raise ValueError(f"Embedding dimension {len(values)} differs from configured {expected}")
    norm = math.sqrt(sum(value * value for value in values))
    if not all(math.isfinite(value) for value in values) or not math.isfinite(norm) or norm == 0:
        raise ValueError("Embedding must be finite and nonzero")
    return [value / norm for value in values]


def _encode(texts: list[str], prefix: str) -> list[list[float]]:
    if not texts:
        return []
    if any(not text.strip() for text in texts):
        raise ValueError("Cannot embed empty text")
    with _lock:
        model = _get_model()
        values = model.encode(
            [prefix + text for text in texts],
            batch_size=settings.embedding_batch_size,
            normalize_embeddings=True,
            truncate_dim=settings.embedding_dim,
            # Avoid applying configured SentenceTransformer prompts a second time.
            prompt="",
            convert_to_numpy=True,
            show_progress_bar=False,
        )
    if len(values) != len(texts):
        raise ValueError("Model returned an unexpected number of embeddings")
    return [validate_vector(vector) for vector in values]


def embed_documents(texts: list[str]) -> list[list[float]]:
    return _encode(texts, settings.embedding_document_prefix)


def embed_query(text: str) -> list[float]:
    return _encode([text], settings.embedding_query_prefix)[0]
