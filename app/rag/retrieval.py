from app.core.config import settings
from app.rag import embedder
from app.repositories import chunks


def search(
    query: str,
    mode: str = "hybrid",
    limit: int = 10,
    min_score: float | None = None,
    filters: dict | None = None,
) -> list[dict]:
    query = query.strip()
    if not query:
        raise ValueError("Search query must not be empty")
    options = {
        "limit": limit,
        "candidates": max(limit, settings.retrieval_candidates),
        "filters": filters,
    }
    if mode == "keyword":
        threshold = settings.retrieval_min_keyword_score if min_score is None else min_score
        return chunks.search_keyword(query, min_score=threshold, **options)
    if mode not in {"vector", "hybrid"}:
        raise ValueError("Unknown search mode")
    vector = embedder.embed_query(query)
    key = embedder.embedding_key()
    if mode == "vector":
        threshold = settings.retrieval_min_similarity if min_score is None else min_score
        return chunks.search_vector(vector, key, min_score=threshold, **options)
    return chunks.search_hybrid(
        query,
        vector,
        key,
        min_similarity=settings.retrieval_min_similarity,
        min_keyword_score=settings.retrieval_min_keyword_score,
        min_score=settings.retrieval_min_hybrid_score if min_score is None else min_score,
        rrf_k=settings.retrieval_rrf_k,
        **options,
    )
