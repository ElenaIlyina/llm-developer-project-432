from typing import Literal

from fastapi import APIRouter, HTTPException, Query

from app.rag import retrieval

router = APIRouter(tags=["search"])


@router.get("/search")
def search(
    query: str = Query(min_length=1),
    mode: Literal["vector", "keyword", "hybrid"] = "hybrid",
    limit: int = Query(default=10, ge=1, le=100),
    min_score: float | None = Query(default=None, ge=0, le=1),
    document_ids: list[str] | None = Query(default=None),
    page: int | None = Query(default=None, ge=1),
    section: str | None = None,
    sku: str | None = None,
    brand: str | None = None,
):
    filters = {
        "document_ids": document_ids,
        "page": page,
        "section": section,
        "sku": sku,
        "brand": brand,
    }
    if not query.strip():
        raise HTTPException(422, "Search query must not be empty")
    hits = retrieval.search(query, mode, limit, min_score, filters)
    return {"query": query, "mode": mode, "hits": hits}
