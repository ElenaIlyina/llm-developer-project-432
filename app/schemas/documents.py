from typing import Literal

from pydantic import BaseModel


class DocumentOut(BaseModel):
    document_id: str
    filename: str
    format: str
    size_bytes: int | None
    status: Literal["new", "parsing", "indexed", "failed"]
    chunk_count: int
    error: str | None
    workflow_id: str
    embedding_status: Literal["pending", "indexing", "ready", "failed"] = "pending"
    embedding_error: str | None = None
    embedding_key: str | None = None
    embedded_chunk_count: int = 0
