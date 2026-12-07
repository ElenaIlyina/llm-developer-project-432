from decimal import Decimal
from pathlib import Path
from typing import Annotated, Literal

from pydantic import Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

Price = Annotated[Decimal, Field(ge=0, allow_inf_nan=False)]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    llm_base_url: str = "http://localhost:1234/v1"
    llm_api_key: str = "lm-studio"
    llm_model: str = "gemma-4-e4b-it"

    llm_disable_thinking: bool = False

    llm_service_model: str | None = None
    llm_service_disable_thinking: bool = False
    llm_prices_per_million: dict[str, tuple[Price, Price]] = Field(default_factory=dict)
    rag_injection_review_threshold: int = Field(default=2, ge=1)

    database_url: str = "postgresql://card:card@localhost:5432/card"

    temporal_host: str = "localhost:7233"
    temporal_task_queue: str = "card-queue"

    llm_timeout_s: float = Field(default=120.0, gt=0)
    llm_max_retries: int = Field(default=3, ge=1, le=10)

    llm_output_mode: Literal["text", "json_schema"] = "text"
    llm_structured_max_attempts: int = Field(default=3, ge=1, le=5)
    confidence_threshold: float = Field(default=0.75, gt=0.0, le=1.0)

    upload_dir: Path = Path("uploads")
    max_upload_bytes: int = Field(default=20 * 1024 * 1024, ge=1)
    chunk_size: int = Field(default=800, ge=32)
    chunk_overlap: int = Field(default=120, ge=0)

    embedding_model: str = "google/embeddinggemma-300m"
    embedding_revision: str = "57c266a740f537b4dc058e1b0cda161fd15afa75"
    embedding_model_path: str | None = None
    embedding_dim: int = Field(default=768, ge=1, le=2000)
    embedding_local_files_only: bool = False
    embedding_document_prefix: str = "title: none | text: "
    embedding_query_prefix: str = "task: search result | query: "
    embedding_batch_size: int = Field(default=16, ge=1, le=256)
    retrieval_min_similarity: float = Field(default=0.32768, ge=0.0, le=1.0)
    retrieval_min_keyword_score: float = Field(default=0.0, ge=0.0, le=1.0)
    retrieval_min_hybrid_score: float = Field(default=0.0, ge=0.0, le=1.0)
    retrieval_candidates: int = Field(default=50, ge=1, le=500)
    retrieval_rrf_k: int = Field(default=60, ge=1)

    rag_context_max_chars: int = Field(default=8000, ge=256, le=50000)
    rag_top_k: int = Field(default=12, ge=1, le=100)
    rag_max_attempts: int = Field(default=3, ge=1, le=3)

    @property
    def embed_dim(self) -> int:
        return self.embedding_dim

    @property
    def suspicious_chunk_limit(self) -> int:
        # Maximum excluded chunks before review; threshold itself is inclusive.
        return self.rag_injection_review_threshold - 1

    @model_validator(mode="after")
    def validate_chunk_window(self):
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError("CHUNK_OVERLAP must be less than CHUNK_SIZE")
        return self


settings = Settings()
