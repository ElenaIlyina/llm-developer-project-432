from pydantic import BaseModel, Field, field_validator

from app.schemas.cards import CardDraft


class JobIn(BaseModel):
    supplier_text: str = Field(min_length=1)


class JobOut(BaseModel):
    id: str
    status: str
    attempts: int
    result: CardDraft | None = None
    error: str | None = None
    workflow_id: str | None = None
    retrieval_context: dict | None = None
    security_report: dict | None = None
    citation_errors: list[str] = Field(default_factory=list)
    citations_valid: bool | None = None


class GenerateCardIn(BaseModel):
    document_ids: list[str] = Field(min_length=1, max_length=20)
    product_hint: str | None = Field(default=None, max_length=1000)

    @field_validator("document_ids")
    @classmethod
    def nonempty_unique_ids(cls, values):
        if any(not value.strip() for value in values):
            raise ValueError("Document identifiers must not be blank")
        return list(dict.fromkeys(value.strip() for value in values))

    @field_validator("product_hint")
    @classmethod
    def strip_hint(cls, value):
        return value.strip() or None if value is not None else None
