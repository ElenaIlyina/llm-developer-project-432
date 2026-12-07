"""Product-card contracts. Defaults for new fields keep stored step-3 drafts readable."""

from typing import Annotated, Any, Literal, Self

from pydantic import (
    AliasChoices,
    BaseModel,
    ConfigDict,
    Field,
    StringConstraints,
    field_validator,
    model_validator,
)

NonBlank = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]


class ContractModel(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True, allow_inf_nan=False)


def _without_empty_characteristics(data: Any) -> Any:
    if not isinstance(data, dict) or not isinstance(data.get("characteristics"), dict):
        return data
    data = dict(data)
    characteristics, absent = {}, []
    for key, value in data["characteristics"].items():
        if value is None or (isinstance(value, str) and not value.strip()):
            absent.append(key)
        else:
            characteristics[key] = value
    data["characteristics"] = characteristics
    missing = data.get("missing_fields", [])
    if isinstance(missing, list):
        data["missing_fields"] = missing + absent
    return data


class FactFields(ContractModel):
    characteristics: dict[NonBlank, NonBlank] = Field(default_factory=dict)
    missing_fields: list[NonBlank] = Field(default_factory=list)

    @model_validator(mode="before")
    @classmethod
    def omit_empty_values(cls, data: Any) -> Any:
        return _without_empty_characteristics(data)

    @field_validator("missing_fields")
    @classmethod
    def unique_missing_fields(cls, fields: list[str]) -> list[str]:
        seen = set()
        result = []
        for field in fields:
            if field.casefold() not in seen:
                result.append(field)
                seen.add(field.casefold())
        return result

    @model_validator(mode="after")
    def no_conflicting_fields(self) -> Self:
        present = {key.casefold() for key in self.characteristics}
        if present.intersection(field.casefold() for field in self.missing_fields):
            raise ValueError("A field cannot be both a characteristic and missing")
        return self


class SupplierFacts(FactFields):
    product_name: NonBlank = Field(description="Название товара; не добавляй отсутствующие факты")


class SEOBlock(ContractModel):
    title: str = Field(default="", max_length=60)
    description: str = Field(default="", max_length=160)
    keywords: list[NonBlank] = Field(default_factory=list)


class SourceRef(ContractModel):
    chunk_id: NonBlank
    fields: list[NonBlank] = Field(
        default_factory=list, description="JSON Pointer paths of supported claims"
    )
    quote: NonBlank | None = None
    document_id: NonBlank | None = Field(default=None, validation_alias=AliasChoices("document_id", "doc_id"))
    score: float | None = Field(default=None, ge=0, le=1)

    @property
    def doc_id(self) -> str:
        return self.document_id or ""
    page: int | None = Field(default=None, ge=1)
    section: NonBlank | None = None


class CardDraft(FactFields):
    title: NonBlank = Field(max_length=60, description="Заголовок, максимум 60 символов")
    description: NonBlank = Field(description="Описание только по известным фактам")
    benefits: list[NonBlank] = Field(default_factory=list)
    seo: SEOBlock = Field(default_factory=SEOBlock)
    sources: list[SourceRef] = Field(default_factory=list)
    confidence: float = Field(default=0.0, ge=0.0, le=1.0, description="Уверенность от 0 до 1")


class CritiqueReport(ContractModel):
    sources: list[SourceRef] = Field(default_factory=list)
    verdict: Literal["approve", "regenerate"]
    issues: list[NonBlank] = Field(default_factory=list)


CardField = Literal[
    "title",
    "description",
    "characteristics",
    "benefits",
    "seo",
    "sources",
    "missing_fields",
    "confidence",
]


class CardFieldRepairIn(ContractModel):
    # A draft with an invalid title must reach the repair service, not fail at the HTTP boundary.
    draft: dict[str, Any]
    field: CardField
    instruction: NonBlank = "Исправь поле по контракту, не добавляя новых фактов."


Seo = SEOBlock
