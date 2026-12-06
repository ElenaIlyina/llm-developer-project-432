"""Additional constraints for newly generated RAG drafts, preserving stored cards."""

import re
from typing import Self

from pydantic import Field, field_validator, model_validator

from app.schemas.cards import CardDraft, ContractModel, NonBlank, SEOBlock, SourceRef


class RAGSEOBlock(SEOBlock):
    title: NonBlank = Field(max_length=60)
    description: NonBlank = Field(max_length=160)


class RAGDraft(CardDraft):
    characteristics: dict[NonBlank, NonBlank]
    missing_fields: list[NonBlank]
    seo: RAGSEOBlock

    @field_validator("characteristics")
    @classmethod
    def plain_characteristic_names(cls, values):
        for name in values:
            if (name.startswith("/") or name.casefold().startswith("characteristics/")
                    or re.fullmatch(r"~[01]+", name)):
                raise ValueError(
                    "Characteristic names must be product labels, not JSON Pointer paths"
                )
        return values


    @field_validator("missing_fields")
    @classmethod
    def product_missing_fields(cls, fields):
        for field in fields:
            name = field.casefold().lstrip("/")
            if re.match(
                r"^(?:seo|title|description|benefits|sources|confidence|missing_fields)"
                r"(?:$|[/._\[\s])", name
            ) or field.startswith("/"):
                raise ValueError(
                    "missing_fields must name missing product facts, not card paths: " + field
                )
        return fields

    @model_validator(mode="after")
    def validate_editorial_fields(self) -> Self:
        accounted = {name.casefold() for name in self.characteristics}
        accounted.update(name.casefold() for name in self.missing_fields)
        absent = [
            name for name in ("Гарантия", "Цвет", "Страна-производитель")
            if name.casefold() not in accounted
        ]
        if absent:
            raise ValueError(
                "Each important product field must be in characteristics or missing_fields: "
                + ", ".join(absent)
            )
        return self


class CitationPatch(ContractModel):
    sources: list[SourceRef] = Field(min_length=1)


class RAGContent(RAGDraft):
    sources: list[SourceRef] = Field(default_factory=list, max_length=0)
