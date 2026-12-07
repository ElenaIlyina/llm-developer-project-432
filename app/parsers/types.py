from dataclasses import dataclass, field
from typing import Literal


class DocumentParseError(ValueError):
    """Permanent input failure, safe to report as a document rejection."""


@dataclass(frozen=True)
class Block:
    text: str
    page: int
    section: str
    kind: Literal["text", "table_row", "table"] = "text"
    page_kind: Literal["physical", "logical", "sheet"] = "physical"
    sku: str | None = None
    brand: str | None = None
    headers: tuple[str, ...] = ()
    metadata: dict = field(default_factory=dict)

    rows: tuple = ()

    @property
    def content(self) -> str:
        return self.text


@dataclass(frozen=True)
class Chunk:
    id: str
    document_id: str
    ordinal: int
    text: str
    page: int
    section: str
    sku: str | None
    brand: str | None
    metadata: dict


    def __getitem__(self, key):
        if key == "metadata":
            return {**self.metadata, "doc_id": self.document_id, "page": self.page,
                    "section": self.section, **({"articul": self.sku} if self.sku else {})}
        return getattr(self, key)
