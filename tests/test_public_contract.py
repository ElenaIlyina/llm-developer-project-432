"""Public programmatic APIs preserve the stricter HTTP safety boundary."""

import asyncio
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import AsyncMock

import pytest

from app.core import db
from app.core.config import settings
from app.guardrails import GuardReport
from app.parsers.docx import parse_docx
from app.schemas.cards import CardDraft, SourceRef
from app.schemas.documents import DocumentOut
from app.services import pipeline
from app.services.json_utils import LLMJsonError, parse_llm_json


def test_public_json_parser_keeps_ambiguity_rejection():
    with pytest.raises(LLMJsonError):
        parse_llm_json('{"first":1} {"second":2}')


def test_source_alias_preserves_document_identity():
    ref = SourceRef(chunk_id="c", doc_id="document", score=0.7)
    assert ref.document_id == "document"
    assert ref.doc_id == "document"
    assert ref.model_dump()["document_id"] == "document"


def test_guard_review_limit_matches_http_threshold(monkeypatch):
    monkeypatch.setattr(settings, "rag_injection_review_threshold", 2)
    assert settings.suspicious_chunk_limit == 1
    assert not GuardReport(suspicious_chunks=["one"]).needs_review
    assert GuardReport(suspicious_chunks=["one", "two"]).needs_review


def test_docx_byte_api_retains_real_table_cells():
    blocks = parse_docx((Path(__file__).parents[1] / "data/blender_kp.docx").read_bytes())
    table = next(block for block in blocks if block.kind == "table")
    assert all(len(row) == len(table.rows[0]) for row in table.rows)
    assert any("BLD-800" in cell for row in table.rows for cell in row)


@pytest.mark.asyncio
async def test_nested_repository_work_joins_caller_transaction_in_thread(monkeypatch):
    borrowed = []
    sentinel = object()

    class Pool:
        @contextmanager
        def connection(self):
            borrowed.append(1)
            yield sentinel

    monkeypatch.setattr(db, "_pool", Pool())

    def nested():
        with db.connection() as conn:
            return conn

    with db.connection() as outer:
        assert await asyncio.to_thread(nested) is outer
    assert borrowed == [1]
    with db.connection():
        pass
    assert borrowed == [1, 1]


@pytest.mark.asyncio
async def test_public_pipeline_exposes_status_with_explicit_low_confidence(monkeypatch):
    facts = pipeline.SupplierFacts(product_name="Товар", characteristics={"Цвет": "Белый"})
    draft = CardDraft(title="Товар", description="Белый", characteristics={"Цвет": "Белый"},
                      confidence=0.2)
    monkeypatch.setattr(pipeline, "extract", AsyncMock(return_value=facts))
    monkeypatch.setattr(pipeline, "generate", AsyncMock(return_value=draft))
    monkeypatch.setattr(pipeline, "critique", AsyncMock(
        return_value=pipeline.CritiqueReport(verdict="approve")))
    result = await pipeline.run_pipeline("Товар")
    assert result == (draft, 1, "awaiting_approval", "needs_review")


def test_imported_document_status_allows_absent_upload():
    doc = DocumentOut(document_id="imported", filename="external.pdf", format="pdf",
                      size_bytes=None, status="indexed", chunk_count=1, error=None,
                      workflow_id="document-imported")
    assert doc.size_bytes is None
