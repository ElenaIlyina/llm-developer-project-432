from tempfile import SpooledTemporaryFile
from unittest.mock import AsyncMock

import pytest
from fastapi import HTTPException, UploadFile

from app.routers import documents
from app.services.documents import InvalidUpload
from app.temporal import client


def upload():
    file = SpooledTemporaryFile()
    file.write(b"pdf bytes")
    file.seek(0)
    return UploadFile(file=file, filename="source.pdf")


def record(status="new"):
    return {
        "id": "a" * 64,
        "filename": "source.pdf",
        "format": "pdf",
        "size_bytes": 9,
        "status": status,
        "chunk_count": 0,
        "error": None,
    }


@pytest.mark.asyncio
async def test_upload_returns_identity_and_starts_durable_process(monkeypatch):
    monkeypatch.setattr(documents, "run_in_threadpool", AsyncMock(return_value=record()))
    start = AsyncMock()
    monkeypatch.setattr(documents, "ensure_document_started", start)
    file = upload()
    result = await documents.upload_document(file)
    assert result["document_id"] == "a" * 64
    assert result["status"] == "new"
    assert file.file.closed
    start.assert_awaited_once()


@pytest.mark.asyncio
async def test_upload_failure_closes_file_and_does_not_start_workflow(monkeypatch):
    monkeypatch.setattr(
        documents, "run_in_threadpool", AsyncMock(side_effect=InvalidUpload("Too big", 413))
    )
    start = AsyncMock()
    monkeypatch.setattr(documents, "ensure_document_started", start)
    file = upload()
    with pytest.raises(HTTPException) as exc:
        await documents.upload_document(file)
    assert exc.value.status_code == 413 and file.file.closed
    start.assert_not_called()


@pytest.mark.asyncio
async def test_unavailable_temporal_keeps_document_id_for_repeat_upload(monkeypatch):
    monkeypatch.setattr(documents, "run_in_threadpool", AsyncMock(return_value=record()))
    monkeypatch.setattr(
        documents, "ensure_document_started", AsyncMock(side_effect=RuntimeError("offline"))
    )
    with pytest.raises(HTTPException) as exc:
        await documents.upload_document(upload())
    assert exc.value.status_code == 503
    assert exc.value.detail["document_id"] == "a" * 64


@pytest.mark.asyncio
async def test_indexed_document_does_not_start_again(monkeypatch):
    connect = AsyncMock()
    monkeypatch.setattr(client, "connect", connect)
    assert await client.ensure_document_started(record("indexed")) == "document-" + "a" * 64
    connect.assert_not_called()


def test_status_includes_chunk_count_and_unknown_document_is_404(monkeypatch):
    doc = record("indexed")
    doc["chunk_count"] = 5
    monkeypatch.setattr(documents.documents, "get_document", lambda _: doc)
    assert documents.document_status(doc["id"])["chunk_count"] == 5
    monkeypatch.setattr(documents.documents, "get_document", lambda _: None)
    with pytest.raises(HTTPException) as exc:
        documents.document_status("missing")
    assert exc.value.status_code == 404
