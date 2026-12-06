from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from fastapi import HTTPException

from app.routers import generate, workflows
from app.schemas.jobs import GenerateCardIn


@pytest.mark.asyncio
async def test_generate_card_creates_durable_job_with_saved_payload(monkeypatch):
    job = {"id": "job", "status": "pending", "payload": {"kind": "rag", "document_ids": ["first"]}}
    monkeypatch.setattr(generate, "run_in_threadpool", AsyncMock(return_value=job))
    start = AsyncMock(return_value="rag-job")
    monkeypatch.setattr(generate, "ensure_rag_started", start)
    response = await generate.generate_card(GenerateCardIn(document_ids=["doc"]), "key")
    assert response["job_id"] == "job" and response["workflow_id"] == "rag-job"
    start.assert_awaited_once_with(job)


@pytest.mark.asyncio
async def test_rag_approval_endpoint_rejects_unverified_citations(monkeypatch):
    handle = SimpleNamespace(
        describe=AsyncMock(
            return_value=SimpleNamespace(status=workflows.WorkflowExecutionStatus.RUNNING)
        ),
        query=AsyncMock(side_effect=["awaiting_approval", False]),
        signal=AsyncMock(),
    )
    monkeypatch.setattr(workflows, "_handle", AsyncMock(return_value=handle))
    with pytest.raises(HTTPException) as exc:
        await workflows.approve("rag-job")
    assert exc.value.status_code == 409
    handle.signal.assert_not_called()


@pytest.mark.asyncio
async def test_unknown_documents_are_rejected_before_workflow_start(monkeypatch):
    monkeypatch.setattr(
        generate,
        "run_in_threadpool",
        AsyncMock(side_effect=generate.jobs.UnknownDocuments("missing")),
    )
    start = AsyncMock()
    monkeypatch.setattr(generate, "ensure_rag_started", start)
    with pytest.raises(HTTPException) as exc:
        await generate.generate_card(GenerateCardIn(document_ids=["missing"]), None)
    assert exc.value.status_code == 404
    start.assert_not_called()
