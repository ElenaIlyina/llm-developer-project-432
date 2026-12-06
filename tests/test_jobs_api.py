from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from fastapi import HTTPException
from temporalio.client import WorkflowExecutionStatus
from temporalio.common import WorkflowIDReusePolicy
from temporalio.exceptions import WorkflowAlreadyStartedError
from temporalio.service import RPCError, RPCStatusCode

from app.routers import jobs, workflows
from app.schemas.jobs import JobIn
from app.temporal import client


@pytest.mark.asyncio
async def test_repeated_start_uses_saved_payload_and_rejects_duplicate_id(monkeypatch):
    start = AsyncMock(side_effect=WorkflowAlreadyStartedError("card-job", "CardWorkflow"))
    monkeypatch.setattr(client, "connect", AsyncMock(return_value=SimpleNamespace(start_workflow=start)))
    job = {"id": "job", "status": "pending", "payload": {"supplier_text": "original"}}
    assert await client.ensure_started(job) == "card-job"
    assert start.call_args.kwargs["args"][:2] == ["job", "original"]
    assert start.call_args.kwargs["id_reuse_policy"] == WorkflowIDReusePolicy.REJECT_DUPLICATE


@pytest.mark.asyncio
async def test_completed_job_does_not_restart_after_history_retention(monkeypatch):
    connect = AsyncMock()
    monkeypatch.setattr(client, "connect", connect)
    assert await client.ensure_started({"id": "job", "status": "approved"}) == "card-job"
    connect.assert_not_called()


@pytest.mark.asyncio
async def test_job_start_returns_identifier_and_retryable_failure(monkeypatch):
    saved = {"id": "job", "status": "pending", "payload": {"supplier_text": "first"}}
    monkeypatch.setattr(jobs, "run_in_threadpool", AsyncMock(return_value=saved))
    start = AsyncMock(return_value="card-job")
    monkeypatch.setattr(jobs, "ensure_started", start)
    result = await jobs.create_job(JobIn(supplier_text="first"), "same-key")
    assert result == {"id": "job", "status": "pending", "workflow_id": "card-job"}
    start.assert_awaited_once_with(saved)
    start.side_effect = RuntimeError("cannot connect")
    with pytest.raises(HTTPException) as exc:
        await jobs.create_job(JobIn(supplier_text="first"), "same-key")
    assert exc.value.status_code == 503
    assert exc.value.detail["id"] == "job"


def test_missing_job_is_404(monkeypatch):
    monkeypatch.setattr(jobs.jobs, "read_job", lambda _: None)
    with pytest.raises(HTTPException) as exc:
        jobs.get_job("unknown")
    assert exc.value.status_code == 404


@pytest.mark.asyncio
async def test_workflow_result_does_not_block_for_running_process(monkeypatch):
    result = AsyncMock()
    handle = SimpleNamespace(
        describe=AsyncMock(return_value=SimpleNamespace(status=WorkflowExecutionStatus.RUNNING)),
        result=result,
    )
    monkeypatch.setattr(workflows, "_handle", AsyncMock(return_value=handle))
    with pytest.raises(HTTPException) as exc:
        await workflows.workflow_result("card-job")
    assert exc.value.status_code == 409
    result.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize("decision", ["approve", "reject"])
async def test_human_signal_routes(monkeypatch, decision):
    handle = SimpleNamespace(
        describe=AsyncMock(return_value=SimpleNamespace(status=WorkflowExecutionStatus.RUNNING)),
        query=AsyncMock(return_value="awaiting_approval"), signal=AsyncMock(),
    )
    monkeypatch.setattr(workflows, "_handle", AsyncMock(return_value=handle))
    assert (await getattr(workflows, decision)("card-job"))["signaled"] == decision
    handle.signal.assert_awaited_once_with(decision, rpc_timeout=workflows.RPC_TIMEOUT)
    handle.query.return_value = "generating"
    with pytest.raises(HTTPException) as exc:
        await getattr(workflows, decision)("card-job")
    assert exc.value.status_code == 409


@pytest.mark.asyncio
@pytest.mark.parametrize("code,status", [(RPCStatusCode.NOT_FOUND, 404), (RPCStatusCode.UNAVAILABLE, 503)])
async def test_temporal_errors_are_not_all_mapped_to_404(monkeypatch, code, status):
    handle = SimpleNamespace(describe=AsyncMock(side_effect=RPCError("error", code, b"")))
    monkeypatch.setattr(workflows, "_handle", AsyncMock(return_value=handle))
    with pytest.raises(HTTPException) as exc:
        await workflows.workflow_status("unknown")
    assert exc.value.status_code == status
