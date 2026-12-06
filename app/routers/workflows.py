"""Workflow inspection and human decisions; public job state remains in PostgreSQL."""

from datetime import timedelta

from fastapi import APIRouter, Header, HTTPException
from temporalio.client import WorkflowExecutionStatus, WorkflowFailureError
from temporalio.service import RPCError, RPCStatusCode

from app.routers.jobs import create_job
from app.schemas.jobs import JobIn
from app.temporal.client import connect

router = APIRouter(tags=["workflows"])
RPC_TIMEOUT = timedelta(seconds=10)


def _rpc_error(exc: RPCError) -> HTTPException:
    if exc.status == RPCStatusCode.NOT_FOUND:
        return HTTPException(404, "workflow not found")
    if exc.status == RPCStatusCode.FAILED_PRECONDITION:
        return HTTPException(409, "workflow is already closed")
    return HTTPException(503, "Temporal unavailable")


async def _handle(wf_id: str):
    try:
        client = await connect()
        return client.get_workflow_handle(wf_id)
    except (RPCError, OSError, RuntimeError) as exc:
        raise HTTPException(503, "Temporal unavailable") from exc


@router.post("/workflows", status_code=202)
async def start_workflow(body: JobIn, idempotency_key: str | None = Header(default=None)):
    job = await create_job(body, idempotency_key)
    return {"id": job["workflow_id"], "job_id": job["id"], "status": job["status"]}


@router.get("/workflows/{wf_id}")
async def workflow_status(wf_id: str):
    handle = await _handle(wf_id)
    try:
        desc = await handle.describe(rpc_timeout=RPC_TIMEOUT)
        state = await handle.query("current_status", rpc_timeout=RPC_TIMEOUT)
    except RPCError as exc:
        raise _rpc_error(exc) from exc
    return {"id": wf_id, "run_status": desc.status.name, "status": state}


async def _signal(wf_id: str, decision: str):
    handle = await _handle(wf_id)
    try:
        desc = await handle.describe(rpc_timeout=RPC_TIMEOUT)
        if desc.status != WorkflowExecutionStatus.RUNNING:
            raise HTTPException(409, "workflow is already closed")
        if await handle.query("current_status", rpc_timeout=RPC_TIMEOUT) != "awaiting_approval":
            raise HTTPException(409, "workflow is not awaiting approval")
        if decision == "approve" and wf_id.startswith("rag-"):
            if not await handle.query("can_approve", rpc_timeout=RPC_TIMEOUT):
                raise HTTPException(409, "Source verification failed; approval is blocked")
        await handle.signal(decision, rpc_timeout=RPC_TIMEOUT)
    except RPCError as exc:
        raise _rpc_error(exc) from exc
    return {"id": wf_id, "signaled": decision}


@router.post("/workflows/{wf_id}/approve")
async def approve(wf_id: str):
    return await _signal(wf_id, "approve")


@router.post("/workflows/{wf_id}/reject")
async def reject(wf_id: str):
    return await _signal(wf_id, "reject")


@router.get("/workflows/{wf_id}/result")
async def workflow_result(wf_id: str):
    handle = await _handle(wf_id)
    try:
        desc = await handle.describe(rpc_timeout=RPC_TIMEOUT)
        if desc.status == WorkflowExecutionStatus.RUNNING:
            raise HTTPException(409, "workflow is still running")
        result = await handle.result(rpc_timeout=RPC_TIMEOUT)
    except RPCError as exc:
        raise _rpc_error(exc) from exc
    except WorkflowFailureError as exc:
        raise HTTPException(409, "workflow failed; see Temporal history") from exc
    return {"id": wf_id, "result": result}
