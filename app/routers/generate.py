from fastapi import APIRouter, Header, HTTPException
from starlette.concurrency import run_in_threadpool
from temporalio.service import RPCError

from app.repositories import jobs
from app.schemas.jobs import GenerateCardIn
from app.temporal.client import ensure_rag_started

router = APIRouter(tags=["generation"])


@router.post("/generate-card", status_code=202)
async def generate_card(body: GenerateCardIn, idempotency_key: str | None = Header(default=None)):
    payload = {"kind": "rag", **body.model_dump()}
    key = f"rag:{idempotency_key}" if idempotency_key is not None else None
    try:
        job = await run_in_threadpool(jobs.create_rag_job, payload, key)
    except jobs.UnknownDocuments as exc:
        raise HTTPException(404, str(exc)) from exc
    if job["payload"].get("kind") != "rag":
        raise HTTPException(409, "Idempotency key belongs to another operation")
    try:
        workflow_id = await ensure_rag_started(job)
    except (RPCError, OSError, RuntimeError) as exc:
        raise HTTPException(
            503, detail={"id": job["id"], "message": "Temporal unavailable; retry the same key"}
        ) from exc
    return {
        "job_id": job["id"],
        "id": job["id"],
        "status": job["status"],
        "workflow_id": workflow_id,
    }
