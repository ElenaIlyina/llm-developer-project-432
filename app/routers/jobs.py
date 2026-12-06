from fastapi import APIRouter, Header, HTTPException
from starlette.concurrency import run_in_threadpool
from temporalio.service import RPCError

from app.repositories import jobs
from app.schemas.jobs import JobIn, JobOut
from app.temporal.client import ensure_started, workflow_id

router = APIRouter(tags=["jobs"])


@router.post("/jobs", status_code=202)
async def create_job(body: JobIn, idempotency_key: str | None = Header(default=None)):
    job = await run_in_threadpool(jobs.create_or_get_job, body.model_dump(), idempotency_key)
    try:
        wf_id = await ensure_started(job)
    except (RPCError, OSError, RuntimeError) as exc:
        # The committed pending job can be started by retrying the same key.
        raise HTTPException(
            503,
            detail={
                "message": "Temporal unavailable; retry with the same Idempotency-Key",
                "id": job["id"],
            },
        ) from exc
    return {"id": job["id"], "status": job["status"], "workflow_id": wf_id}


@router.get("/jobs/{job_id}", response_model=JobOut)
def get_job(job_id: str):
    result = jobs.read_job(job_id)
    if result is None:
        raise HTTPException(404, "job not found")
    return {**result, "workflow_id": result.get("workflow_id", workflow_id(job_id))}
