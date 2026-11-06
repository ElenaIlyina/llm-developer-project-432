from fastapi import APIRouter, Header, HTTPException

from app.core.db import connection
from app.repositories import jobs
from app.schemas.jobs import JobIn
from app.workers.celery_app import celery_app

router = APIRouter(tags=["jobs"])


@router.post("/jobs", status_code=202)
def create_job(body: JobIn, idempotency_key: str | None = Header(default=None)):
    with connection() as conn:
        job_id = jobs.create_job(conn, {"supplier_text": body.supplier_text}, idempotency_key)
    celery_app.send_task(
        "app.workers.tasks.generate_card",
        kwargs={"job_id": job_id, "supplier_text": body.supplier_text}, queue="card.generate",
    )
    return {"id": job_id, "status": "pending"}


@router.get("/jobs/{job_id}")
def get_job(job_id: str):
    with connection() as conn:
        result = jobs.get_job(conn, job_id)
    if result is None:
        raise HTTPException(404, "job not found")
    return result
