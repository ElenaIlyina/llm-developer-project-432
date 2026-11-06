import asyncio

from app.core.db import connection
from app.repositories import jobs
from app.schemas import CardDraft, SupplierFacts
from app.services import pipeline
from app.workers.celery_app import celery_app

MAX_ATTEMPTS = 3


def status(job_id, state, **kwargs):
    with connection() as conn:
        jobs.set_status(conn, job_id, state, **kwargs)


@celery_app.task(name="app.workers.tasks.generate_card")
def generate_card(job_id: str, supplier_text: str, feedback: list[str] | None = None):
    try:
        status(job_id, "extracting")
        facts = asyncio.run(pipeline.extract(supplier_text))
        status(job_id, "generating", bump_attempts=True)
        draft = asyncio.run(pipeline.generate(facts, feedback))
        status(job_id, "critiquing")
        celery_app.send_task(
            "app.workers.tasks.critique_card", queue="card.critique",
            kwargs={"job_id": job_id, "supplier_text": supplier_text,
                    "facts_json": facts.model_dump_json(), "draft_json": draft.model_dump_json()},
        )
    except Exception as exc:
        status(job_id, "failed", error=str(exc))
        raise


@celery_app.task(name="app.workers.tasks.critique_card")
def critique_card(job_id: str, supplier_text: str, facts_json: str, draft_json: str):
    try:
        facts = SupplierFacts.model_validate_json(facts_json)
        draft = CardDraft.model_validate_json(draft_json)
        report = asyncio.run(pipeline.critique(facts, draft))
        if report.verdict == "approve":
            status(job_id, "approved", result=draft)
            return
        with connection() as conn:
            row = jobs.get_job(conn, job_id)
        if row and row["attempts"] < MAX_ATTEMPTS:
            status(job_id, "regenerating")
            celery_app.send_task(
                "app.workers.tasks.generate_card", queue="card.generate",
                kwargs={"job_id": job_id, "supplier_text": supplier_text, "feedback": report.issues},
            )
        else:
            status(job_id, "rejected", result=draft, error="Generation budget exhausted")
    except Exception as exc:
        status(job_id, "failed", error=str(exc))
        raise
