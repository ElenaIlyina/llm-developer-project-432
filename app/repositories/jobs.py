"""Job persistence. Each public operation borrows a connection briefly."""

import uuid

import psycopg
from psycopg.types.json import Jsonb

from app.core.db import connection
from app.schemas.cards import CardDraft


def create_job(conn: psycopg.Connection, payload: dict, idempotency_key: str | None) -> str:
    job_id = uuid.uuid4().hex
    # A unique constraint arbitrates concurrent requests; the first payload is immutable.
    row = conn.execute(
        """INSERT INTO jobs (id, idempotency_key, payload) VALUES (%s, %s, %s)
        ON CONFLICT (idempotency_key) DO UPDATE
        SET idempotency_key = EXCLUDED.idempotency_key
        RETURNING id""",
        (job_id, idempotency_key, Jsonb(payload)),
    ).fetchone()
    return row[0]


def get_job(conn: psycopg.Connection, job_id: str) -> dict | None:
    row = conn.execute(
        "SELECT id, status, attempts, result, error, payload, retrieval_context, citation_errors, citations_valid FROM jobs WHERE id = %s",
        (job_id,),
    ).fetchone()
    if row is None:
        return None
    result = CardDraft.model_validate(row[3]).model_dump() if row[3] is not None else None
    job = {"id": row[0], "status": row[1], "attempts": row[2], "result": result, "error": row[4]}
    if row[5].get("kind") == "document":
        job["workflow_id"] = f"document-{row[5]['document_id']}"
    if row[5].get("kind") == "rag":
        job["workflow_id"] = f"rag-{row[0]}"
    job.update(retrieval_context=row[6], citation_errors=row[7], citations_valid=row[8])
    job["security_report"] = (row[6] or {}).get("security_report")
    return job


def create_or_get_job(payload: dict, idempotency_key: str | None) -> dict:
    with connection() as conn:
        job_id = create_job(conn, payload, idempotency_key)
        job = get_job(conn, job_id)
        job["payload"] = conn.execute(
            "SELECT payload FROM jobs WHERE id = %s", (job_id,)
        ).fetchone()[0]
    return job


def read_job(job_id: str) -> dict | None:
    with connection() as conn:
        return get_job(conn, job_id)


def set_status(
    conn: psycopg.Connection,
    job_id: str,
    status: str,
    *,
    result: CardDraft | None = None,
    error: str | None = None,
    attempts: int | None = None,
) -> None:
    sets = ["status = %s", "updated_at = now()", "error = %s"]
    args: list = [status, error]
    if result is not None:
        sets.append("result = %s")
        args.append(Jsonb(result.model_dump()))
    if attempts is not None:
        # Absolute logical generation number: an activity retried after commit is harmless.
        sets.append("attempts = %s")
        args.append(attempts)
    args.append(job_id)
    changed = conn.execute(f"UPDATE jobs SET {', '.join(sets)} WHERE id = %s", args).rowcount
    if changed != 1:
        raise KeyError(f"job not found: {job_id}")


def update_job(job_id: str, status: str, **kwargs) -> None:
    with connection() as conn:
        set_status(conn, job_id, status, **kwargs)


class UnknownDocuments(ValueError):
    pass


def create_rag_job(payload: dict, idempotency_key: str | None) -> dict:
    with connection() as conn:
        if idempotency_key is not None:
            row = conn.execute(
                "SELECT id FROM jobs WHERE idempotency_key=%s", (idempotency_key,)
            ).fetchone()
            if row:
                job = get_job(conn, row[0])
                job["payload"] = conn.execute(
                    "SELECT payload FROM jobs WHERE id=%s", (row[0],)
                ).fetchone()[0]
                return job
        found = {
            row[0]
            for row in conn.execute(
                "SELECT id FROM documents WHERE id=ANY(%s::text[])", (payload["document_ids"],)
            )
        }
        missing = set(payload["document_ids"]) - found
        if missing:
            raise UnknownDocuments("Unknown document IDs: " + ", ".join(sorted(missing)))
        job_id = create_job(conn, payload, idempotency_key)
        job = get_job(conn, job_id)
        job["payload"] = conn.execute("SELECT payload FROM jobs WHERE id=%s", (job_id,)).fetchone()[
            0
        ]
        return job


def save_context(job_id: str, context: dict) -> None:
    with connection() as conn:
        conn.execute(
            "UPDATE jobs SET retrieval_context=%s, citation_errors='[]'::jsonb, citations_valid=NULL WHERE id=%s",
            (Jsonb(context), job_id),
        )


def save_citation_check(job_id: str, draft: CardDraft, errors: list[str]) -> None:
    with connection() as conn:
        conn.execute(
            """UPDATE jobs SET result=%s, citation_errors=%s, citations_valid=%s, updated_at=now()
                      WHERE id=%s""",
            (Jsonb(draft.model_dump()), Jsonb(errors), not errors, job_id),
        )
