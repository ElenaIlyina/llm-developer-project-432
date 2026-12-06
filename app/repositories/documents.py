from psycopg.rows import dict_row

from app.core.db import connection
from app.parsers.types import Chunk
from app.repositories import chunks, jobs


def _get(conn, document_id: str) -> dict | None:
    with conn.cursor(row_factory=dict_row) as cursor:
        cursor.execute(
            """SELECT d.*, (SELECT count(*) FROM chunks c WHERE c.document_id = d.id) AS chunk_count,
            (SELECT count(*) FROM chunks c WHERE c.document_id=d.id AND c.embedding IS NOT NULL
              AND c.embedding_key=d.embedding_key) AS embedded_chunk_count
            FROM documents d WHERE d.id = %s""",
            (document_id,),
        )
        return cursor.fetchone()


def create_document(*, sha256: str, filename: str, format: str, size_bytes: int) -> dict:
    with connection() as conn:
        # Serialize same-content uploads without creating orphan job records.
        lock_key = int.from_bytes(bytes.fromhex(sha256)[:8], "big", signed=True)
        conn.execute("SELECT pg_advisory_xact_lock(%s)", (lock_key,))
        existing = _get(conn, sha256)
        if existing is not None:
            return existing
        job_id = jobs.create_job(conn, {"kind": "document", "document_id": sha256}, None)
        conn.execute(
            """INSERT INTO documents (id, sha256, filename, format, storage_key, size_bytes, job_id)
            VALUES (%s, %s, %s, %s, %s, %s, %s)""",
            (sha256, sha256, filename, format, sha256, size_bytes, job_id),
        )
        return _get(conn, sha256)


def get_document(document_id: str) -> dict | None:
    with connection() as conn:
        return _get(conn, document_id)


def _status(conn, document_id: str, state: str, error: str | None = None) -> None:
    row = conn.execute(
        """UPDATE documents SET status = %s, error = %s, updated_at = now()
        WHERE id = %s RETURNING job_id""",
        (state, error, document_id),
    ).fetchone()
    if row is None:
        raise KeyError(f"Document not found: {document_id}")
    jobs.set_status(conn, row[0], state, error=error)


def mark_parsing(document_id: str) -> str:
    with connection() as conn:
        # Retries after a committed result must not regress a terminal document.
        doc = conn.execute(
            "SELECT status FROM documents WHERE id = %s FOR UPDATE", (document_id,)
        ).fetchone()
        if doc is None:
            raise KeyError(f"Document not found: {document_id}")
        if doc[0] == "new":
            _status(conn, document_id, "parsing")
            return "parsing"
        return doc[0]


def save_indexed(document_id: str, parsed_chunks: list[Chunk]) -> str:
    if not parsed_chunks:
        raise ValueError("Cannot index a document without chunks")
    with connection() as conn:
        row = conn.execute(
            "SELECT status FROM documents WHERE id = %s FOR UPDATE", (document_id,)
        ).fetchone()
        if row is None:
            raise KeyError(f"Document not found: {document_id}")
        if row[0] in {"indexed", "failed"}:
            return row[0]
        chunks.replace_chunks(conn, document_id, parsed_chunks)
        _status(conn, document_id, "indexed")
        return "indexed"


def mark_failed(document_id: str, error: str) -> None:
    with connection() as conn:
        doc = conn.execute(
            "SELECT status FROM documents WHERE id = %s FOR UPDATE", (document_id,)
        ).fetchone()
        if doc is None:
            raise KeyError(f"Document not found: {document_id}")
        if doc[0] == "indexed":
            return
        conn.execute("DELETE FROM chunks WHERE document_id = %s", (document_id,))
        conn.execute(
            "UPDATE documents SET embedding_status='failed', embedding_error=%s WHERE id=%s",
            (error, document_id),
        )
        _status(conn, document_id, "failed", error)


def set_embedding_state(document_id: str, state: str, key: str, error: str | None = None) -> None:
    with connection() as conn:
        conn.execute(
            """UPDATE documents SET embedding_status=%s, embedding_key=%s, embedding_error=%s,
            updated_at=now() WHERE id=%s AND status='indexed'""",
            (state, key, error, document_id),
        )


def embedding_summary(document_id: str, key: str) -> dict:
    with connection() as conn, conn.cursor(row_factory=dict_row) as cursor:
        cursor.execute(
            """SELECT count(*) AS total,
            count(*) FILTER (WHERE embedding IS NOT NULL AND embedding_key=%s) AS embedded
            FROM chunks WHERE document_id=%s""",
            (key, document_id),
        )
        return cursor.fetchone()


def finalize_embeddings(key: str, document_id: str | None = None) -> None:
    """Also repair readiness after a crash between the last vector batch and final status."""
    with connection() as conn:
        conn.execute(
            """UPDATE documents d SET embedding_status='ready', embedding_error=NULL, updated_at=now()
            WHERE d.status='indexed' AND d.embedding_key=%s
              AND (%s::text IS NULL OR d.id=%s)
              AND EXISTS (SELECT 1 FROM chunks c WHERE c.document_id=d.id)
              AND NOT EXISTS (SELECT 1 FROM chunks c WHERE c.document_id=d.id
                  AND (c.embedding IS NULL OR c.embedding_key IS DISTINCT FROM %s))""",
            (key, document_id, document_id, key),
        )


def document_title(document_id: str, max_chars: int | None = 240) -> str:
    with connection() as conn:
        row = conn.execute(
            """SELECT d.filename, (SELECT c.text FROM chunks c
                            WHERE c.document_id=d.id ORDER BY ordinal LIMIT 1)
                            FROM documents d WHERE d.id=%s""",
            (document_id,),
        ).fetchone()
    if row is None:
        raise KeyError("Document not found")
    return (row[1] or row[0])[:max_chars]
