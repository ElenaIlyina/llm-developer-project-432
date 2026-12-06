import os
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from io import BytesIO
from pathlib import Path

import psycopg
import pytest
from psycopg import sql
from psycopg.conninfo import make_conninfo

from app.core import db, migrate
from app.rag import embedder
from app.repositories import chunks, documents, jobs
from app.services import documents as service

DATA = Path(__file__).resolve().parents[1] / "data"


@pytest.fixture
def database(monkeypatch, tmp_path):
    url = os.getenv("TEST_DATABASE_URL")
    if not url:
        pytest.skip("Set TEST_DATABASE_URL to a dedicated PostgreSQL test database")
    schema = "docs_" + uuid.uuid4().hex
    with psycopg.connect(url, autocommit=True) as admin:
        admin.execute(sql.SQL("CREATE SCHEMA {}").format(sql.Identifier(schema)))
        scoped = make_conninfo(url, options=f"-csearch_path={schema},public")
        migrate.migrate(scoped)
        monkeypatch.setattr(db.settings, "database_url", scoped)
        monkeypatch.setattr(service.settings, "upload_dir", tmp_path / "uploads")
        monkeypatch.setattr(
            embedder, "embed_documents", lambda texts: [[1.0] + [0.0] * 767 for _ in texts]
        )
        db.close_pool()
        db.open_pool()
        try:
            yield scoped
        finally:
            db.close_pool()
            admin.execute(sql.SQL("DROP SCHEMA {} CASCADE").format(sql.Identifier(schema)))


@pytest.mark.integration
def test_all_supplied_documents_persist_chunks_or_explicit_scan_failure(database):
    for name in [
        "blender_passport.pdf",
        "blender_kp.docx",
        "kettle_spec.xlsx",
        "kettle_manual.pdf",
        "boiler_scan.pdf",
    ]:
        doc = service.store_upload(BytesIO((DATA / name).read_bytes()), name)
        service.process_document(doc["id"], 300, 40)
        state = documents.get_document(doc["id"])
        persisted = chunks.list_chunks(doc["id"], limit=200)
        job = jobs.read_job(doc["job_id"])
        assert job["status"] == state["status"]
        assert job["workflow_id"] == f"document-{doc['id']}"
        if name == "boiler_scan.pdf":
            assert state["status"] == "failed" and "no text layer" in state["error"]
            assert state["chunk_count"] == 0 and not persisted
            from app.parsers.types import Chunk

            late = Chunk("late", doc["id"], 0, "Late result", 1, "Section", None, None, {})
            assert documents.save_indexed(doc["id"], [late]) == "failed"
            assert documents.get_document(doc["id"])["chunk_count"] == 0
        else:
            assert state["status"] == "indexed"
            assert state["chunk_count"] == len(persisted) > 0
            assert all(
                chunk["document_id"] == doc["id"] and chunk["page"] > 0 and chunk["section"]
                for chunk in persisted
            )
            service.process_document(doc["id"], 300, 40)
            assert chunks.list_chunks(doc["id"], limit=200) == persisted
            documents.mark_failed(doc["id"], "Late failure")
            assert documents.get_document(doc["id"])["status"] == "indexed"


@pytest.mark.integration
def test_concurrent_repeat_upload_creates_one_document_job_and_file(database):
    data = (DATA / "kettle_spec.xlsx").read_bytes()

    def upload(number):
        return service.store_upload(BytesIO(data), f"copy-{number}.xlsx")["id"]

    with ThreadPoolExecutor(max_workers=4) as executor:
        ids = list(executor.map(upload, range(4)))
    assert len(set(ids)) == 1
    with db.connection() as conn:
        assert conn.execute("SELECT count(*) FROM documents").fetchone()[0] == 1
        assert conn.execute("SELECT count(*) FROM jobs").fetchone()[0] == 1
    assert len(list(service.settings.upload_dir.iterdir())) == 1


@pytest.mark.integration
def test_failed_chunk_insert_rolls_back_deletion_and_status(database):
    from app.parsers.chunker import chunk_blocks
    from app.parsers.types import Block

    doc = service.store_upload(BytesIO((DATA / "kettle_spec.xlsx").read_bytes()), "spec.xlsx")
    documents.mark_parsing(doc["id"])
    good = chunk_blocks([Block("Original", 1, "Section")], doc["id"])
    with db.connection() as conn:
        chunks.replace_chunks(conn, doc["id"], good)
    with pytest.raises(psycopg.errors.CheckViolation):
        documents.save_indexed(doc["id"], [replace(good[0], page=0)])
    assert chunks.list_chunks(doc["id"])[0]["text"] == "Original"
    assert documents.get_document(doc["id"])["status"] == "parsing"


@pytest.mark.integration
@pytest.mark.temporal
@pytest.mark.asyncio
async def test_real_temporal_indexes_supplied_files_using_threaded_activity(database):
    import asyncio

    from temporalio.client import Client
    from temporalio.worker import Worker

    from app.temporal.activities import (
        fail_document_activity,
        index_document_activity,
        parse_document_activity,
    )
    from app.temporal.workflows import DocumentWorkflow

    host = os.getenv("TEMPORAL_TEST_HOST")
    if not host:
        pytest.skip("Set TEMPORAL_TEST_HOST to a running local Temporal dev server")
    client = await Client.connect(host)
    queue = "document-test-" + uuid.uuid4().hex
    handles = []
    with ThreadPoolExecutor(max_workers=2) as executor:
        async with Worker(
            client,
            task_queue=queue,
            workflows=[DocumentWorkflow],
            activities=[parse_document_activity, fail_document_activity, index_document_activity],
            activity_executor=executor,
            max_concurrent_activities=2,
        ):
            try:
                for path in sorted(DATA.iterdir()):
                    if path.suffix not in {".pdf", ".docx", ".xlsx"}:
                        continue
                    doc = service.store_upload(BytesIO(path.read_bytes()), path.name)
                    handle = await client.start_workflow(
                        DocumentWorkflow.run,
                        args=[doc["id"], 300, 40],
                        id=queue + "-" + doc["id"],
                        task_queue=queue,
                    )
                    handles.append((handle, doc["id"], path.name))
                for handle, document_id, name in handles:
                    result = await asyncio.wait_for(handle.result(), timeout=30)
                    expected = "failed" if name == "boiler_scan.pdf" else "indexed"
                    assert result["status"] == expected
                    assert documents.get_document(document_id)["status"] == expected
            finally:
                for handle, _, _ in handles:
                    try:
                        await handle.terminate(reason="test cleanup")
                    except Exception:
                        pass
