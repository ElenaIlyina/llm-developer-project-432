import os
import uuid
from concurrent.futures import ThreadPoolExecutor

import psycopg
import pytest
from psycopg import sql
from psycopg.conninfo import make_conninfo

from app.core import migrate
from app.repositories import jobs
from app.schemas.cards import CardDraft


@pytest.fixture
def database():
    url = os.getenv("TEST_DATABASE_URL")
    if not url:
        pytest.skip("Set TEST_DATABASE_URL to a dedicated PostgreSQL test database")
    schema = "jobs_" + uuid.uuid4().hex
    with psycopg.connect(url, autocommit=True) as admin:
        admin.execute(sql.SQL("CREATE SCHEMA {}").format(sql.Identifier(schema)))
        scoped = make_conninfo(url, options=f"-csearch_path={schema},public")
        try:
            migrate.migrate(scoped)
            yield scoped
        finally:
            admin.execute(sql.SQL("DROP SCHEMA {} CASCADE").format(sql.Identifier(schema)))


@pytest.mark.integration
def test_job_status_result_and_repeated_write(database):
    with psycopg.connect(database) as conn:
        job_id = jobs.create_job(conn, {"supplier_text": "blender"}, "key")
        assert jobs.get_job(conn, job_id)["status"] == "pending"
        assert jobs.get_job(conn, "missing") is None
        for _ in range(2):
            jobs.set_status(conn, job_id, "generating", attempts=2)
        draft = CardDraft(title="Blender", description="800 W", benefits=["Powerful"])
        jobs.set_status(conn, job_id, "awaiting_approval", result=draft)
        job = jobs.get_job(conn, job_id)
        assert job["attempts"] == 2
        assert job["result"] == draft.model_dump()
        jobs.set_status(conn, job_id, "approved", result=draft)
        assert jobs.get_job(conn, job_id)["status"] == "approved"
        with pytest.raises(KeyError):
            jobs.set_status(conn, "missing", "failed")


@pytest.mark.integration
def test_concurrent_idempotency_keeps_one_job_and_original_payload(database):
    def create(text):
        with psycopg.connect(database) as conn:
            return jobs.create_job(conn, {"supplier_text": text}, "shared-key")

    with ThreadPoolExecutor(max_workers=4) as executor:
        ids = list(executor.map(create, ["first", "second", "third", "fourth"]))
    assert len(set(ids)) == 1
    with psycopg.connect(database) as conn:
        assert conn.execute("SELECT count(*) FROM jobs").fetchone()[0] == 1
        original = conn.execute("SELECT payload FROM jobs").fetchone()[0]
        assert jobs.create_job(conn, {"supplier_text": "changed"}, "shared-key") == ids[0]
        assert conn.execute("SELECT payload FROM jobs").fetchone()[0] == original
        assert jobs.create_job(conn, {}, None) != jobs.create_job(conn, {}, None)
