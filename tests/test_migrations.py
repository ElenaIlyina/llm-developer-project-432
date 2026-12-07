import os
import uuid

import psycopg
import pytest
from psycopg import sql
from psycopg.conninfo import make_conninfo

from app.core import migrate


@pytest.mark.integration
def test_real_migrations_are_idempotent_and_atomic(tmp_path, monkeypatch):
    url = os.getenv("TEST_DATABASE_URL")
    if not url:
        pytest.skip("Set TEST_DATABASE_URL to a dedicated pgvector test database")
    schema = "test_" + uuid.uuid4().hex
    with psycopg.connect(url, autocommit=True) as admin:
        admin.execute(sql.SQL("CREATE SCHEMA {} ").format(sql.Identifier(schema)))
        scoped_url = make_conninfo(url, options=f"-csearch_path={schema},public")
        try:
            assert migrate.migrate(scoped_url) == [
                "001_vector.sql",
                "002_jobs.sql",
                "003_documents_chunks.sql",
                "004_retrieval.sql",
                "005_rag_jobs.sql",
                "006_model_calls.sql",
                "007_request_id.sql",
                "008_imported_document_contract.sql",
            ]
            assert migrate.migrate(scoped_url) == []
            with psycopg.connect(scoped_url) as conn:
                assert conn.execute(
                    "SELECT EXISTS (SELECT 1 FROM pg_extension WHERE extname='vector')"
                ).fetchone()[0]
                assert conn.execute("SELECT count(*) FROM schema_migrations").fetchone()[0] == 8
            (tmp_path / "006_invalid.sql").write_text(
                "CREATE TABLE must_rollback (id integer); SELECT 1 / 0;"
            )
            monkeypatch.setattr(migrate, "MIGRATIONS", tmp_path)
            with pytest.raises(psycopg.errors.DivisionByZero):
                migrate.migrate(scoped_url)
            with psycopg.connect(scoped_url) as conn:
                assert conn.execute("SELECT to_regclass('must_rollback')").fetchone()[0] is None
                assert conn.execute("SELECT count(*) FROM schema_migrations").fetchone()[0] == 8
        finally:
            admin.execute(sql.SQL("DROP SCHEMA {} CASCADE").format(sql.Identifier(schema)))
