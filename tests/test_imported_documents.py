import os
from uuid import uuid4

import psycopg
import pytest
from psycopg import sql
from psycopg.conninfo import make_conninfo

from app.core.migrate import migrate


@pytest.mark.integration
def test_imported_documents_and_chunk_aliases_preserve_constraints():
    url = os.getenv("TEST_DATABASE_URL")
    if not url:
        pytest.skip("Set TEST_DATABASE_URL to a dedicated PostgreSQL instance")
    schema = "import_" + uuid4().hex
    with psycopg.connect(url, autocommit=True) as admin:
        admin.execute(sql.SQL("CREATE SCHEMA {}").format(sql.Identifier(schema)))
        try:
            scoped = make_conninfo(url, options=f"-csearch_path={schema},public")
            migrate(scoped)
            with psycopg.connect(scoped) as conn:
                conn.execute("""INSERT INTO documents(id, filename, content_hash, kind, status)
                                VALUES ('imported', 'external.pdf', 'hash', 'pdf', 'indexed')""")
                assert conn.execute("SELECT sha256,format,job_id FROM documents").fetchone() == (
                    "hash", "pdf", None)
                conn.execute("""INSERT INTO chunks(id,doc_id,ordinal,text,metadata)
                                VALUES ('chunk','imported',0,'Source text','{"page":2}')""")
                assert conn.execute("SELECT document_id,page FROM chunks").fetchone() == (
                    "imported", 2)
                with pytest.raises(psycopg.Error), conn.transaction():
                    conn.execute("""INSERT INTO documents(id,filename,sha256,content_hash,format,status)
                                    VALUES ('bad','x.pdf','first','second','pdf','indexed')""")
                with pytest.raises(psycopg.Error), conn.transaction():
                    conn.execute("""INSERT INTO documents(id,filename,sha256,format,status)
                                    VALUES ('upload','x.pdf','unique','pdf','new')""")
        finally:
            admin.execute(sql.SQL("DROP SCHEMA {} CASCADE").format(sql.Identifier(schema)))
