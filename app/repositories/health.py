from app.core.db import connection


def vector_ready() -> bool:
    with connection() as conn:
        return conn.execute(
            "SELECT EXISTS (SELECT 1 FROM pg_extension WHERE extname = 'vector')"
        ).fetchone()[0]
