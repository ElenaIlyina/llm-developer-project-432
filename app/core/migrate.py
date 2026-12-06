"""Transactional SQL migrations, serialized with a PostgreSQL advisory lock."""

from pathlib import Path

import psycopg

from app.core.config import settings

MIGRATIONS = Path(__file__).resolve().parents[2] / "db" / "migrations"


def migrate(database_url: str | None = None) -> list[str]:
    applied = []
    with psycopg.connect(database_url or settings.database_url) as conn:
        # Bootstrap and all pending versions commit atomically. Failed DDL rolls back.
        conn.execute("SELECT pg_advisory_xact_lock(4322026)")
        exists = conn.execute(
            "SELECT to_regclass(format('%I.schema_migrations', current_schema()))"
        ).fetchone()[0]
        versions = (
            {row[0] for row in conn.execute("SELECT version FROM schema_migrations")}
            if exists
            else set()
        )
        for path in sorted(MIGRATIONS.glob("*.sql")):
            if path.name in versions:
                continue
            conn.execute(path.read_text())
            conn.execute("INSERT INTO schema_migrations (version) VALUES (%s)", (path.name,))
            applied.append(path.name)
    return applied


def main() -> None:
    applied = migrate()
    for version in applied:
        print(f"Applied: {version}")
    if not applied:
        print("No new migrations")


if __name__ == "__main__":
    main()
