"""One pool per process; borrow connections only for short operations."""
from contextlib import contextmanager
from contextvars import ContextVar

from psycopg_pool import ConnectionPool

from app.core.config import settings

_pool: ConnectionPool | None = None
_active_connection: ContextVar = ContextVar("active_database_connection", default=None)


def open_pool() -> None:
    global _pool
    if _pool is None:
        _pool = ConnectionPool(
            settings.database_url, min_size=0, max_size=5, open=True,
            timeout=2, kwargs={"connect_timeout": 2},
            check=ConnectionPool.check_connection,
        )


def pool() -> ConnectionPool:
    if _pool is None:
        raise RuntimeError("Database pool has not been started")
    return _pool


@contextmanager
def connection():
    """Nested repository operations participate in a caller-owned transaction."""
    active = _active_connection.get()
    if active is not None:
        yield active
        return
    if _pool is None:
        open_pool()
    with pool().connection() as conn:
        token = _active_connection.set(conn)
        try:
            yield conn
        finally:
            _active_connection.reset(token)


def close_pool() -> None:
    global _pool
    if _pool is not None:
        _pool.close()
        _pool = None
