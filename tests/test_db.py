from contextlib import contextmanager

import pytest

from app.core import db


def test_connection_is_returned_even_on_error(monkeypatch):
    events = []
    sentinel = object()

    class FakePool:
        @contextmanager
        def connection(self):
            events.append("borrow")
            try:
                yield sentinel
            finally:
                events.append("return")

    monkeypatch.setattr(db, "_pool", FakePool())
    with pytest.raises(ValueError), db.connection() as conn:
        assert conn is sentinel
        raise ValueError("operation failed")
    assert events == ["borrow", "return"]


def test_pool_has_explicit_lifecycle():
    db.close_pool()
    with pytest.raises(RuntimeError):
        db.pool()
    db.open_pool()
    first = db.pool()
    db.open_pool()
    assert db.pool() is first
    db.close_pool()
    assert first.closed
    db.open_pool()
    assert db.pool() is not first
    db.close_pool()
