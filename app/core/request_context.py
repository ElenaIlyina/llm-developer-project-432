"""Request identity shared by HTTP, worker logs and model auditing."""

from uuid import uuid4

from structlog.contextvars import get_contextvars


def request_id() -> str | None:
    return get_contextvars().get("request_id")


def new_request_id(value: str | None = None) -> str:
    # Limit untrusted headers to log-safe identifiers; never echo arbitrary text.
    if (
        value
        and len(value) <= 128
        and all(c.isascii() and (c.isalnum() or c in "-_.:") for c in value)
    ):
        return value
    return uuid4().hex
