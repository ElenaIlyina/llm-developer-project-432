from contextlib import asynccontextmanager

from fastapi import FastAPI
from structlog.contextvars import bind_contextvars, reset_contextvars

from app.core.db import close_pool, open_pool
from app.core.logging import get_logger, setup_logging
from app.core.request_context import new_request_id
from app.routers import cards, documents, generate, health, jobs, search, workflows
from app.temporal.client import reset_client


@asynccontextmanager
async def lifespan(app: FastAPI):
    setup_logging()
    reset_client()
    open_pool()
    try:
        yield
    finally:
        close_pool()
        reset_client()


app = FastAPI(title="Product card generator", lifespan=lifespan)
for module in (health, cards, jobs, workflows, documents, search, generate):
    app.include_router(module.router)


@app.middleware("http")
async def bind_request_id(request, call_next):
    current = new_request_id(request.headers.get("X-Request-ID"))
    tokens = bind_contextvars(request_id=current)
    try:
        response = await call_next(request)
        response.headers["X-Request-ID"] = current
        get_logger(__name__).info("http_request_finished", method=request.method,
                                  path=getattr(request.scope.get("route"), "path", "unmatched"),
                                  status=response.status_code)
        return response
    finally:
        reset_contextvars(**tokens)
