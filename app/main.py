from contextlib import asynccontextmanager

from fastapi import FastAPI

from app.core.db import close_pool, open_pool
from app.core.logging import setup_logging
from app.routers import cards, health, jobs, workflows


@asynccontextmanager
async def lifespan(app: FastAPI):
    setup_logging()
    open_pool()
    try:
        yield
    finally:
        close_pool()


app = FastAPI(title="Product card generator", lifespan=lifespan)
for module in (health, cards, jobs, workflows):
    app.include_router(module.router)
