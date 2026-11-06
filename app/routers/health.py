from fastapi import APIRouter
from fastapi.responses import JSONResponse
from psycopg import Error
from psycopg_pool import PoolTimeout

from app.repositories.health import vector_ready

router = APIRouter(tags=["health"])


@router.get("/health")
@router.get("/health/live")
def live():
    return {"status": "ok"}


@router.get("/ready")
@router.get("/health/ready")
def ready():
    try:
        active = vector_ready()
    except (Error, PoolTimeout):
        return JSONResponse(
            {"status": "not_ready", "database": "unavailable", "vector": False},
            status_code=503,
        )
    return JSONResponse(
        {"status": "ok" if active else "not_ready", "database": "ok", "vector": active},
        status_code=200 if active else 503,
    )
