import json

import pytest
from psycopg import OperationalError
from psycopg_pool import PoolTimeout

from app.core import db
from app.main import app, lifespan
from app.routers import health


def test_readiness_confirms_vector(monkeypatch):
    monkeypatch.setattr(health, "vector_ready", lambda: True)
    response = health.ready()
    assert response.status_code == 200
    assert json.loads(response.body) == {"status": "ok", "database": "ok", "vector": True}


@pytest.mark.parametrize("failure", [False, OperationalError("offline"), PoolTimeout("busy")])
def test_liveness_survives_failed_readiness(monkeypatch, failure):
    def check():
        if isinstance(failure, Exception):
            raise failure
        return failure

    monkeypatch.setattr(health, "vector_ready", check)
    response = health.ready()
    assert response.status_code == 503
    assert json.loads(response.body)["vector"] is False
    assert health.live() == {"status": "ok"}


@pytest.mark.asyncio
async def test_application_lifespan_closes_pool():
    async with lifespan(app):
        resource = db.pool()
        assert not resource.closed
    assert resource.closed


def test_health_routes_are_registered():
    paths = set(app.openapi()["paths"])
    assert {"/health", "/health/live", "/health/ready", "/ready"} <= paths
