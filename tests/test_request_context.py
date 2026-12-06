import asyncio
import os
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from unittest.mock import AsyncMock
from uuid import uuid4

import httpx
import pytest
from structlog.contextvars import bound_contextvars, get_contextvars
from temporalio import activity, workflow
from temporalio.client import Client
from temporalio.worker import Worker

from app.core.request_context import new_request_id
from app.llm import client as llm
from app.main import app
from app.repositories import llm_calls
from app.temporal.tracing import TraceInterceptor


@pytest.mark.asyncio
async def test_parallel_http_requests_have_distinct_scoped_identity():
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as api:

        async def get(value):
            response = await api.get("/health/live", headers={"X-Request-ID": value})
            assert response.status_code == 200
            return response.headers["X-Request-ID"]

        assert await asyncio.gather(get("request-one"), get("request-two")) == [
            "request-one",
            "request-two",
        ]
        generated = await api.get("/health/live")
        assert len(generated.headers["X-Request-ID"]) == 32
    assert "request_id" not in get_contextvars()


def test_untrusted_header_is_replaced_with_log_safe_identifier():
    assert new_request_id("manual:step-8") == "manual:step-8"
    assert len(new_request_id("x\nsecret")) == 32
    assert len(new_request_id("x" * 129)) == 32


@pytest.mark.asyncio
async def test_model_audit_receives_request_id_and_job_id(monkeypatch):
    calls = []
    result = SimpleNamespace(
        final_output="ok",
        context_wrapper=SimpleNamespace(usage=SimpleNamespace(input_tokens=12, output_tokens=3)),
    )
    monkeypatch.setattr(llm, "setup_llm", lambda: None)
    monkeypatch.setattr(llm.Runner, "run", AsyncMock(return_value=result))
    monkeypatch.setattr(llm_calls, "record_call", lambda *a, **kw: calls.append((a, kw)))
    token = llm.model_job_id.set("job-identity")
    try:
        with bound_contextvars(request_id="request-identity"):
            assert await llm.run_agent(SimpleNamespace(name="test", model="test"), "data") == "ok"
    finally:
        llm.model_job_id.reset(token)
    assert calls[0][0][0] == "job-identity"
    assert calls[0][1]["request_id"] == "request-identity"


@activity.defn
async def trace_async_probe():
    return {"log": get_contextvars(), "model_job": llm.model_job_id.get()}


@activity.defn
def trace_sync_probe():
    return {"log": get_contextvars(), "model_job": llm.model_job_id.get()}


@workflow.defn(sandboxed=False)
class TraceProbe:
    @workflow.run
    async def run(self):
        from datetime import timedelta

        return [
            await workflow.execute_activity(name, start_to_close_timeout=timedelta(seconds=10))
            for name in ("trace_async_probe", "trace_sync_probe")
        ]


@pytest.mark.temporal
@pytest.mark.asyncio
async def test_real_temporal_propagates_identity_to_async_and_threaded_activities():
    host = os.getenv("TEMPORAL_TEST_HOST")
    if not host:
        pytest.skip("Set TEMPORAL_TEST_HOST to an isolated Temporal server")
    temporal = await Client.connect(host)
    identity = uuid4().hex
    with ThreadPoolExecutor(2) as executor:
        async with Worker(
            temporal,
            task_queue=identity,
            workflows=[TraceProbe],
            activities=[trace_async_probe, trace_sync_probe],
            interceptors=[TraceInterceptor()],
            activity_executor=executor,
        ):
            results = await temporal.execute_workflow(
                TraceProbe.run,
                id="rag-" + identity,
                task_queue=identity,
                memo={"request_id": "trace-test"},
            )
    for result in results:
        assert result["log"]["request_id"] == "trace-test"
        assert result["log"]["job_id"] == identity
        assert result["model_job"] == identity
    assert llm.model_job_id.get() is None
    assert "request_id" not in get_contextvars()
