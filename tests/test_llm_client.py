import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from openai import APIStatusError

from app.llm import client


@pytest.mark.parametrize("code,retry", [(400, False), (401, False), (404, False),
                                       (429, True), (500, True), (503, True)])
def test_error_policy(code, retry):
    error = APIStatusError.__new__(APIStatusError)
    error.status_code = code
    assert client._retryable(error) is retry


@pytest.mark.asyncio
async def test_outer_timeout_is_retried_with_bounded_budget(monkeypatch):
    run = AsyncMock(side_effect=TimeoutError("deadline"))
    sleep = AsyncMock()
    monkeypatch.setattr(client, "setup_llm", lambda: None)
    monkeypatch.setattr(client, "Runner", SimpleNamespace(run=run))
    monkeypatch.setattr(client.asyncio, "sleep", sleep)
    monkeypatch.setattr(client.settings, "llm_max_retries", 3)
    with pytest.raises(TimeoutError):
        await client.run_agent(SimpleNamespace(name="test"), "text")
    assert run.await_count == 3
    assert sleep.await_count == 2
    assert 1 <= sleep.call_args_list[0].args[0] <= 1.25
    assert 2 <= sleep.call_args_list[1].args[0] <= 2.5


@pytest.mark.asyncio
async def test_cancellation_is_never_retried(monkeypatch):
    run = AsyncMock(side_effect=asyncio.CancelledError())
    monkeypatch.setattr(client, "setup_llm", lambda: None)
    monkeypatch.setattr(client, "Runner", SimpleNamespace(run=run))
    with pytest.raises(asyncio.CancelledError):
        await client.run_agent(SimpleNamespace(name="test"), "text")
    assert run.await_count == 1


def test_sdk_does_not_add_hidden_retries(monkeypatch):
    options = {}
    def make_client(**kwargs):
        options.update(kwargs)
        return object()
    monkeypatch.setattr(client, "_client_ready", False)
    monkeypatch.setattr(client, "AsyncOpenAI", make_client)
    monkeypatch.setattr(client, "set_default_openai_client", lambda _: None)
    monkeypatch.setattr(client, "set_default_openai_api", lambda _: None)
    monkeypatch.setattr(client, "set_tracing_disabled", lambda _: None)
    client.setup_llm()
    assert options["max_retries"] == 0
