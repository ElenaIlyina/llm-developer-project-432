"""Optional real Temporal test: fake LLM stages, real durable history and worker replacement."""
import asyncio
import os
import uuid

import pytest
from temporalio import activity
from temporalio.client import Client
from temporalio.worker import Worker

from app.temporal.workflows import CardWorkflow


@pytest.mark.temporal
@pytest.mark.asyncio
async def test_worker_replacement_preserves_completed_steps_and_human_wait():
    host = os.getenv("TEMPORAL_TEST_HOST")
    if not host:
        pytest.skip("Set TEMPORAL_TEST_HOST to a running local Temporal dev server")
    client = await Client.connect(host)
    queue = "restart-test-" + uuid.uuid4().hex
    generated = asyncio.Event()
    calls = {"extract": 0, "generate": 0}
    states = []

    @activity.defn(name="extract_activity")
    async def extract(text: str) -> str:
        calls["extract"] += 1
        return "{}"

    @activity.defn(name="generate_activity")
    async def generate(facts: str, feedback: str | None) -> str:
        calls["generate"] += 1
        generated.set()
        if calls["generate"] == 1:
            await asyncio.sleep(3600)
        return '{"title":"draft"}'

    @activity.defn(name="critique_activity")
    async def critique(facts: str, draft: str) -> str:
        return '{"verdict":"approve","issues":[]}'

    @activity.defn(name="status_activity")
    async def status(job: str, state: str, attempts: int, draft: str | None, error: str | None):
        states.append(state)

    def worker():
        return Worker(
            client, task_queue=queue, workflows=[CardWorkflow],
            activities=[extract, generate, critique, status],
        )

    handle = None
    try:
        async with worker():
            handle = await client.start_workflow(
                CardWorkflow.run, args=["job", "text", 3, 2.0],
                id=queue, task_queue=queue,
            )
            await asyncio.wait_for(generated.wait(), timeout=15)
        # The first worker stopped while generation was unconfirmed.
        async with worker():
            async def wait_for_approval():
                while await handle.query("current_status") != "awaiting_approval":
                    await asyncio.sleep(0.1)
            await asyncio.wait_for(wait_for_approval(), timeout=30)
        # Restart again during the durable human wait; completed model steps stay completed.
        async with worker():
            assert await handle.query("current_status") == "awaiting_approval"
            await handle.signal("approve")
            assert await asyncio.wait_for(handle.result(), timeout=15) == '{"title":"draft"}'
        assert calls["extract"] == 1
        assert calls["generate"] == 2
        assert states[-1] == "approved"
    finally:
        if handle is not None:
            try:
                await handle.terminate(reason="test cleanup")
            except Exception:
                pass
