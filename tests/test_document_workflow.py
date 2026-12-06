import inspect

import pytest
from temporalio import activity, workflow
from temporalio.exceptions import ActivityError, RetryState
from temporalio.worker.workflow_sandbox import SandboxedWorkflowRunner

from app.temporal.activities import parse_document_activity
from app.temporal.workflows import DocumentWorkflow
from app.temporal_worker import ACTIVITIES, WORKFLOWS


@pytest.mark.asyncio
async def test_document_workflow_is_sandbox_safe_and_blocking_activity_is_registered_once():
    SandboxedWorkflowRunner().prepare_workflow(
        workflow._Definition.must_from_class(DocumentWorkflow)
    )
    names = [activity._Definition.must_from_callable(fn).name for fn in ACTIVITIES]
    assert len(names) == len(set(names))
    assert "parse_document_activity" in names
    assert "fail_document_activity" in names
    assert not inspect.iscoroutinefunction(parse_document_activity)
    assert DocumentWorkflow in WORKFLOWS


@pytest.mark.asyncio
async def test_document_workflow_runs_blocking_ingestion_with_retry_policy(monkeypatch):
    async def execute(name, *, args, **kwargs):
        assert name == "parse_document_activity"
        assert args == ["doc", 500, 60]
        assert kwargs["retry_policy"].maximum_attempts == 3
        return {"document_id": "doc", "status": "indexed"}

    monkeypatch.setattr(workflow, "execute_activity", execute)
    monkeypatch.setattr(workflow, "patched", lambda _: False)
    assert await DocumentWorkflow().run("doc", 500, 60) == {
        "document_id": "doc",
        "status": "indexed",
    }


@pytest.mark.asyncio
async def test_exhausted_activity_failure_persists_document_refusal(monkeypatch):
    calls = []
    error = ActivityError(
        "parse failed",
        scheduled_event_id=1,
        started_event_id=2,
        identity="worker",
        activity_type="parse_document_activity",
        activity_id="1",
        retry_state=RetryState.MAXIMUM_ATTEMPTS_REACHED,
    )

    async def execute(name, *, args, **kwargs):
        calls.append(name)
        if name == "parse_document_activity":
            raise error
        assert args[0] == "doc" and "failed" in args[1]

    monkeypatch.setattr(workflow, "execute_activity", execute)
    with pytest.raises(ActivityError):
        await DocumentWorkflow().run("doc")
    assert calls == ["parse_document_activity", "fail_document_activity"]


@pytest.mark.asyncio
async def test_new_document_workflow_indexes_embeddings_after_parsing(monkeypatch):
    calls = []

    async def execute(name, *, args, **kwargs):
        calls.append(name)
        if name == "parse_document_activity":
            return {"document_id": "doc", "status": "indexed"}
        assert name == "index_document_activity" and args == ["doc"]
        return {"embedded_chunks": 3, "embedding_status": "ready"}

    monkeypatch.setattr(workflow, "execute_activity", execute)
    monkeypatch.setattr(workflow, "patched", lambda _: True)
    result = await DocumentWorkflow().run("doc")
    assert calls == ["parse_document_activity", "index_document_activity"]
    assert result["embedding_status"] == "ready"
