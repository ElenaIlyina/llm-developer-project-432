import json

import pytest
from temporalio import workflow
from temporalio.exceptions import ActivityError, RetryState
from temporalio.worker.workflow_sandbox import SandboxedWorkflowRunner

from app.temporal.workflows import CardWorkflow


@pytest.mark.asyncio
async def test_workflow_imports_are_sandbox_safe():
    SandboxedWorkflowRunner().prepare_workflow(workflow._Definition.must_from_class(CardWorkflow))


@pytest.mark.asyncio
@pytest.mark.parametrize("decision,final", [("approve", "approved"), ("reject", "rejected")])
async def test_workflow_regenerates_and_waits_for_human(monkeypatch, decision, final):
    instance = CardWorkflow()
    statuses, calls, feedback = [], [], []
    reports = iter([
        {"verdict": "regenerate", "issues": ["shorten title"]},
        {"verdict": "approve", "issues": []},
    ])

    async def execute(name, *, args, **kwargs):
        if name == "status_activity":
            statuses.append((args[1], args[2]))
            return None
        calls.append(name)
        assert kwargs["retry_policy"].maximum_attempts == 3
        if name == "generate_activity":
            feedback.append(json.loads(args[1]))
            return '{"title":"draft"}'
        if name == "critique_activity":
            return json.dumps(next(reports))
        return '{"product_name":"blender"}'

    async def wait(condition):
        assert not condition()
        assert instance.current_status() == "awaiting_approval"
        getattr(instance, decision)()
        # First decision wins when conflicting signals arrive.
        getattr(instance, "reject" if decision == "approve" else "approve")()
        assert condition()

    monkeypatch.setattr(workflow, "execute_activity", execute)
    monkeypatch.setattr(workflow, "wait_condition", wait)
    await instance.run("job", "text")
    assert calls.count("extract_activity") == 1
    assert calls.count("generate_activity") == 2
    assert feedback == [[], ["shorten title"]]
    assert statuses[-2:] == [("awaiting_approval", 2), (final, 2)]
    assert instance.current_status() == final


@pytest.mark.asyncio
async def test_workflow_exhausts_budget_without_waiting_for_approval(monkeypatch):
    instance = CardWorkflow()
    statuses, generated = [], []

    async def execute(name, *, args, **kwargs):
        if name == "status_activity":
            statuses.append(args)
        elif name == "generate_activity":
            generated.append(1)
            return "{}"
        elif name == "critique_activity":
            return '{"verdict":"regenerate","issues":["missing facts"]}'
        else:
            return "{}"

    async def must_not_wait(condition):
        pytest.fail("rejected drafts must not wait for human approval")

    monkeypatch.setattr(workflow, "execute_activity", execute)
    monkeypatch.setattr(workflow, "wait_condition", must_not_wait)
    await instance.run("job", "text")
    assert len(generated) == 3
    assert statuses[-1][1:3] == ["rejected", 3]


@pytest.mark.asyncio
async def test_activity_failure_is_persisted(monkeypatch):
    instance = CardWorkflow()
    statuses = []
    error = ActivityError(
        "extraction failed", scheduled_event_id=1, started_event_id=2,
        identity="worker", activity_type="extract_activity", activity_id="1",
        retry_state=RetryState.MAXIMUM_ATTEMPTS_REACHED,
    )

    async def execute(name, *, args, **kwargs):
        if name == "status_activity":
            statuses.append(args[1])
        else:
            raise error

    monkeypatch.setattr(workflow, "execute_activity", execute)
    with pytest.raises(ActivityError):
        await instance.run("job", "text")
    assert statuses == ["extracting", "failed"]


def test_early_decision_is_not_applied_to_future_draft():
    instance = CardWorkflow()
    instance.approve()
    assert instance._decision is None


@pytest.mark.asyncio
async def test_low_confidence_waits_for_human_even_when_critic_requests_changes(monkeypatch):
    instance = CardWorkflow()
    states = []
    calls = []

    async def execute(name, *, args, **kwargs):
        calls.append(name)
        if name == "status_activity":
            states.append(args[1])
        elif name == "generate_activity":
            return '{"title":"draft","confidence":0.2,"missing_fields":["Цвет"]}'
        elif name == "critique_activity":
            return '{"verdict":"regenerate","issues":["Неполные данные"]}'
        else:
            return "{}"

    async def wait(condition):
        assert states[-1] == "awaiting_approval"
        assert not condition()
        instance.reject()

    monkeypatch.setattr(workflow, "execute_activity", execute)
    monkeypatch.setattr(workflow, "wait_condition", wait)
    await instance.run("job", "Товар", confidence_threshold=0.75)
    assert calls.count("generate_activity") == 1
    assert states[-2:] == ["awaiting_approval", "rejected"]
