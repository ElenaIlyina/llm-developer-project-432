import json

import pytest
from temporalio import workflow
from temporalio.worker.workflow_sandbox import SandboxedWorkflowRunner

from app.temporal.workflows import RAGCardWorkflow

OPTIONS = {
    "max_attempts": 3,
    "context_max_chars": 8000,
    "top_k": 12,
    "model_timeout": 10,
    "confidence_threshold": 0.75,
}


@pytest.mark.asyncio
@pytest.mark.parametrize('protocol', ['per_field_v1', 'per_field_v2'])
async def test_critic_reason_reaches_regeneration_only_in_new_protocol(monkeypatch, protocol):
    instance = RAGCardWorkflow()
    feedbacks = []
    card = {'title': 'Card', 'description': 'Facts', 'confidence': 0.05, 'sources': []}
    reason = 'Unsupported claim: /characteristics/Цена: 190 differs from 2190'

    async def execute(name, *, args, **kwargs):
        if name == 'rag_retrieve_activity':
            return {'sources': [{'chunk_id': 'c1'}], 'citation_protocol': protocol}
        if name == 'rag_generate_activity':
            feedbacks.append(args[2])
            return json.dumps(card)
        if name == 'rag_validate_activity':
            return {'draft': card, 'errors': []}
        if name == 'rag_critique_activity':
            return json.dumps({'verdict': 'regenerate' if len(feedbacks) == 1 else 'approve',
                               'issues': [reason] if len(feedbacks) == 1 else []})
        if name == 'rag_review_activity':
            return ['No verified citation for /characteristics/Цена'] if len(feedbacks) == 1 else []

    async def wait(condition):
        assert instance.can_approve()
        instance.approve()

    monkeypatch.setattr(workflow, 'execute_activity', execute)
    monkeypatch.setattr(workflow, 'wait_condition', wait)
    await instance.run('job', ['doc'], 'hint', OPTIONS)
    assert len(feedbacks) == 2
    assert (reason in feedbacks[1]) == (protocol == 'per_field_v2')


@pytest.mark.asyncio
async def test_rag_workflow_sandbox():
    SandboxedWorkflowRunner().prepare_workflow(
        workflow._Definition.must_from_class(RAGCardWorkflow)
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("repeated", [False, True])
async def test_invented_reference_regenerates_then_validates_or_blocks_approval(
    monkeypatch, repeated
):
    instance = RAGCardWorkflow()
    states, generated, feedbacks = [], [], []
    card = {"title": "Card", "description": "Facts", "confidence": 0.5, "sources": []}

    async def execute(name, *, args, **kwargs):
        if name == "status_activity":
            states.append(args[1])
        elif name == "rag_retrieve_activity":
            return {"sources": [{"chunk_id": "c1"}], "text": "context"}
        elif name == "rag_generate_activity":
            generated.append(1)
            feedbacks.append(args[2])
            return json.dumps(card)
        elif name == "rag_validate_activity":
            errors = ["Unknown chunk_id: invented"] if len(generated) == 1 or repeated else []
            return {"draft": card, "errors": errors, "valid": not errors}
        elif name == "rag_critique_activity":
            return '{"verdict":"approve","issues":[]}'
        elif name == "rag_review_activity":
            return []

    async def wait(condition):
        assert not condition()
        assert instance.current_status() == "awaiting_approval"
        instance.approve()
        if repeated:
            assert not condition() and not instance.can_approve()
            instance.reject()
        else:
            assert condition() and instance.can_approve()

    monkeypatch.setattr(workflow, "execute_activity", execute)
    monkeypatch.setattr(workflow, "wait_condition", wait)
    await instance.run("job", ["doc"], "hint", OPTIONS)
    assert len(generated) == 2
    assert "Unknown chunk_id" in feedbacks[1][0]
    assert states[:3] == ["parsing", "indexing", "searching"]
    assert "regenerating" in states
    assert states[-1] == ("rejected" if repeated else "approved")


@pytest.mark.asyncio
async def test_empty_context_avoids_model_call_and_waits_for_manual_rejection(monkeypatch):
    instance = RAGCardWorkflow()
    names = []

    async def execute(name, *, args, **kwargs):
        names.append(name)
        if name == "rag_retrieve_activity":
            return {"sources": []}
        if name == "rag_no_evidence_activity":
            return '{"title":"No evidence"}'

    async def wait(condition):
        instance.reject()

    monkeypatch.setattr(workflow, "execute_activity", execute)
    monkeypatch.setattr(workflow, "wait_condition", wait)
    await instance.run("job", ["doc"], None, OPTIONS)
    assert "rag_generate_activity" not in names
    assert not instance.can_approve()


@pytest.mark.asyncio
@pytest.mark.parametrize("document_flagged", [True, False])
async def test_security_hold_cannot_be_approved(monkeypatch, document_flagged):
    instance = RAGCardWorkflow()
    names = []
    safe = '{"title":"Manual review required"}'

    async def execute(name, *, args, **kwargs):
        names.append(name)
        if name == "rag_screen_activity":
            return {
                "sources": [] if document_flagged else [{"chunk_id": "c1"}],
                "security_report": {"documents_for_review": ["doc"] if document_flagged else []},
            }
        if name == "rag_screened_generate_activity":
            return None
        if name == "rag_security_hold_activity":
            return safe

    async def wait(condition):
        instance.approve()
        assert not condition()
        instance.reject()

    monkeypatch.setattr(workflow, "execute_activity", execute)
    monkeypatch.setattr(workflow, "wait_condition", wait)
    result = await instance.run("job", ["doc"], None, {**OPTIONS, "screen_documents": True})
    assert result == safe
    assert ("rag_screened_generate_activity" in names) is not document_flagged
    assert "rag_validate_activity" not in names
    assert instance.current_status() == "rejected"
