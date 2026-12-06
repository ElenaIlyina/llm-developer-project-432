"""One lazy Temporal client per API process and deterministic workflow identities."""

import asyncio
from datetime import timedelta

from temporalio.client import Client
from temporalio.common import WorkflowIDReusePolicy
from temporalio.exceptions import WorkflowAlreadyStartedError

from app.core.config import settings
from app.core.logging import get_logger
from app.core.request_context import request_id

_client: Client | None = None
_lock: asyncio.Lock | None = None


def reset_client() -> None:
    global _client, _lock
    _client = None
    _lock = None


async def connect() -> Client:
    global _client, _lock
    if _lock is None:
        _lock = asyncio.Lock()
    async with _lock:
        if _client is None:
            _client = await asyncio.wait_for(Client.connect(settings.temporal_host), timeout=10)
    return _client


def workflow_id(job_id: str) -> str:
    return f"card-{job_id}"


async def ensure_started(job: dict) -> str:
    wf_id = workflow_id(job["id"])
    if job["status"] != "pending":
        return wf_id
    get_logger(__name__).info("workflow_start_requested", workflow_id=wf_id, job_id=job["id"])
    client = await connect()
    # Allow the complete client retry budget inside a single LLM activity attempt.
    activity_timeout_s = (
        settings.llm_timeout_s * settings.llm_max_retries + 120
    ) * settings.llm_structured_max_attempts
    try:
        await client.start_workflow(
            "CardWorkflow",
            args=[
                job["id"],
                job["payload"]["supplier_text"],
                3,
                activity_timeout_s,
                settings.confidence_threshold,
            ],
            id=wf_id,
            memo={"request_id": request_id()} if request_id() else {},
            task_queue=settings.temporal_task_queue,
            id_reuse_policy=WorkflowIDReusePolicy.REJECT_DUPLICATE,
            rpc_timeout=timedelta(seconds=10),
        )
    except WorkflowAlreadyStartedError:
        pass  # Both running and completed executions must keep the original identity.
    return wf_id


async def ensure_document_started(document: dict) -> str:
    wf_id = f"document-{document['id']}"
    if document["status"] != "new":
        return wf_id
    get_logger(__name__).info("workflow_start_requested", workflow_id=wf_id, document_id=document["id"])
    client = await connect()
    try:
        await client.start_workflow(
            "DocumentWorkflow",
            args=[document["id"], settings.chunk_size, settings.chunk_overlap],
            id=wf_id,
            memo={"request_id": request_id()} if request_id() else {},
            task_queue=settings.temporal_task_queue,
            id_reuse_policy=WorkflowIDReusePolicy.REJECT_DUPLICATE,
            rpc_timeout=timedelta(seconds=10),
        )
    except WorkflowAlreadyStartedError:
        pass
    return wf_id


async def ensure_rag_started(job: dict) -> str:
    wf_id = f"rag-{job['id']}"
    if job["status"] != "pending":
        return wf_id
    get_logger(__name__).info("workflow_start_requested", workflow_id=wf_id, job_id=job["id"])
    client = await connect()
    options = {
        "screen_documents": True,
        "screen_timeout": max(900, (settings.llm_timeout_s * settings.llm_max_retries + 30) * 20),
        "context_max_chars": settings.rag_context_max_chars,
        "top_k": settings.rag_top_k,
        "max_attempts": settings.rag_max_attempts,
        "confidence_threshold": settings.confidence_threshold,
        "model_timeout": (settings.llm_timeout_s * settings.llm_max_retries + 120)
        * (settings.llm_structured_max_attempts + 2),
    }
    try:
        await client.start_workflow(
            "RAGCardWorkflow",
            args=[
                job["id"],
                job["payload"]["document_ids"],
                job["payload"].get("product_hint"),
                options,
            ],
            id=wf_id,
            memo={"request_id": request_id()} if request_id() else {},
            task_queue=settings.temporal_task_queue,
            id_reuse_policy=WorkflowIDReusePolicy.REJECT_DUPLICATE,
            rpc_timeout=timedelta(seconds=10),
        )
    except WorkflowAlreadyStartedError:
        pass
    return wf_id
