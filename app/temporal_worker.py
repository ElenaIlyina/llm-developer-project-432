"""Temporal worker. Blocking DB activities run in a dedicated thread pool."""

import asyncio
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta

from temporalio.client import Client
from temporalio.worker import Worker

from app.core.config import settings
from app.core.db import close_pool, open_pool
from app.core.logging import get_logger, setup_logging
from app.temporal.activities import (
    critique_activity,
    extract_activity,
    fail_document_activity,
    generate_activity,
    index_document_activity,
    parse_document_activity,
    rag_critique_activity,
    rag_generate_activity,
    rag_index_activity,
    rag_no_evidence_activity,
    rag_prepare_activity,
    rag_retrieve_activity,
    rag_review_activity,
    rag_screen_activity,
    rag_screened_critique_activity,
    rag_screened_generate_activity,
    rag_security_hold_activity,
    rag_validate_activity,
    status_activity,
)
from app.temporal.tracing import TraceInterceptor
from app.temporal.workflows import CardWorkflow, DocumentWorkflow, RAGCardWorkflow

log = get_logger(__name__)
ACTIVITIES = [
    extract_activity,
    generate_activity,
    critique_activity,
    status_activity,
    rag_prepare_activity,
    rag_index_activity,
    rag_retrieve_activity,
    rag_generate_activity,
    rag_validate_activity,
    rag_critique_activity,
    rag_review_activity,
    rag_screen_activity,
    rag_screened_critique_activity,
    rag_screened_generate_activity,
    rag_security_hold_activity,
    rag_no_evidence_activity,
    parse_document_activity,
    fail_document_activity,
    index_document_activity,
]
WORKFLOWS = [CardWorkflow, DocumentWorkflow, RAGCardWorkflow]


async def main():
    setup_logging()
    client = await Client.connect(settings.temporal_host)
    open_pool()
    try:
        with ThreadPoolExecutor(max_workers=5) as executor:
            worker = Worker(
                client,
                task_queue=settings.temporal_task_queue,
                workflows=WORKFLOWS,
                activities=ACTIVITIES,
                interceptors=[TraceInterceptor()],
                activity_executor=executor,
                max_concurrent_activities=5,
                graceful_shutdown_timeout=timedelta(seconds=10),
            )
            log.info("temporal_worker_started", task_queue=settings.temporal_task_queue)
            await worker.run()
    finally:
        close_pool()


if __name__ == "__main__":
    asyncio.run(main())
