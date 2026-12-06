"""Propagate durable workflow metadata into activity headers and scoped logs."""

from temporalio import activity, workflow
from temporalio.converter import JSONPlainPayloadConverter
from temporalio.worker import (
    ActivityInboundInterceptor,
    Interceptor,
    WorkflowInboundInterceptor,
    WorkflowOutboundInterceptor,
)

with workflow.unsafe.imports_passed_through():
    from structlog.contextvars import bound_contextvars

    from app.core.logging import get_logger
    from app.llm.client import model_job_id

HEADER = "request_id"


class TraceOutbound(WorkflowOutboundInterceptor):
    def start_activity(self, input):
        current = workflow.memo().get(HEADER)
        if current:
            input.headers = {
                **input.headers,
                HEADER: JSONPlainPayloadConverter().to_payload(current),
            }
        return self.next.start_activity(input)


class TraceWorkflow(WorkflowInboundInterceptor):
    def init(self, outbound):
        self.next.init(TraceOutbound(outbound))


class TraceActivity(ActivityInboundInterceptor):
    async def execute_activity(self, input):
        info = activity.info()
        identity = info.workflow_id or ""
        identifiers = {"workflow_id": identity, "activity": info.activity_type}
        job_id = None
        for prefix in ("rag-", "card-", "document-"):
            if identity.startswith(prefix):
                key = "document_id" if prefix == "document-" else "job_id"
                identifiers[key] = identity[len(prefix) :]
                if key == "job_id":
                    job_id = identifiers[key]
                break
        if HEADER in input.headers:
            identifiers[HEADER] = JSONPlainPayloadConverter().from_payload(input.headers[HEADER])
        token = model_job_id.set(job_id)
        try:
            with bound_contextvars(**identifiers):
                log = get_logger(__name__)
                log.info("activity_started")
                try:
                    result = await self.next.execute_activity(input)
                except Exception as exc:
                    log.warning("activity_failed", error=type(exc).__name__)
                    raise
                log.info("activity_finished")
                return result
        finally:
            model_job_id.reset(token)


class TraceInterceptor(Interceptor):
    def workflow_interceptor_class(self, input):
        return TraceWorkflow

    def intercept_activity(self, next):
        return TraceActivity(next)
