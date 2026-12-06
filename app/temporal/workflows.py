"""Durable orchestration: model stages and status writes have separate histories."""

import json
from datetime import timedelta

from temporalio import workflow
from temporalio.common import RetryPolicy
from temporalio.exceptions import ActivityError, ApplicationError

MODEL_RETRY = RetryPolicy(
    initial_interval=timedelta(seconds=2),
    backoff_coefficient=2.0,
    maximum_interval=timedelta(seconds=10),
    maximum_attempts=3,
    non_retryable_error_types=["PermanentLLMError", "InvalidModelOutput", "ValidationError"],
)
STATUS_RETRY = RetryPolicy(
    initial_interval=timedelta(seconds=1),
    maximum_interval=timedelta(seconds=30),
    # Keep trying after a DB outage: status must eventually agree with workflow history.
    maximum_attempts=0,
    non_retryable_error_types=["ValidationError"],
)


@workflow.defn
class CardWorkflow:
    def __init__(self) -> None:
        self._status = "pending"
        self._decision: str | None = None
        self._attempts = 0

    async def _set_status(
        self,
        job_id: str,
        state: str,
        draft_json: str | None = None,
        error: str | None = None,
    ) -> None:
        self._status = state
        await workflow.execute_activity(
            "status_activity",
            args=[job_id, state, self._attempts, draft_json, error],
            start_to_close_timeout=timedelta(seconds=10),
            retry_policy=STATUS_RETRY,
        )

    async def _model(self, name: str, args: list, timeout_s: float) -> str:
        return await workflow.execute_activity(
            name,
            args=args,
            result_type=str,
            start_to_close_timeout=timedelta(seconds=timeout_s),
            retry_policy=MODEL_RETRY,
        )

    @workflow.run
    async def run(
        self,
        job_id: str,
        supplier_text: str,
        max_attempts: int = 3,
        activity_timeout_s: float = 480,
        confidence_threshold: float | None = None,
    ) -> str:
        if not 1 <= max_attempts <= 3 or activity_timeout_s <= 0:
            raise ApplicationError("Invalid workflow arguments", non_retryable=True)
        if confidence_threshold is not None and not 0 < confidence_threshold <= 1:
            raise ApplicationError("Invalid confidence threshold", non_retryable=True)
        draft_json = None
        try:
            await self._set_status(job_id, "extracting")
            facts_json = await self._model("extract_activity", [supplier_text], activity_timeout_s)
            feedback: list[str] = []
            for attempt in range(1, max_attempts + 1):
                self._attempts = attempt
                await self._set_status(job_id, "generating")
                draft_json = await self._model(
                    "generate_activity",
                    [facts_json, json.dumps(feedback, ensure_ascii=False)],
                    activity_timeout_s,
                )
                await self._set_status(job_id, "critiquing")
                report = json.loads(
                    await self._model(
                        "critique_activity",
                        [facts_json, draft_json],
                        activity_timeout_s,
                    )
                )
                low_confidence = (
                    confidence_threshold is not None
                    and json.loads(draft_json).get("confidence", 0.0) < confidence_threshold
                )
                if report["verdict"] == "approve" or low_confidence:
                    break
                feedback = report["issues"]
                if attempt == max_attempts:
                    await self._set_status(
                        job_id,
                        "rejected",
                        draft_json,
                        "Critic rejected all generation attempts",
                    )
                    return draft_json
                await self._set_status(job_id, "regenerating")

            await self._set_status(job_id, "awaiting_approval", draft_json)
            # A durable wait occupies neither an activity slot nor a DB connection.
            await workflow.wait_condition(lambda: self._decision is not None)
            final = "approved" if self._decision == "approve" else "rejected"
            await self._set_status(job_id, final, draft_json)
            return draft_json
        except ActivityError:
            await self._set_status(
                job_id, "failed", draft_json, "Activity failed; see Temporal history"
            )
            raise

    @workflow.signal
    def approve(self) -> None:
        if self._status == "awaiting_approval" and self._decision is None:
            self._decision = "approve"

    @workflow.signal
    def reject(self) -> None:
        if self._status == "awaiting_approval" and self._decision is None:
            self._decision = "reject"

    @workflow.query
    def current_status(self) -> str:
        return self._status


@workflow.defn
class DocumentWorkflow:
    @workflow.run
    async def run(self, document_id: str, chunk_size: int = 800, chunk_overlap: int = 120) -> dict:
        try:
            result = await workflow.execute_activity(
                "parse_document_activity",
                args=[document_id, chunk_size, chunk_overlap],
                result_type=dict,
                start_to_close_timeout=timedelta(minutes=5),
                retry_policy=RetryPolicy(
                    initial_interval=timedelta(seconds=2),
                    maximum_attempts=3,
                    non_retryable_error_types=["ValueError", "KeyError"],
                ),
            )
            if result["status"] == "indexed" and workflow.patched("document-embeddings-v1"):
                embedding = await workflow.execute_activity(
                    "index_document_activity",
                    args=[document_id],
                    result_type=dict,
                    start_to_close_timeout=timedelta(minutes=15),
                    retry_policy=RetryPolicy(
                        initial_interval=timedelta(seconds=2), maximum_attempts=3
                    ),
                )
                result = {**result, **embedding}
            return result

        except ActivityError:
            await workflow.execute_activity(
                "fail_document_activity",
                args=[document_id, "Document processing failed; see Temporal history"],
                start_to_close_timeout=timedelta(seconds=10),
                retry_policy=STATUS_RETRY,
            )
            raise


@workflow.defn
class RAGCardWorkflow:
    """Separate workflow type preserves existing card/document histories."""

    def __init__(self) -> None:
        self._status = "pending"
        self._decision = None
        self._attempts = 0
        self._citations_valid = False

    async def _status_write(self, job_id, state, draft=None, error=None):
        self._status = state
        await workflow.execute_activity(
            "status_activity",
            args=[job_id, state, self._attempts, draft, error],
            start_to_close_timeout=timedelta(seconds=10),
            retry_policy=STATUS_RETRY,
        )

    async def _call(self, name, args, seconds=900):
        return await workflow.execute_activity(
            name,
            args=args,
            start_to_close_timeout=timedelta(seconds=seconds),
            retry_policy=MODEL_RETRY,
        )

    async def _manual(self, job_id, draft, error=None):
        await self._status_write(job_id, "awaiting_approval", draft, error)
        await workflow.wait_condition(lambda: self._decision is not None)
        final = "approved" if self._decision == "approve" else "rejected"
        await self._status_write(job_id, final, draft)
        return draft

    async def _security_hold(self, job_id, reason):
        draft = await self._call("rag_security_hold_activity", [job_id, reason])
        return await self._manual(job_id, draft, reason)

    @workflow.run
    async def run(
        self, job_id: str, document_ids: list[str], hint: str | None, options: dict
    ) -> str:
        budget = options["max_attempts"]
        if not 1 <= budget <= 3:
            raise ApplicationError("Invalid generation budget", non_retryable=True)
        draft, citation_failures = None, 0
        screened = options.get("screen_documents", False)
        try:
            await self._status_write(job_id, "parsing")
            await self._call("rag_prepare_activity", [document_ids])
            await self._status_write(job_id, "indexing")
            await self._call("rag_index_activity", [document_ids])
            await self._status_write(job_id, "searching")
            context = await self._call(
                "rag_screen_activity" if screened else "rag_retrieve_activity",
                [
                    job_id,
                    document_ids,
                    hint,
                    options["context_max_chars"],
                    options["top_k"],
                ],
                options.get("screen_timeout", 900),
            )
            if screened and context["security_report"]["documents_for_review"]:
                return await self._security_hold(job_id, "Selected document requires security review")
            if not context["sources"]:
                draft = await self._call("rag_no_evidence_activity", [job_id, None if screened else hint])
                return await self._manual(
                    job_id, draft, "No relevant evidence; approval is blocked"
                )
            feedback = []
            for attempt in range(1, budget + 1):
                self._attempts = attempt
                self._citations_valid = False
                await self._status_write(job_id, "generating")
                if screened:
                    draft = await self._call(
                        "rag_screened_generate_activity", [job_id, context, feedback],
                        options["model_timeout"],
                    )
                    if draft is None:
                        return await self._security_hold(job_id, "Output filter blocked generation")
                else:
                    draft = await self._call(
                        "rag_generate_activity", [context, hint, feedback], options["model_timeout"]
                    )
                await self._status_write(job_id, "validating", draft)
                check = await self._call("rag_validate_activity", [job_id, context, draft])
                draft = json.dumps(check["draft"], ensure_ascii=False)
                errors = check["errors"]
                report = None
                if not errors:
                    await self._status_write(job_id, "critiquing", draft)
                    if screened:
                        report_json = await self._call(
                            "rag_screened_critique_activity", [job_id, context, draft],
                            options["model_timeout"],
                        )
                        if report_json is None:
                            return await self._security_hold(job_id, "Output filter blocked critique")
                    else:
                        report_json = await self._call(
                            "rag_critique_activity", [context, hint, draft], options["model_timeout"]
                        )
                    report = json.loads(report_json)
                    errors = await self._call(
                        "rag_review_activity", [job_id, context, draft, report_json]
                    )
                    if errors and context.get("citation_protocol") == "per_field_v2":
                        errors = [*errors, *report["issues"]]
                if errors:
                    citation_failures += 1
                    if citation_failures >= 2 or attempt == budget:
                        return await self._manual(job_id, draft, "; ".join(errors))
                    feedback = errors
                else:
                    self._citations_valid = True
                    if (
                        report["verdict"] == "approve"
                        or json.loads(draft)["confidence"] < options["confidence_threshold"]
                    ):
                        return await self._manual(job_id, draft)
                    feedback = report["issues"]
                    if attempt == budget:
                        return await self._manual(job_id, draft, "; ".join(feedback))
                await self._status_write(job_id, "regenerating", draft, "; ".join(feedback))
            raise AssertionError("unreachable")
        except ActivityError:
            await self._status_write(
                job_id, "failed", draft, "RAG activity failed; see Temporal history"
            )
            raise

    @workflow.query
    def current_status(self) -> str:
        return self._status

    @workflow.query
    def can_approve(self) -> bool:
        return self._citations_valid

    @workflow.signal
    def approve(self) -> None:
        if self._status == "awaiting_approval" and self._citations_valid and self._decision is None:
            self._decision = "approve"

    @workflow.signal
    def reject(self) -> None:
        if self._status == "awaiting_approval" and self._decision is None:
            self._decision = "reject"
