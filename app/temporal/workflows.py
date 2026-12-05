from datetime import timedelta

from temporalio import workflow
from temporalio.common import RetryPolicy
from temporalio.exceptions import ActivityError, ApplicationError

with workflow.unsafe.imports_passed_through():
    from app.agents.prompts import grounded_facts
    from app.services.generation_context import GenerationContext, cited_sources_text
    from app.services.pipeline import ReviewResult
    from app.services.security import (
        ContextSecurityResult,
        OutputSecurityResult,
        TextSecurityResult,
        merge_security_reports,
    )
    from app.services.source_resolution import SourceResolution, card_for_model_review
    from app.temporal import activities


@workflow.defn
class DocumentProcessingWorkflow:
    @workflow.run
    async def run(self, document_id: str) -> str:
        retry = RetryPolicy(
            maximum_attempts=3,
            initial_interval=timedelta(seconds=1),
            maximum_interval=timedelta(seconds=10),
            non_retryable_error_types=["DocumentProcessingError"],
        )
        await workflow.execute_activity(
            activities.update_document_status,
            args=[document_id, "parsing"],
            start_to_close_timeout=timedelta(seconds=30),
            retry_policy=retry,
        )
        try:
            await workflow.execute_activity(
                activities.process_document,
                document_id,
                start_to_close_timeout=timedelta(minutes=5),
                retry_policy=retry,
            )
            await workflow.execute_activity(
                activities.index_document,
                document_id,
                start_to_close_timeout=timedelta(minutes=30),
                retry_policy=retry,
            )
            await workflow.execute_activity(
                activities.update_document_status,
                args=[document_id, "indexed"],
                start_to_close_timeout=timedelta(seconds=30),
                retry_policy=retry,
            )
            return "indexed"
        except ActivityError as error:
            reason = "Document processing failed"
            cause = error.cause
            if (
                isinstance(cause, ApplicationError)
                and cause.type == "DocumentProcessingError"
            ):
                reason = cause.message
            await workflow.execute_activity(
                activities.update_document_status,
                args=[document_id, "failed", reason],
                start_to_close_timeout=timedelta(seconds=30),
                retry_policy=RetryPolicy(maximum_attempts=3),
            )
            return "failed"


@workflow.defn
class CardGenerationWorkflow:
    def __init__(self) -> None:
        self._state = "pending"
        self._decision: str | None = None

    @workflow.run
    async def run(
        self,
        job_id: str,
        text: str,
        document_ids: list[str] | None = None,
        hint: str | None = None,
        request_id: str | None = None,
    ) -> str:
        try:
            if document_ids:
                return await self._run_grounded(job_id, document_ids, hint, request_id)
            return await self._run(job_id, text, request_id)
        except Exception as error:
            self._state = "failed"
            reason = "Generation failed"
            if isinstance(error, ActivityError):
                cause = error.cause
                if (
                    isinstance(cause, ApplicationError)
                    and cause.type == "DocumentProcessingError"
                ):
                    reason = cause.message
            await workflow.execute_activity(
                activities.update_job_status,
                args=[
                    job_id,
                    "failed",
                    None,
                    None,
                    reason,
                    None,
                    request_id,
                ],
                start_to_close_timeout=timedelta(seconds=30),
                retry_policy=RetryPolicy(maximum_attempts=3),
            )
            raise

    async def _run(self, job_id: str, text: str, request_id: str | None = None) -> str:
        retry = RetryPolicy(
            maximum_attempts=3,
            initial_interval=timedelta(seconds=1),
            maximum_interval=timedelta(seconds=30),
            non_retryable_error_types=["NonRetryableLLMError"],
        )
        model_timeout = timedelta(minutes=10)
        status_timeout = timedelta(seconds=30)

        self._state = "extracting"
        await workflow.execute_activity(
            activities.update_job_status,
            args=[job_id, self._state, None, None, None, None, request_id],
            start_to_close_timeout=status_timeout,
            retry_policy=retry,
        )
        protected: TextSecurityResult = await workflow.execute_activity(
            activities.secure_input_text,
            args=[text, request_id],
            start_to_close_timeout=status_timeout,
            retry_policy=retry,
        )
        security_report = protected.report
        facts = await workflow.execute_activity(
            activities.extract_facts,
            args=[protected.text, request_id],
            start_to_close_timeout=model_timeout,
            retry_policy=retry,
        )

        self._state = "generating"
        await workflow.execute_activity(
            activities.update_job_status,
            args=[job_id, self._state, None, None, None, None, request_id],
            start_to_close_timeout=status_timeout,
            retry_policy=retry,
        )
        card = await workflow.execute_activity(
            activities.generate_card,
            args=[facts, None, [], False, request_id],
            start_to_close_timeout=model_timeout,
            retry_policy=retry,
        )
        filtered: OutputSecurityResult = await workflow.execute_activity(
            activities.filter_card_output,
            args=[card, request_id],
            start_to_close_timeout=model_timeout,
            retry_policy=retry,
        )
        security_report = merge_security_reports(security_report, filtered.report)
        if filtered.blocked_reason is not None:
            return await self._security_review(job_id, security_report, 0, request_id)
        card = filtered.card

        revision_count = 0
        while True:
            self._state = "reviewing"
            await workflow.execute_activity(
                activities.update_job_status,
                args=[job_id, self._state, None, None, None, None, request_id],
                start_to_close_timeout=status_timeout,
                retry_policy=retry,
            )
            review: ReviewResult = await workflow.execute_activity(
                activities.review_card,
                args=[facts, card, request_id],
                start_to_close_timeout=model_timeout,
                retry_policy=retry,
            )
            if review.decision == "approved" or revision_count == 3:
                break

            revision_count += 1
            self._state = "generating"
            await workflow.execute_activity(
                activities.update_job_status,
                args=[job_id, self._state, None, None, None, None, request_id],
                start_to_close_timeout=status_timeout,
                retry_policy=retry,
            )
            card = await workflow.execute_activity(
                activities.generate_card,
                args=[facts, card, review.comments, False, request_id],
                start_to_close_timeout=model_timeout,
                retry_policy=retry,
            )
            filtered = await workflow.execute_activity(
                activities.filter_card_output,
                args=[card, request_id],
                start_to_close_timeout=model_timeout,
                retry_policy=retry,
            )
            security_report = merge_security_reports(security_report, filtered.report)
            if filtered.blocked_reason is not None:
                return await self._security_review(
                    job_id, security_report, revision_count, request_id
                )
            card = filtered.card

        self._state = "awaiting_confirmation"
        await workflow.execute_activity(
            activities.update_job_status,
            args=[
                job_id,
                self._state,
                card,
                review.comments,
                None,
                revision_count,
                request_id,
                security_report,
            ],
            start_to_close_timeout=status_timeout,
            retry_policy=retry,
        )
        await workflow.wait_condition(lambda: self._decision is not None)

        self._state = "completed" if self._decision == "confirm" else "rejected"
        await workflow.execute_activity(
            activities.update_job_status,
            args=[job_id, self._state, None, None, None, None, request_id],
            start_to_close_timeout=status_timeout,
            retry_policy=retry,
        )
        return self._state

    async def _run_grounded(
        self,
        job_id: str,
        document_ids: list[str],
        hint: str | None,
        request_id: str | None = None,
    ) -> str:
        retry = RetryPolicy(
            maximum_attempts=3,
            initial_interval=timedelta(seconds=1),
            maximum_interval=timedelta(seconds=30),
            non_retryable_error_types=[
                "NonRetryableLLMError",
                "DocumentProcessingError",
            ],
        )
        status_timeout = timedelta(seconds=30)
        model_timeout = timedelta(minutes=10)

        self._state = "parsing"
        await workflow.execute_activity(
            activities.update_job_status,
            args=[job_id, self._state, None, None, None, None, request_id],
            start_to_close_timeout=status_timeout,
            retry_policy=retry,
        )
        await workflow.execute_activity(
            activities.parse_documents,
            args=[document_ids, request_id],
            start_to_close_timeout=timedelta(minutes=5),
            retry_policy=retry,
        )

        self._state = "indexing"
        await workflow.execute_activity(
            activities.update_job_status,
            args=[job_id, self._state, None, None, None, None, request_id],
            start_to_close_timeout=status_timeout,
            retry_policy=retry,
        )
        await workflow.execute_activity(
            activities.index_documents,
            args=[document_ids, request_id],
            start_to_close_timeout=timedelta(minutes=30),
            retry_policy=retry,
        )

        self._state = "searching"
        await workflow.execute_activity(
            activities.update_job_status,
            args=[job_id, self._state, None, None, None, None, request_id],
            start_to_close_timeout=status_timeout,
            retry_policy=retry,
        )
        context: GenerationContext = await workflow.execute_activity(
            activities.search_generation_context,
            args=[document_ids, hint, request_id],
            start_to_close_timeout=timedelta(minutes=5),
            retry_policy=retry,
        )
        secured: ContextSecurityResult = await workflow.execute_activity(
            activities.secure_generation_context,
            args=[context, request_id],
            start_to_close_timeout=model_timeout,
            retry_policy=retry,
        )
        security_report = secured.report
        if secured.blocked_reason is not None:
            return await self._security_review(job_id, security_report, 0, request_id)
        context = secured.context

        self._state = "extracting"
        await workflow.execute_activity(
            activities.update_job_status,
            args=[job_id, self._state, None, None, None, None, request_id],
            start_to_close_timeout=status_timeout,
            retry_policy=retry,
        )
        extracted_facts = await workflow.execute_activity(
            activities.extract_facts,
            args=[context.text, request_id],
            start_to_close_timeout=model_timeout,
            retry_policy=retry,
        )
        facts = grounded_facts(context.text, extracted_facts)

        current_card: dict | None = None
        comments: list[str] = []
        revision_count = 0
        while True:
            self._state = "generating"
            await workflow.execute_activity(
                activities.update_job_status,
                args=[job_id, self._state, None, None, None, None, request_id],
                start_to_close_timeout=status_timeout,
                retry_policy=retry,
            )
            card = await workflow.execute_activity(
                activities.generate_card,
                args=[facts, current_card, comments, True, request_id],
                start_to_close_timeout=model_timeout,
                retry_policy=retry,
            )
            filtered = await workflow.execute_activity(
                activities.filter_card_output,
                args=[card, request_id],
                start_to_close_timeout=model_timeout,
                retry_policy=retry,
            )
            security_report = merge_security_reports(security_report, filtered.report)
            if filtered.blocked_reason is not None:
                return await self._security_review(
                    job_id, security_report, revision_count, request_id
                )
            card = filtered.card

            self._state = "reviewing"
            await workflow.execute_activity(
                activities.update_job_status,
                args=[job_id, self._state, None, None, None, None, request_id],
                start_to_close_timeout=status_timeout,
                retry_policy=retry,
            )
            resolution: SourceResolution = await workflow.execute_activity(
                activities.resolve_card_sources,
                args=[card, context],
                start_to_close_timeout=status_timeout,
                retry_policy=retry,
            )
            card = resolution.card
            if resolution.errors:
                source_errors = resolution.errors
            else:
                source_errors = await workflow.execute_activity(
                    activities.validate_card_sources,
                    args=[card, context],
                    start_to_close_timeout=status_timeout,
                    retry_policy=retry,
                )
            if source_errors:
                review = ReviewResult(decision="rework", comments=source_errors)
            else:
                review = await workflow.execute_activity(
                    activities.review_card,
                    args=[
                        cited_sources_text(card, context),
                        card_for_model_review(card, context),
                        request_id,
                    ],
                    start_to_close_timeout=model_timeout,
                    retry_policy=retry,
                )
            if review.decision == "approved" or revision_count == 3:
                break
            revision_count += 1
            current_card = card
            comments = review.comments

        self._state = "awaiting_confirmation"
        await workflow.execute_activity(
            activities.update_job_status,
            args=[
                job_id,
                self._state,
                card,
                review.comments,
                None,
                revision_count,
                request_id,
                security_report,
            ],
            start_to_close_timeout=status_timeout,
            retry_policy=retry,
        )
        await workflow.wait_condition(lambda: self._decision is not None)

        self._state = "completed" if self._decision == "confirm" else "rejected"
        await workflow.execute_activity(
            activities.update_job_status,
            args=[job_id, self._state, None, None, None, None, request_id],
            start_to_close_timeout=status_timeout,
            retry_policy=retry,
        )
        return self._state

    async def _security_review(
        self,
        job_id: str,
        security_report: dict,
        revision_count: int,
        request_id: str | None,
    ) -> str:
        self._state = "security_review"
        await workflow.execute_activity(
            activities.update_job_status,
            args=[
                job_id,
                self._state,
                None,
                None,
                security_report.get("blocked_reason"),
                revision_count,
                request_id,
                security_report,
            ],
            start_to_close_timeout=timedelta(seconds=30),
            retry_policy=RetryPolicy(maximum_attempts=3),
        )
        return self._state

    @workflow.signal
    def confirm(self) -> None:
        if self._state == "awaiting_confirmation":
            self._decision = "confirm"

    @workflow.signal
    def reject(self) -> None:
        if self._state == "awaiting_confirmation":
            self._decision = "reject"

    @workflow.query
    def current_state(self) -> str:
        return self._state
