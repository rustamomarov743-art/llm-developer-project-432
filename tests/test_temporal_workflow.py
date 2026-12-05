import asyncio
import uuid
from concurrent.futures import ThreadPoolExecutor

import pytest
from temporalio import activity
from temporalio.client import WorkflowFailureError
from temporalio.exceptions import ApplicationError
from temporalio.testing import WorkflowEnvironment
from temporalio.worker import Worker

from app.services.pipeline import ReviewResult
from app.services.security import (
    OutputSecurityResult,
    TextSecurityResult,
    empty_security_report,
)
from app.temporal.workflows import CardGenerationWorkflow
from tests.card_examples import valid_card_payload


@activity.defn(name="secure_input_text")
def secure_input_text(text: str, request_id: str | None = None) -> TextSecurityResult:
    return TextSecurityResult(text=text, report=empty_security_report())


@activity.defn(name="filter_card_output")
def filter_card_output(
    card: dict, request_id: str | None = None
) -> OutputSecurityResult:
    return OutputSecurityResult(card, empty_security_report(), None)


async def wait_for_state(handle, expected: str) -> None:
    async def poll() -> None:
        while await handle.query(CardGenerationWorkflow.current_state) != expected:
            await asyncio.sleep(0.05)

    await asyncio.wait_for(poll(), timeout=10)


def test_workflow_waits_for_confirmation_and_completes() -> None:
    statuses: list[str] = []
    results: list[dict] = []
    request_ids: list[str | None] = []
    card = valid_card_payload(
        title=None,
        description=None,
        characteristics={},
        seo={"title": None, "description": None, "keywords": []},
        missing_fields=["title", "description", "Объём"],
        confidence=0.2,
        sources=[],
    )

    @activity.defn(name="update_job_status")
    def update_job_status(
        job_id: str,
        status: str,
        result: dict | None = None,
        review_comments: list[str] | None = None,
        error: str | None = None,
        revision_count: int | None = None,
        request_id: str | None = None,
        security_report: dict | None = None,
    ) -> None:
        statuses.append(status)
        if status == "awaiting_confirmation" and result is not None:
            results.append(result)

    @activity.defn(name="extract_facts")
    async def extract_facts(text: str, request_id: str | None = None) -> str:
        request_ids.append(request_id)
        return "Факты"

    @activity.defn(name="generate_card")
    async def generate_card(
        facts: str,
        current_card: dict | None,
        comments: list[str],
        use_source_aliases: bool = False,
        request_id: str | None = None,
    ) -> dict:
        return card

    @activity.defn(name="review_card")
    async def review_card(
        facts: str, card: dict, request_id: str | None = None
    ) -> ReviewResult:
        return ReviewResult(decision="approved", comments=[])

    async def scenario() -> None:
        async with await WorkflowEnvironment.start_time_skipping() as env:
            task_queue = f"test-{uuid.uuid4()}"
            with ThreadPoolExecutor() as executor:
                async with Worker(
                    env.client,
                    task_queue=task_queue,
                    workflows=[CardGenerationWorkflow],
                    activities=[
                        update_job_status,
                        secure_input_text,
                        extract_facts,
                        generate_card,
                        filter_card_output,
                        review_card,
                    ],
                    activity_executor=executor,
                ):
                    handle = await env.client.start_workflow(
                        CardGenerationWorkflow.run,
                        args=[
                            str(uuid.uuid4()),
                            "Товар",
                            None,
                            None,
                            "request-workflow-1",
                        ],
                        id=f"test-{uuid.uuid4()}",
                        task_queue=task_queue,
                    )
                    await wait_for_state(handle, "awaiting_confirmation")

                    await handle.signal(CardGenerationWorkflow.confirm)

                    assert await handle.result() == "completed"

    asyncio.run(scenario())

    assert statuses == [
        "extracting",
        "generating",
        "reviewing",
        "awaiting_confirmation",
        "completed",
    ]
    assert results == [card]
    assert request_ids == ["request-workflow-1"]


def test_workflow_reworks_card_and_accepts_rejection() -> None:
    statuses: list[str] = []
    revisions: list[int | None] = []
    reviews = iter(
        [
            ReviewResult(decision="rework", comments=["Исправь заголовок"]),
            ReviewResult(decision="approved", comments=[]),
        ]
    )

    @activity.defn(name="update_job_status")
    def update_job_status(
        job_id: str,
        status: str,
        result: dict | None = None,
        review_comments: list[str] | None = None,
        error: str | None = None,
        revision_count: int | None = None,
        request_id: str | None = None,
        security_report: dict | None = None,
    ) -> None:
        statuses.append(status)
        if status == "awaiting_confirmation":
            revisions.append(revision_count)

    @activity.defn(name="extract_facts")
    async def extract_facts(text: str, request_id: str | None = None) -> str:
        return "Факты"

    @activity.defn(name="generate_card")
    async def generate_card(
        facts: str,
        current_card: dict | None,
        comments: list[str],
        use_source_aliases: bool = False,
        request_id: str | None = None,
    ) -> dict:
        return valid_card_payload(title="Исправленный" if current_card else "Черновик")

    @activity.defn(name="review_card")
    async def review_card(
        facts: str, card: dict, request_id: str | None = None
    ) -> ReviewResult:
        return next(reviews)

    async def scenario() -> None:
        async with await WorkflowEnvironment.start_time_skipping() as env:
            task_queue = f"test-{uuid.uuid4()}"
            with ThreadPoolExecutor() as executor:
                async with Worker(
                    env.client,
                    task_queue=task_queue,
                    workflows=[CardGenerationWorkflow],
                    activities=[
                        update_job_status,
                        secure_input_text,
                        extract_facts,
                        generate_card,
                        filter_card_output,
                        review_card,
                    ],
                    activity_executor=executor,
                ):
                    handle = await env.client.start_workflow(
                        CardGenerationWorkflow.run,
                        args=[str(uuid.uuid4()), "Товар"],
                        id=f"test-{uuid.uuid4()}",
                        task_queue=task_queue,
                    )
                    await wait_for_state(handle, "awaiting_confirmation")

                    await handle.signal(CardGenerationWorkflow.reject)

                    assert await handle.result() == "rejected"

    asyncio.run(scenario())

    assert statuses == [
        "extracting",
        "generating",
        "reviewing",
        "generating",
        "reviewing",
        "awaiting_confirmation",
        "rejected",
    ]
    assert revisions == [1]


def test_workflow_marks_job_failed_after_activity_error() -> None:
    statuses: list[str] = []
    errors: list[str | None] = []

    @activity.defn(name="update_job_status")
    def update_job_status(
        job_id: str,
        status: str,
        result: dict | None = None,
        review_comments: list[str] | None = None,
        error: str | None = None,
        revision_count: int | None = None,
        request_id: str | None = None,
        security_report: dict | None = None,
    ) -> None:
        statuses.append(status)
        if status == "failed":
            errors.append(error)

    @activity.defn(name="extract_facts")
    async def extract_facts(text: str, request_id: str | None = None) -> str:
        raise ApplicationError("provider unavailable", non_retryable=True)

    @activity.defn(name="generate_card")
    async def generate_card(
        facts: str,
        current_card: dict | None,
        comments: list[str],
        use_source_aliases: bool = False,
        request_id: str | None = None,
    ) -> dict:
        raise AssertionError("must not run")

    @activity.defn(name="review_card")
    async def review_card(
        facts: str, card: dict, request_id: str | None = None
    ) -> ReviewResult:
        raise AssertionError("must not run")

    async def scenario() -> None:
        async with await WorkflowEnvironment.start_time_skipping() as env:
            task_queue = f"test-{uuid.uuid4()}"
            with ThreadPoolExecutor() as executor:
                async with Worker(
                    env.client,
                    task_queue=task_queue,
                    workflows=[CardGenerationWorkflow],
                    activities=[
                        update_job_status,
                        secure_input_text,
                        extract_facts,
                        generate_card,
                        filter_card_output,
                        review_card,
                    ],
                    activity_executor=executor,
                ):
                    handle = await env.client.start_workflow(
                        CardGenerationWorkflow.run,
                        args=[str(uuid.uuid4()), "Товар"],
                        id=f"test-{uuid.uuid4()}",
                        task_queue=task_queue,
                    )

                    with pytest.raises(WorkflowFailureError):
                        await handle.result()

                    assert (
                        await handle.query(CardGenerationWorkflow.current_state)
                        == "failed"
                    )

    asyncio.run(scenario())

    assert statuses == ["extracting", "failed"]
    assert errors == ["Generation failed"]
