import asyncio
import uuid
from concurrent.futures import ThreadPoolExecutor

from temporalio import activity
from temporalio.exceptions import ApplicationError
from temporalio.testing import WorkflowEnvironment
from temporalio.worker import Worker

from app.temporal.workflows import DocumentProcessingWorkflow


def test_document_workflow_preserves_scan_failure_reason() -> None:
    updates: list[tuple[str, str | None]] = []

    @activity.defn(name="update_document_status")
    def update_document_status(
        document_id: str, status: str, error: str | None = None
    ) -> None:
        updates.append((status, error))

    @activity.defn(name="process_document")
    def process_document(document_id: str) -> None:
        raise ApplicationError(
            "PDF has no extractable text layer",
            type="DocumentProcessingError",
            non_retryable=True,
        )

    async def scenario() -> None:
        async with await WorkflowEnvironment.start_time_skipping() as env:
            task_queue = f"test-{uuid.uuid4()}"
            with ThreadPoolExecutor() as executor:
                async with Worker(
                    env.client,
                    task_queue=task_queue,
                    workflows=[DocumentProcessingWorkflow],
                    activities=[update_document_status, process_document],
                    activity_executor=executor,
                ):
                    handle = await env.client.start_workflow(
                        DocumentProcessingWorkflow.run,
                        str(uuid.uuid4()),
                        id=f"test-{uuid.uuid4()}",
                        task_queue=task_queue,
                    )
                    assert await handle.result() == "failed"

    asyncio.run(scenario())

    assert updates == [
        ("parsing", None),
        ("failed", "PDF has no extractable text layer"),
    ]


def test_document_workflow_indexes_fragments_after_parsing() -> None:
    events: list[str] = []

    @activity.defn(name="update_document_status")
    def update_document_status(
        document_id: str, status: str, error: str | None = None
    ) -> None:
        events.append(status)

    @activity.defn(name="process_document")
    def process_document(document_id: str) -> None:
        events.append("processed")

    @activity.defn(name="index_document")
    def index_document(document_id: str) -> None:
        events.append("indexed")

    async def scenario() -> None:
        async with await WorkflowEnvironment.start_time_skipping() as env:
            task_queue = f"test-{uuid.uuid4()}"
            with ThreadPoolExecutor() as executor:
                async with Worker(
                    env.client,
                    task_queue=task_queue,
                    workflows=[DocumentProcessingWorkflow],
                    activities=[
                        update_document_status,
                        process_document,
                        index_document,
                    ],
                    activity_executor=executor,
                ):
                    handle = await env.client.start_workflow(
                        DocumentProcessingWorkflow.run,
                        str(uuid.uuid4()),
                        id=f"test-{uuid.uuid4()}",
                        task_queue=task_queue,
                    )
                    assert await handle.result() == "indexed"

    asyncio.run(scenario())

    assert events == ["parsing", "processed", "indexed", "indexed"]
