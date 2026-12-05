import asyncio
import uuid
from concurrent.futures import ThreadPoolExecutor
from uuid import UUID

from temporalio import activity
from temporalio.client import WorkflowHandle
from temporalio.testing import WorkflowEnvironment
from temporalio.worker import Worker

from app.services.generation_context import ContextFragment, GenerationContext
from app.services.pipeline import ReviewResult
from app.services.source_resolution import SourceResolution, resolve_card_sources
from app.temporal.workflows import CardGenerationWorkflow
from tests.card_examples import valid_card_payload

SHOWN_ID = UUID("00000000-0000-0000-0000-000000000001")
UNKNOWN_SOURCE_ID = "S99"
DOCUMENT_ID = UUID("00000000-0000-0000-0000-000000000010")


def card_with_source(source_id: str) -> dict:
    return valid_card_payload(
        sources=[
            {
                "source_id": source_id,
                "document": "kettle_manual.pdf",
                "page": 1,
                "quote": "Объём: 1 л",
            }
        ]
    )


async def wait_for_state(handle: WorkflowHandle, expected: str) -> None:
    async def poll() -> None:
        while await handle.query(CardGenerationWorkflow.current_state) != expected:
            await asyncio.sleep(0.05)

    await asyncio.wait_for(poll(), timeout=10)


def test_grounded_workflow_reworks_invalid_source_and_completes() -> None:
    statuses: list[str] = []
    prepared: list[str] = []
    generated_cards = iter(
        [card_with_source(UNKNOWN_SOURCE_ID), card_with_source("S1")]
    )
    context = GenerationContext(
        fragments=(
            ContextFragment(
                fragment_id=SHOWN_ID,
                document_id=DOCUMENT_ID,
                page=1,
                section="Характеристики",
                text="Объём: 1 л",
            ),
        ),
        text="Объём: 1 л",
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
    ) -> None:
        statuses.append(status)

    @activity.defn(name="parse_documents")
    def parse_documents(document_ids: list[str], request_id: str | None = None) -> None:
        prepared.append(f"parse:{','.join(document_ids)}")

    @activity.defn(name="index_documents")
    def index_documents(document_ids: list[str], request_id: str | None = None) -> None:
        prepared.append(f"index:{','.join(document_ids)}")

    @activity.defn(name="search_generation_context")
    def search_generation_context(
        document_ids: list[str], hint: str | None, request_id: str | None = None
    ) -> GenerationContext:
        assert document_ids == [str(DOCUMENT_ID)]
        assert hint == "Чайник"
        return context

    @activity.defn(name="extract_facts")
    async def extract_facts(text: str, request_id: str | None = None) -> str:
        assert text == context.text
        return "Извлечённые факты без идентификатора"

    @activity.defn(name="generate_card")
    async def generate_card(
        facts: str,
        current_card: dict | None,
        comments: list[str],
        use_source_aliases: bool = False,
        request_id: str | None = None,
    ) -> dict:
        assert use_source_aliases
        assert context.text in facts
        assert "Извлечённые факты без идентификатора" in facts
        if current_card is not None:
            assert UNKNOWN_SOURCE_ID in comments[0]
        return next(generated_cards)

    @activity.defn(name="resolve_card_sources")
    def resolve_sources(card: dict, context: GenerationContext) -> SourceResolution:
        return resolve_card_sources(card, context)

    @activity.defn(name="validate_card_sources")
    def validate_card_sources(card: dict, context: GenerationContext) -> list[str]:
        assert card["sources"][0]["fragment_id"] == str(SHOWN_ID)
        return []

    @activity.defn(name="review_card")
    async def review_card(
        facts: str, card: dict, request_id: str | None = None
    ) -> ReviewResult:
        assert "S1" in facts
        assert str(SHOWN_ID) not in facts
        assert "Объём: 1 л" in facts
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
                        parse_documents,
                        index_documents,
                        search_generation_context,
                        extract_facts,
                        generate_card,
                        resolve_sources,
                        validate_card_sources,
                        review_card,
                    ],
                    activity_executor=executor,
                ):
                    handle = await env.client.start_workflow(
                        CardGenerationWorkflow.run,
                        args=[
                            str(uuid.uuid4()),
                            "",
                            [str(DOCUMENT_ID)],
                            "Чайник",
                        ],
                        id=f"test-{uuid.uuid4()}",
                        task_queue=task_queue,
                    )
                    await wait_for_state(handle, "awaiting_confirmation")
                    await handle.signal(CardGenerationWorkflow.confirm)
                    assert await handle.result() == "completed"

    asyncio.run(scenario())

    assert prepared == [f"parse:{DOCUMENT_ID}", f"index:{DOCUMENT_ID}"]
    assert statuses == [
        "parsing",
        "indexing",
        "searching",
        "extracting",
        "generating",
        "reviewing",
        "generating",
        "reviewing",
        "awaiting_confirmation",
        "completed",
    ]
