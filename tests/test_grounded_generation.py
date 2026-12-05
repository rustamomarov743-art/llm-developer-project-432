import asyncio
import json
import os
import subprocess
import sys
import uuid
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from uuid import UUID

import psycopg
import pytest
from psycopg import sql
from psycopg.conninfo import conninfo_to_dict, make_conninfo
from temporalio import activity
from temporalio.testing import WorkflowEnvironment
from temporalio.worker import Worker

from app.core import db
from app.repositories.fragments import FragmentsRepository, SearchFilters
from app.repositories.jobs import JobsRepository
from app.services.generation_context import GenerationContext, build_generation_context
from app.services.pipeline import CardPipeline, ReviewResult
from app.services.search import SearchMode, SearchService
from app.services.security import SecurityService
from app.services.source_resolution import SourceResolution, resolve_card_sources
from app.services.source_validation import SourceValidator
from app.temporal.workflows import CardGenerationWorkflow
from tests.card_examples import valid_card_payload

FRAGMENT_ID = UUID("00000000-0000-0000-0000-000000000001")
UNKNOWN_SOURCE_ID = "S99"
MODEL_NAME = "test-embedding-model"


@pytest.fixture
def grounded_database() -> Iterator[None]:
    base_url = os.environ.get(
        "DATABASE_URL", "postgresql://card:card@localhost:5432/card"
    )
    params = conninfo_to_dict(base_url)
    params["connect_timeout"] = "2"
    base_url = make_conninfo(**params)
    database_name = f"grounded_test_{uuid.uuid4().hex}"
    try:
        admin = psycopg.connect(base_url, autocommit=True)
    except psycopg.OperationalError:
        pytest.skip("PostgreSQL is not available")
        return

    with admin:
        admin.execute(
            sql.SQL("CREATE DATABASE {}").format(sql.Identifier(database_name))
        )
        params["dbname"] = database_name
        database_url = make_conninfo(**params)
        try:
            migrated = subprocess.run(
                [sys.executable, "-m", "app.core.migrate"],
                env={**os.environ, "DATABASE_URL": database_url},
                capture_output=True,
                text=True,
                check=False,
            )
            assert migrated.returncode == 0, migrated.stderr
            db.close_pool()
            previous_url = db.settings.database_url
            db.settings.database_url = database_url
            db.open_pool()
            yield
        finally:
            db.close_pool()
            db.settings.database_url = previous_url
            admin.execute(
                sql.SQL("DROP DATABASE {} WITH (FORCE)").format(
                    sql.Identifier(database_name)
                )
            )


class EmbedderStub:
    def embed_query(self, query: str) -> list[float]:
        return [1.0, *([0.0] * 767)]


class FakeLLM:
    def __init__(self) -> None:
        self.responses = iter(
            [
                f"fragment_id={FRAGMENT_ID}: Объём 1 л",
                json.dumps(
                    valid_card_payload(
                        sources=[
                            {
                                "source_id": UNKNOWN_SOURCE_ID,
                                "document": "invented.pdf",
                                "page": 99,
                                "quote": "Выдуманный источник",
                            }
                        ]
                    ),
                    ensure_ascii=False,
                ),
                json.dumps(
                    valid_card_payload(
                        sources=[
                            {
                                "source_id": "S1",
                                "document": "kettle_manual.pdf",
                                "page": 1,
                                "quote": "Объём: 1 л",
                            }
                        ]
                    ),
                    ensure_ascii=False,
                ),
                '{"decision":"approved","comments":[]}',
            ]
        )
        self.prompts: list[str] = []

    async def generate(self, prompt: str, **kwargs) -> str:
        self.prompts.append(prompt)
        return next(self.responses)


def seed_document(document_id: UUID) -> None:
    with db.connection() as conn:
        conn.execute(
            """
            INSERT INTO documents (
                id, content_hash, original_filename, storage_path, workflow_id,
                status
            )
            VALUES (%s, %s, %s, %s, %s, 'indexed')
            """,
            (
                document_id,
                uuid.uuid4().hex,
                "kettle_manual.pdf",
                f"test/{document_id}.pdf",
                f"document-{document_id}",
            ),
        )
        conn.execute(
            """
            INSERT INTO document_fragments (
                id, document_id, position, text, page, section,
                embedding, embedding_model
            )
            VALUES (%s, %s, 0, %s, 1, %s, %s::vector, %s)
            """,
            (
                FRAGMENT_ID,
                document_id,
                "Чайник. Объём: 1 л",
                "Характеристики",
                "[" + ",".join(["1", *(["0"] * 767)]) + "]",
                MODEL_NAME,
            ),
        )


def test_document_generation_with_fake_llm_and_real_database(
    grounded_database: None,
) -> None:
    document_id = uuid.uuid4()
    seed_document(document_id)
    repository = JobsRepository()
    job = repository.create_or_get(
        f"grounded-{uuid.uuid4()}",
        document_ids=[document_id],
        hint="Чайник",
    )
    llm = FakeLLM()
    pipeline = CardPipeline(llm)
    statuses: list[str] = []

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
        repository.update(
            UUID(job_id),
            status,
            result=result,
            review_comments=review_comments,
            error=error,
            revision_count=revision_count,
            security_report=security_report,
        )

    @activity.defn(name="parse_documents")
    def parse_documents(document_ids: list[str], request_id: str | None = None) -> None:
        assert document_ids == [str(document_id)]

    @activity.defn(name="index_documents")
    def index_documents(document_ids: list[str], request_id: str | None = None) -> None:
        assert document_ids == [str(document_id)]

    @activity.defn(name="search_generation_context")
    def search_generation_context(
        document_ids: list[str], hint: str | None, request_id: str | None = None
    ) -> GenerationContext:
        service = SearchService(
            FragmentsRepository(),
            EmbedderStub(),
            model_name=MODEL_NAME,
            vector_threshold=0.4,
            fulltext_threshold=0.01,
            hybrid_threshold=0.016,
        )
        results = service.search(
            query=hint or "kettle_manual.pdf",
            mode=SearchMode.HYBRID,
            filters=SearchFilters(
                document_ids=tuple(UUID(item) for item in document_ids)
            ),
            limit=20,
            min_score=None,
        )
        return build_generation_context(results, max_chars=12_000)

    @activity.defn(name="secure_generation_context")
    async def secure_generation_context(
        context: GenerationContext, request_id: str | None = None
    ):
        return await SecurityService(llm).secure_context(context)

    @activity.defn(name="filter_card_output")
    async def filter_card_output(card: dict, request_id: str | None = None):
        return await SecurityService(llm).filter_output(card)

    @activity.defn(name="extract_facts")
    async def extract_facts(text: str, request_id: str | None = None) -> str:
        return await pipeline.extract(text)

    @activity.defn(name="generate_card")
    async def generate_card(
        facts: str,
        current_card: dict | None,
        comments: list[str],
        use_source_aliases: bool = False,
        request_id: str | None = None,
    ) -> dict:
        return await pipeline.generate(
            facts, current_card, comments, use_source_aliases=use_source_aliases
        )

    @activity.defn(name="resolve_card_sources")
    def resolve_sources(card: dict, context: GenerationContext) -> SourceResolution:
        return resolve_card_sources(card, context)

    @activity.defn(name="validate_card_sources")
    def validate_card_sources(card: dict, context: GenerationContext) -> list[str]:
        from app.schemas.cards import ProductCard

        return SourceValidator(FragmentsRepository()).validate(
            ProductCard.model_validate(card), context
        )

    @activity.defn(name="review_card")
    async def review_card(
        facts: str, card: dict, request_id: str | None = None
    ) -> ReviewResult:
        return await pipeline.review(facts, card)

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
                        secure_generation_context,
                        extract_facts,
                        generate_card,
                        filter_card_output,
                        resolve_sources,
                        validate_card_sources,
                        review_card,
                    ],
                    activity_executor=executor,
                ):
                    handle = await env.client.start_workflow(
                        CardGenerationWorkflow.run,
                        args=[str(job.id), "", [str(document_id)], "Чайник"],
                        id=job.workflow_id,
                        task_queue=task_queue,
                    )

                    async def wait_for_confirmation() -> None:
                        while True:
                            current = repository.get(job.id)
                            if (
                                await handle.query(CardGenerationWorkflow.current_state)
                                == "awaiting_confirmation"
                                and current is not None
                                and current.result is not None
                            ):
                                break
                            await asyncio.sleep(0.05)

                    await asyncio.wait_for(wait_for_confirmation(), timeout=10)
                    awaiting = repository.get(job.id)
                    assert awaiting is not None
                    assert awaiting.result is not None
                    assert awaiting.result["sources"][0]["fragment_id"] == str(
                        FRAGMENT_ID
                    )
                    assert awaiting.revision_count == 1

                    await handle.signal(CardGenerationWorkflow.confirm)
                    assert await handle.result() == "completed"

    asyncio.run(scenario())

    assert repository.get(job.id).status == "completed"
    assert UNKNOWN_SOURCE_ID in llm.prompts[2]
    assert str(FRAGMENT_ID) not in llm.prompts[0]
    assert '"source_id": "S1"' in llm.prompts[0]
    assert '"source_id": "S1"' in llm.prompts[3]
    assert str(FRAGMENT_ID) not in llm.prompts[3]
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
