from uuid import UUID

import structlog
from temporalio import activity

from app.core.config import settings
from app.llm.client import LLMClient
from app.repositories.documents import DocumentsRepository
from app.repositories.jobs import JobsRepository
from app.services.document_processing import DocumentProcessor
from app.services.documents import DocumentService
from app.services.indexing import IndexingService, create_indexing_service
from app.services.pipeline import CardPipeline, ReviewResult

logger = structlog.get_logger()
_pipeline: CardPipeline | None = None
_indexing_service: IndexingService | None = None


def log_activity(event: str, stage: str) -> None:
    info = activity.info()
    logger.info(
        event,
        job_id=info.workflow_id.removeprefix("job-"),
        workflow_id=info.workflow_id,
        stage=stage,
    )


def pipeline() -> CardPipeline:
    global _pipeline
    if _pipeline is None:
        from openai import AsyncOpenAI

        provider = AsyncOpenAI(
            base_url=settings.llm_base_url,
            api_key=settings.llm_api_key,
            max_retries=0,
        )
        _pipeline = CardPipeline(LLMClient(settings, provider))
    return _pipeline


@activity.defn
async def extract_facts(text: str) -> str:
    log_activity("llm_activity_started", "extracting")
    result = await pipeline().extract(text)
    log_activity("llm_activity_completed", "extracting")
    return result


@activity.defn
async def generate_card(
    facts: str, current_card: dict | None, comments: list[str]
) -> dict:
    log_activity("llm_activity_started", "generating")
    result = await pipeline().generate(facts, current_card, comments)
    log_activity("llm_activity_completed", "generating")
    return result


@activity.defn
async def review_card(facts: str, card: dict) -> ReviewResult:
    log_activity("llm_activity_started", "reviewing")
    result = await pipeline().review(facts, card)
    log_activity("llm_activity_completed", "reviewing")
    return result


@activity.defn
def update_job_status(
    job_id: str,
    status: str,
    result: dict | None = None,
    review_comments: list[str] | None = None,
    error: str | None = None,
    revision_count: int | None = None,
) -> None:
    log_activity("job_status_update", status)
    JobsRepository().update(
        UUID(job_id),
        status,
        result=result,
        review_comments=review_comments,
        error=error,
        revision_count=revision_count,
    )


def indexing_service() -> IndexingService:
    global _indexing_service
    if _indexing_service is None:
        _indexing_service = create_indexing_service()
    return _indexing_service


@activity.defn
def update_document_status(
    document_id: str, status: str, error: str | None = None
) -> None:
    DocumentsRepository().update_status(UUID(document_id), status, error)


@activity.defn
def process_document(document_id: str) -> None:
    DocumentService(
        DocumentsRepository(),
        DocumentProcessor(
            chunk_size=settings.document_chunk_size,
            chunk_overlap=settings.document_chunk_overlap,
        ),
    ).process(UUID(document_id))


@activity.defn
def index_document(document_id: str) -> None:
    indexing_service().index_pending(UUID(document_id))
