from uuid import UUID

import structlog
from temporalio import activity

from app.core.config import settings
from app.llm.client import LLMClient
from app.repositories.documents import DocumentsRepository
from app.repositories.fragments import FragmentsRepository, SearchFilters
from app.repositories.jobs import JobsRepository
from app.schemas.cards import ProductCard
from app.services.document_processing import DocumentProcessor
from app.services.document_processing.errors import DocumentProcessingError
from app.services.documents import DocumentService
from app.services.embeddings import LocalEmbedder
from app.services.generation_context import GenerationContext, build_generation_context
from app.services.indexing import IndexingService, create_indexing_service
from app.services.pipeline import CardPipeline, ReviewResult
from app.services.search import SearchMode, SearchService
from app.services.source_resolution import (
    SourceResolution,
)
from app.services.source_resolution import (
    resolve_card_sources as resolve_sources,
)
from app.services.source_validation import SourceValidator

logger = structlog.get_logger()
_pipeline: CardPipeline | None = None
_indexing_service: IndexingService | None = None
_search_service: SearchService | None = None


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
    facts: str,
    current_card: dict | None,
    comments: list[str],
    use_source_aliases: bool = False,
) -> dict:
    log_activity("llm_activity_started", "generating")
    result = await pipeline().generate(
        facts, current_card, comments, use_source_aliases=use_source_aliases
    )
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
def parse_documents(document_ids: list[str]) -> None:
    for document_id in document_ids:
        process_document(document_id)


@activity.defn
def index_documents(document_ids: list[str]) -> None:
    for document_id in document_ids:
        index_document(document_id)


def search_service() -> SearchService:
    global _search_service
    if _search_service is None:
        _search_service = SearchService(
            FragmentsRepository(),
            LocalEmbedder(
                model_name=settings.embedding_model,
                dimension=settings.embedding_dimension,
                batch_size=settings.embedding_batch_size,
                device=settings.embedding_device,
            ),
            model_name=settings.embedding_model,
            vector_threshold=settings.search_vector_threshold,
            fulltext_threshold=settings.search_fulltext_threshold,
            hybrid_threshold=settings.search_hybrid_threshold,
        )
    return _search_service


@activity.defn
def search_generation_context(
    document_ids: list[str], hint: str | None
) -> GenerationContext:
    documents = []
    for document_id in document_ids:
        document = DocumentsRepository().get(UUID(document_id))
        if document is None:
            raise DocumentProcessingError(f"Document {document_id} not found")
        documents.append(document)
    query = hint or " ".join(document.original_filename for document in documents)
    results = search_service().search(
        query=query,
        mode=SearchMode.HYBRID,
        filters=SearchFilters(
            document_ids=tuple(UUID(document_id) for document_id in document_ids)
        ),
        limit=settings.generation_search_limit,
        min_score=None,
    )
    return build_generation_context(
        results,
        max_chars=settings.generation_context_max_chars,
    )


@activity.defn
def resolve_card_sources(card: dict, context: GenerationContext) -> SourceResolution:
    return resolve_sources(card, context)


@activity.defn
def validate_card_sources(card: dict, context: GenerationContext) -> list[str]:
    validated_card = ProductCard.model_validate(card)
    return SourceValidator(FragmentsRepository()).validate(validated_card, context)


@activity.defn
def update_document_status(
    document_id: str, status: str, error: str | None = None
) -> None:
    DocumentsRepository().update_status(UUID(document_id), status, error)


@activity.defn
def process_document(document_id: str) -> None:
    repository = DocumentsRepository()
    document = repository.get(UUID(document_id))
    if document is not None and document.status == "indexed":
        return
    DocumentService(
        repository,
        DocumentProcessor(
            chunk_size=settings.document_chunk_size,
            chunk_overlap=settings.document_chunk_overlap,
        ),
    ).process(UUID(document_id))


@activity.defn
def index_document(document_id: str) -> None:
    indexing_service().index_pending(UUID(document_id))
