from functools import lru_cache
from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Query

from app.core.config import settings
from app.repositories.fragments import FragmentsRepository, SearchFilters
from app.schemas.search import SearchResponse, SearchResultResponse
from app.services.embeddings import LocalEmbedder
from app.services.search import SearchMode, SearchService

router = APIRouter()


@lru_cache(maxsize=1)
def get_search_service() -> SearchService:
    return SearchService(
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


@router.get("/search")
def search(
    q: Annotated[str, Query(min_length=1)],
    mode: SearchMode = SearchMode.HYBRID,
    limit: Annotated[int, Query(ge=1, le=50)] = 10,
    min_score: float | None = None,
    document_id: UUID | None = None,
    article: str | None = None,
    brand: str | None = None,
    page: Annotated[int | None, Query(ge=1)] = None,
    section: str | None = None,
    service: Annotated[SearchService, Depends(get_search_service)] = None,
) -> SearchResponse:
    if not q.strip():
        raise HTTPException(422, "Query must not be blank")
    results = service.search(
        query=q,
        mode=mode,
        filters=SearchFilters(
            document_id=document_id,
            article=article,
            brand=brand,
            page=page,
            section=section,
        ),
        limit=limit,
        min_score=min_score,
    )
    return SearchResponse(
        results=[SearchResultResponse.model_validate(result) for result in results]
    )
