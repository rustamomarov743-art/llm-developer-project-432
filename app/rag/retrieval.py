from uuid import UUID

from app.core.config import settings
from app.repositories.fragments import FragmentsRepository, SearchFilters
from app.services.embeddings import LocalEmbedder
from app.services.search import SearchMode, SearchService


def search(
    query: str,
    *,
    mode: str = "hybrid",
    doc_ids: list[str] | None = None,
    brand: str | None = None,
    top_k: int | None = None,
) -> list[dict]:
    service = SearchService(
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
    filters = SearchFilters(
        document_ids=tuple(UUID(item) for item in doc_ids or []), brand=brand
    )
    results = service.search(
        query=query,
        mode=SearchMode(mode),
        filters=filters,
        limit=top_k or settings.generation_search_limit,
        min_score=None,
    )
    return [
        {
            "chunk_id": str(result.fragment_id),
            "doc_id": str(result.document_id),
            "text": result.text,
            "metadata": {
                "doc_id": str(result.document_id),
                "page": result.page,
                "section": result.section,
                "articul": result.article,
                "brand": result.brand,
            },
            "filename": str(result.document_id),
            "score": result.score,
        }
        for result in results
    ]
