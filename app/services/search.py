from enum import StrEnum

from app.repositories.fragments import FragmentsRepository, SearchFilters, SearchResult
from app.services.embeddings import LocalEmbedder


class SearchMode(StrEnum):
    VECTOR = "vector"
    FULLTEXT = "fulltext"
    HYBRID = "hybrid"


class SearchService:
    def __init__(
        self,
        repository: FragmentsRepository,
        embedder: LocalEmbedder,
        *,
        model_name: str,
        vector_threshold: float,
        fulltext_threshold: float,
        hybrid_threshold: float,
    ) -> None:
        self.repository = repository
        self.embedder = embedder
        self.model_name = model_name
        self.thresholds = {
            SearchMode.VECTOR: vector_threshold,
            SearchMode.FULLTEXT: fulltext_threshold,
            SearchMode.HYBRID: hybrid_threshold,
        }

    def search(
        self,
        *,
        query: str,
        mode: SearchMode,
        filters: SearchFilters,
        limit: int,
        min_score: float | None,
    ) -> list[SearchResult]:
        threshold = self.thresholds[mode] if min_score is None else min_score
        if mode == SearchMode.FULLTEXT:
            return self.repository.search_fulltext(
                query,
                filters=filters,
                limit=limit,
                min_score=threshold,
            )

        query_vector = self.embedder.embed_query(query)
        if mode == SearchMode.VECTOR:
            return self.repository.search_vector(
                query_vector,
                model_name=self.model_name,
                filters=filters,
                limit=limit,
                min_score=threshold,
            )
        return self.repository.search_hybrid(
            query,
            query_vector,
            model_name=self.model_name,
            filters=filters,
            limit=limit,
            min_score=threshold,
            vector_min_score=self.thresholds[SearchMode.VECTOR],
            fulltext_min_score=self.thresholds[SearchMode.FULLTEXT],
        )
