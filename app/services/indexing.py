from dataclasses import dataclass
from uuid import UUID

import structlog

from app.repositories.fragments import FragmentsRepository
from app.services.embeddings import LocalEmbedder

logger = structlog.get_logger()


@dataclass(frozen=True)
class IndexingResult:
    processed: int
    remaining: int


class IndexingService:
    def __init__(
        self,
        repository: FragmentsRepository,
        embedder: LocalEmbedder,
        *,
        model_name: str,
        batch_size: int,
    ) -> None:
        self.repository = repository
        self.embedder = embedder
        self.model_name = model_name
        self.batch_size = batch_size

    def index_pending(self, document_id: UUID | None = None) -> IndexingResult:
        pending = self.repository.list_pending(self.model_name, document_id)
        processed = 0
        for start in range(0, len(pending), self.batch_size):
            batch = pending[start : start + self.batch_size]
            vectors = self.embedder.embed_documents(
                [fragment.text for fragment in batch]
            )
            self.repository.save_embeddings(
                [
                    (fragment.id, vector)
                    for fragment, vector in zip(batch, vectors, strict=True)
                ],
                model_name=self.model_name,
            )
            processed += len(batch)
            logger.info("embedding_batch_indexed", processed=processed)

        for pending_document_id in dict.fromkeys(
            fragment.document_id for fragment in pending
        ):
            self.repository.mark_indexed_if_current(
                pending_document_id, self.model_name
            )
        remaining = len(self.repository.list_pending(self.model_name, document_id))
        return IndexingResult(processed=processed, remaining=remaining)


def create_indexing_service() -> IndexingService:
    from app.core.config import settings

    return IndexingService(
        FragmentsRepository(),
        LocalEmbedder(
            model_name=settings.embedding_model,
            dimension=settings.embedding_dimension,
            batch_size=settings.embedding_batch_size,
            device=settings.embedding_device,
        ),
        model_name=settings.embedding_model,
        batch_size=settings.embedding_batch_size,
    )
