from dataclasses import dataclass
from uuid import UUID, uuid4

from app.repositories.fragments import PendingFragment
from app.services.indexing import IndexingService


class EmbedderStub:
    def __init__(self) -> None:
        self.batches: list[list[str]] = []

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        self.batches.append(texts)
        return [[float(len(text))] for text in texts]


@dataclass
class RepositoryStub:
    fragments: list[PendingFragment]
    embedded: dict[UUID, list[float]]
    model_name: str = "test-model"

    def list_pending(
        self, model_name: str, document_id: UUID | None = None
    ) -> list[PendingFragment]:
        assert model_name == self.model_name
        return [
            fragment
            for fragment in self.fragments
            if fragment.id not in self.embedded
            and (document_id is None or fragment.document_id == document_id)
        ]

    def save_embeddings(
        self, embeddings: list[tuple[UUID, list[float]]], *, model_name: str
    ) -> None:
        assert model_name == self.model_name
        self.embedded.update(embeddings)

    def mark_indexed_if_current(self, document_id: UUID, model_name: str) -> None:
        assert model_name == self.model_name
        assert not self.list_pending(model_name, document_id)


def test_indexing_processes_batches_and_repeat_run_is_empty() -> None:
    document_id = uuid4()
    repository = RepositoryStub(
        fragments=[
            PendingFragment(
                id=uuid4(),
                document_id=document_id,
                position=position,
                text=f"fragment-{position}",
            )
            for position in range(5)
        ],
        embedded={},
    )
    embedder = EmbedderStub()
    service = IndexingService(
        repository,
        embedder,
        model_name="test-model",
        batch_size=2,
    )

    first = service.index_pending()
    batches_after_first_run = list(embedder.batches)
    second = service.index_pending()

    assert first.processed == 5
    assert first.remaining == 0
    assert [len(batch) for batch in batches_after_first_run] == [2, 2, 1]
    assert second.processed == 0
    assert second.remaining == 0
    assert embedder.batches == batches_after_first_run
