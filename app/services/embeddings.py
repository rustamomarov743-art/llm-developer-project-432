from collections.abc import Callable, Iterable
from typing import Protocol

import structlog

_DOCUMENT_PREFIX = "task: search result | title: none | text: "
_QUERY_PREFIX = "task: search result | query: "
logger = structlog.get_logger()


class EmbeddingBackend(Protocol):
    def encode(
        self, texts: list[str], *, batch_size: int, normalize_embeddings: bool
    ) -> Iterable[Iterable[float]]: ...


class LocalEmbedder:
    def __init__(
        self,
        *,
        model_name: str,
        dimension: int,
        batch_size: int,
        device: str,
        model_factory: Callable[..., EmbeddingBackend] | None = None,
    ) -> None:
        self._model_name = model_name
        self._dimension = dimension
        self._batch_size = batch_size
        self._device = device
        self._model_factory = model_factory
        self._model: EmbeddingBackend | None = None

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self._embed(_DOCUMENT_PREFIX, texts)

    def embed_query(self, text: str) -> list[float]:
        return self._embed(_QUERY_PREFIX, [text])[0]

    def _embed(self, prefix: str, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        vectors = [
            [float(value) for value in vector]
            for vector in self._get_model().encode(
                [prefix + text for text in texts],
                batch_size=self._batch_size,
                normalize_embeddings=True,
            )
        ]
        if any(len(vector) != self._dimension for vector in vectors):
            raise ValueError("Embedding dimension does not match settings")
        return vectors

    def _get_model(self) -> EmbeddingBackend:
        if self._model is None:
            factory = self._model_factory
            if factory is None:
                from sentence_transformers import SentenceTransformer

                factory = SentenceTransformer
            self._model = factory(
                self._model_name,
                device=None if self._device == "auto" else self._device,
            )
            logger.info(
                "embedding_model_loaded",
                model_name=self._model_name,
                device=str(getattr(self._model, "device", "unknown")),
            )
        return self._model
