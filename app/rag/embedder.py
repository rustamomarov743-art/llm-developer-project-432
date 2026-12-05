from app.core.config import settings
from app.services.embeddings import LocalEmbedder

_embedder: LocalEmbedder | None = None


def _get_embedder() -> LocalEmbedder:
    global _embedder
    if _embedder is None:
        _embedder = LocalEmbedder(
            model_name=settings.embedding_model,
            dimension=settings.embedding_dimension,
            batch_size=settings.embedding_batch_size,
            device=settings.embedding_device,
        )
    return _embedder


def embed_query(text: str) -> list[float]:
    return _get_embedder().embed_query(text)


def embed_documents(texts: list[str]) -> list[list[float]]:
    return _get_embedder().embed_documents(texts)
