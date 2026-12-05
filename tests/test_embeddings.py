from app.services.embeddings import LocalEmbedder


class SentenceTransformerStub:
    def __init__(self) -> None:
        self.calls: list[tuple[list[str], int, bool]] = []
        self.device = "cpu"

    def encode(
        self, texts: list[str], *, batch_size: int, normalize_embeddings: bool
    ) -> list[list[float]]:
        self.calls.append((texts, batch_size, normalize_embeddings))
        return [[0.6, 0.8] for _ in texts]


def test_embedder_uses_task_prefixes_and_loads_model_once() -> None:
    model = SentenceTransformerStub()
    initializations: list[tuple[str, str | None]] = []

    def model_factory(name: str, *, device: str | None) -> SentenceTransformerStub:
        initializations.append((name, device))
        return model

    embedder = LocalEmbedder(
        model_name="test-model",
        dimension=2,
        batch_size=32,
        device="auto",
        model_factory=model_factory,
    )

    documents = embedder.embed_documents(["Мощность 800 Вт", "Артикул BLD-800"])
    query = embedder.embed_query("мощность блендера")

    assert initializations == [("test-model", None)]
    assert model.calls == [
        (
            [
                "task: search result | title: none | text: Мощность 800 Вт",
                "task: search result | title: none | text: Артикул BLD-800",
            ],
            32,
            True,
        ),
        (
            ["task: search result | query: мощность блендера"],
            32,
            True,
        ),
    ]
    assert documents == [[0.6, 0.8], [0.6, 0.8]]
    assert query == [0.6, 0.8]
