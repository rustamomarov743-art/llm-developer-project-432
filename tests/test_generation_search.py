from types import SimpleNamespace
from uuid import UUID

from app.repositories.fragments import SearchResult
from app.services.search import SearchMode
from app.temporal import activities

DOCUMENT_ID = UUID("00000000-0000-0000-0000-000000000010")


def result(fragment_id: int, text: str) -> SearchResult:
    return SearchResult(
        fragment_id=UUID(f"00000000-0000-0000-0000-{fragment_id:012d}"),
        document_id=DOCUMENT_ID,
        position=fragment_id,
        text=text,
        score=0.1,
        page=1,
        section="Каталог",
        article=None,
        brand=None,
    )


class SearchServiceStub:
    def __init__(self) -> None:
        self.calls = []

    def search(self, **kwargs) -> list[SearchResult]:
        self.calls.append(kwargs)
        assert kwargs["mode"] == SearchMode.HYBRID
        return [result(1, "Каталог блендеров МиксерПро")]


class FragmentsRepositoryStub:
    def list_for_documents(self, document_ids: tuple[UUID, ...]) -> list[SearchResult]:
        assert document_ids == (DOCUMENT_ID,)
        return [
            result(1, "Каталог блендеров МиксерПро"),
            result(2, "BLD-800: МиксерПро 800, 800 Вт"),
        ]


def test_generation_context_covers_selected_document_fragments(
    monkeypatch,
) -> None:
    service = SearchServiceStub()
    monkeypatch.setattr(activities, "log_activity", lambda *args: None)
    monkeypatch.setattr(activities, "search_service", lambda: service)
    monkeypatch.setattr(activities, "FragmentsRepository", FragmentsRepositoryStub)
    monkeypatch.setattr(
        activities,
        "DocumentsRepository",
        lambda: SimpleNamespace(
            get=lambda document_id: SimpleNamespace(original_filename="blender_kp.docx")
        ),
    )

    context = activities.search_generation_context(
        [str(DOCUMENT_ID)], "Линейка блендеров МиксерПро"
    )

    assert "BLD-800" in context.text
    assert len(context.fragments) == 2
    assert [call["mode"] for call in service.calls] == [SearchMode.HYBRID]
