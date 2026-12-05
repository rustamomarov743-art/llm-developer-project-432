from uuid import UUID, uuid4

from fastapi.testclient import TestClient

from app.main import app
from app.repositories.fragments import SearchFilters, SearchResult
from app.routers.search import get_search_service
from app.services.search import SearchMode


class SearchServiceStub:
    def __init__(self, fragment_id: UUID, document_id: UUID) -> None:
        self.fragment_id = fragment_id
        self.document_id = document_id
        self.calls: list[dict] = []

    def search(self, **kwargs) -> list[SearchResult]:
        self.calls.append(kwargs)
        return [
            SearchResult(
                fragment_id=self.fragment_id,
                document_id=self.document_id,
                position=3,
                text="KTL-1700, мощность 2200 Вт",
                score=0.0325,
                page=1,
                section="Спецификация",
                article="KTL-1700",
                brand="KettlePro",
            )
        ]


def test_search_api_returns_results_and_validates_parameters() -> None:
    fragment_id = uuid4()
    document_id = uuid4()
    service = SearchServiceStub(fragment_id, document_id)
    app.dependency_overrides[get_search_service] = lambda: service

    with TestClient(app) as client:
        response = client.get(
            "/search",
            params={
                "q": "KTL-1700",
                "mode": "hybrid",
                "limit": 5,
                "min_score": 0.02,
                "document_id": str(document_id),
                "article": "ktl-1700",
                "brand": "kettlepro",
                "page": 1,
                "section": "спецификация",
            },
        )
        blank = client.get("/search", params={"q": "   "})
        invalid_limit = client.get("/search", params={"q": "query", "limit": 51})

    app.dependency_overrides.clear()
    assert response.status_code == 200
    assert response.json() == {
        "results": [
            {
                "fragment_id": str(fragment_id),
                "document_id": str(document_id),
                "position": 3,
                "text": "KTL-1700, мощность 2200 Вт",
                "score": 0.0325,
                "page": 1,
                "section": "Спецификация",
                "article": "KTL-1700",
                "brand": "KettlePro",
            }
        ]
    }
    assert service.calls == [
        {
            "query": "KTL-1700",
            "mode": SearchMode.HYBRID,
            "filters": SearchFilters(
                document_id=document_id,
                article="ktl-1700",
                brand="kettlepro",
                page=1,
                section="спецификация",
            ),
            "limit": 5,
            "min_score": 0.02,
        }
    ]
    assert blank.status_code == 422
    assert invalid_limit.status_code == 422
