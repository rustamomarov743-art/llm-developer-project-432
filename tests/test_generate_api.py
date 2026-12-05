import json

import pytest
from fastapi.testclient import TestClient

from app.llm.client import LLMTimeoutError, NonRetryableLLMError, RetryableLLMError
from app.main import app
from app.routers.generate import get_pipeline
from app.services.pipeline import (
    CardGenerationError,
    CardPipeline,
    PipelineResult,
    ReviewResult,
)
from tests.card_examples import valid_card_payload


class PipelineStub:
    async def run(self, text: str) -> PipelineResult:
        assert text == "Чайник на 12 В"
        return PipelineResult(
            card=valid_card_payload(),
            review=ReviewResult(decision="approved", comments=[]),
            revision_count=0,
        )


def test_synchronous_generation_returns_card() -> None:
    app.dependency_overrides[get_pipeline] = lambda: PipelineStub()

    with TestClient(app) as client:
        response = client.post("/generate", json={"text": "Чайник на 12 В"})

    app.dependency_overrides.clear()
    assert response.status_code == 200
    assert response.json() == {
        "card": valid_card_payload(),
        "review": {"decision": "approved", "comments": []},
        "revision_count": 0,
    }


@pytest.mark.parametrize(
    ("error", "status_code"),
    [
        (LLMTimeoutError("secret"), 504),
        (RetryableLLMError("secret"), 503),
        (NonRetryableLLMError("secret"), 502),
        (CardGenerationError("secret"), 502),
    ],
)
def test_synchronous_generation_maps_provider_errors(
    error: Exception, status_code: int
) -> None:
    class FailingPipeline:
        async def run(self, text: str) -> PipelineResult:
            raise error

    app.dependency_overrides[get_pipeline] = lambda: FailingPipeline()

    with TestClient(app, raise_server_exceptions=False) as client:
        response = client.post("/generate", json={"text": "Товар"})

    app.dependency_overrides.clear()
    assert response.status_code == status_code
    assert "secret" not in response.text


def test_synchronous_generation_returns_incomplete_low_confidence_draft() -> None:
    payload = valid_card_payload(
        title=None,
        description=None,
        characteristics={},
        seo={"title": None, "description": None, "keywords": []},
        missing_fields=["title", "description", "Объём"],
        confidence=0.2,
        sources=[],
    )

    class SparsePipelineLLM:
        def __init__(self) -> None:
            self.responses = iter(
                [
                    "Подтверждённых характеристик нет",
                    json.dumps(payload, ensure_ascii=False),
                    '{"decision": "approved", "comments": []}',
                ]
            )

        async def generate(self, prompt: str, **kwargs) -> str:
            return next(self.responses)

    app.dependency_overrides[get_pipeline] = lambda: CardPipeline(SparsePipelineLLM())

    with TestClient(app) as client:
        response = client.post("/generate", json={"text": "Нет данных"})

    app.dependency_overrides.clear()
    assert response.status_code == 200
    card = response.json()["card"]
    assert card == payload
    assert card["missing_fields"]
    assert card["confidence"] < 0.7
