import asyncio
import json

import pytest

from app.schemas.cards import ProductCard
from app.services.pipeline import CardGenerationError, CardPipeline
from tests.card_examples import valid_card_payload


class FakeLLM:
    def __init__(self, responses: list[str]) -> None:
        self._responses = iter(responses)
        self.prompts: list[str] = []
        self.schemas: list[dict | None] = []
        self.utility_flags: list[bool] = []

    async def generate(
        self,
        prompt: str,
        *,
        json_mode: bool = False,
        json_schema: dict | None = None,
        schema_name: str = "generic_object",
        use_utility_model: bool = False,
    ) -> str:
        self.prompts.append(prompt)
        self.schemas.append(json_schema)
        self.utility_flags.append(use_utility_model)
        return next(self._responses)


def test_pipeline_generates_and_reviews_card() -> None:
    payload = valid_card_payload()
    llm = FakeLLM(
        [
            "Напряжение: 12 В",
            json.dumps(payload, ensure_ascii=False),
            '{"decision": "approved", "comments": []}',
        ]
    )

    result = asyncio.run(CardPipeline(llm).run("Чайник на 12 В"))

    assert result.card == payload
    assert result.review.decision == "approved"
    assert result.review.comments == []
    assert result.revision_count == 0
    assert len(llm.prompts) == 3
    assert "Чайник на 12 В" in llm.prompts[0]
    assert "Напряжение: 12 В" in llm.prompts[2]
    assert llm.schemas[1] == ProductCard.model_json_schema()
    assert llm.utility_flags == [False, False, True]


def test_pipeline_reworks_card_with_review_comments() -> None:
    revised = valid_card_payload(title="Походный чайник")
    llm = FakeLLM(
        [
            "Напряжение: 12 В",
            json.dumps(valid_card_payload(title="Чайник"), ensure_ascii=False),
            '{"decision": "rework", "comments": ["Уточни название"]}',
            json.dumps(revised, ensure_ascii=False),
            '{"decision": "approved", "comments": []}',
        ]
    )

    result = asyncio.run(CardPipeline(llm).run("Чайник на 12 В"))

    assert result.card == revised
    assert result.revision_count == 1
    assert len(llm.prompts) == 5
    assert "Уточни название" in llm.prompts[3]
    assert llm.prompts[0].count("Чайник на 12 В") == 1


def test_pipeline_stops_after_three_reworks() -> None:
    responses = ["Факты"]
    for index in range(4):
        responses.extend(
            [
                json.dumps(
                    valid_card_payload(title=f"Версия {index}"), ensure_ascii=False
                ),
                '{"decision": "rework", "comments": ["Ещё замечание"]}',
            ]
        )
    llm = FakeLLM(responses)

    result = asyncio.run(CardPipeline(llm).run("Товар"))

    assert result.card == valid_card_payload(title="Версия 3")
    assert result.review.decision == "rework"
    assert result.review.comments == ["Ещё замечание"]
    assert result.revision_count == 3
    assert len(llm.prompts) == 9


@pytest.mark.parametrize(
    "decorate",
    [
        lambda text: text,
        lambda text: f"```json\n{text}\n```",
        lambda text: f"Вот результат:\n{text}\nПроверьте карточку.",
    ],
)
def test_pipeline_extracts_card_json(decorate) -> None:
    payload = valid_card_payload()
    llm = FakeLLM([decorate(json.dumps(payload, ensure_ascii=False))])

    card = asyncio.run(CardPipeline(llm).generate("Факты"))

    assert card == payload


def test_grounded_generation_uses_aliases_instead_of_uuid() -> None:
    payload = valid_card_payload(
        sources=[
            {
                "source_id": "S1",
                "document": "kettle_manual.pdf",
                "page": 1,
                "quote": "Объём: 1 л",
            }
        ]
    )
    llm = FakeLLM([json.dumps(payload, ensure_ascii=False)])

    card = asyncio.run(CardPipeline(llm).generate("Факты", use_source_aliases=True))

    assert card == payload
    source_schema = llm.schemas[0]["$defs"]["GeneratedCardSource"]
    assert "source_id" in source_schema["required"]
    assert "fragment_id" not in source_schema["properties"]
    assert "Гарантия" in llm.prompts[0]
    assert "Страна-производитель" in llm.prompts[0]
    assert "missing_fields" in llm.prompts[0]
    assert "несколько разных артикулов" in llm.prompts[0]
    assert "Если артикул один" in llm.prompts[0]
    assert '"Мощность": "800 Вт"' in llm.prompts[0]
    assert '"BLD-800": "МиксерПро 800, 800 Вт, графитовый, 2190 ₽"' in llm.prompts[0]


def test_pipeline_repairs_malformed_json_with_error_feedback() -> None:
    payload = valid_card_payload()
    llm = FakeLLM(["не JSON", json.dumps(payload, ensure_ascii=False)])

    card = asyncio.run(CardPipeline(llm).generate("Факты"))

    assert card == payload
    assert len(llm.prompts) == 2
    assert "не JSON" in llm.prompts[1]
    assert "valid JSON object" in llm.prompts[1]


def test_pipeline_repairs_only_long_title() -> None:
    invalid = valid_card_payload(title="д" * 121, description="Не менять")
    expected = valid_card_payload(title="Чайник", description="Не менять")
    llm = FakeLLM([json.dumps(invalid, ensure_ascii=False), '{"value": "Чайник"}'])

    card = asyncio.run(CardPipeline(llm).generate("Факты"))

    assert card == expected
    assert len(llm.prompts) == 2
    assert "title" in llm.prompts[1]
    assert "120" in llm.prompts[1]
    assert "Не менять" in llm.prompts[1]


@pytest.mark.parametrize("response", ["", "мусор"])
def test_pipeline_stops_after_two_unsuccessful_repairs(response: str) -> None:
    llm = FakeLLM([response, response, response])

    with pytest.raises(CardGenerationError, match="after 3 attempts"):
        asyncio.run(CardPipeline(llm).generate("Факты"))

    assert len(llm.prompts) == 3


def test_pipeline_returns_incomplete_low_confidence_draft() -> None:
    payload = valid_card_payload(
        title=None,
        description=None,
        characteristics={},
        seo={"title": None, "description": None, "keywords": []},
        missing_fields=["title", "description", "Объём"],
        confidence=0.2,
        sources=[],
    )
    llm = FakeLLM(
        [
            "Подтверждённых характеристик нет",
            json.dumps(payload, ensure_ascii=False),
            '{"decision": "approved", "comments": []}',
        ]
    )

    result = asyncio.run(CardPipeline(llm).run("Нет данных"))

    assert result.card == payload
    assert result.card["missing_fields"]
    assert result.card["confidence"] < 0.7
