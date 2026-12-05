import asyncio

from app.services.pipeline import CardPipeline


class FakeLLM:
    def __init__(self, responses: list[str]) -> None:
        self._responses = iter(responses)
        self.prompts: list[str] = []

    async def generate(self, prompt: str, *, json_mode: bool = False) -> str:
        self.prompts.append(prompt)
        return next(self._responses)


def test_pipeline_generates_and_reviews_card() -> None:
    llm = FakeLLM(
        [
            "Напряжение: 12 В",
            '{"title": "Походный чайник"}',
            '{"decision": "approved", "comments": []}',
        ]
    )

    result = asyncio.run(CardPipeline(llm).run("Чайник на 12 В"))

    assert result.card == {"title": "Походный чайник"}
    assert result.review.decision == "approved"
    assert result.review.comments == []
    assert result.revision_count == 0
    assert len(llm.prompts) == 3
    assert "Чайник на 12 В" in llm.prompts[0]
    assert "Напряжение: 12 В" in llm.prompts[2]


def test_pipeline_reworks_card_with_review_comments() -> None:
    llm = FakeLLM(
        [
            "Напряжение: 12 В",
            '{"title": "Чайник"}',
            '{"decision": "rework", "comments": ["Уточни название"]}',
            '{"title": "Походный чайник"}',
            '{"decision": "approved", "comments": []}',
        ]
    )

    result = asyncio.run(CardPipeline(llm).run("Чайник на 12 В"))

    assert result.card == {"title": "Походный чайник"}
    assert result.revision_count == 1
    assert len(llm.prompts) == 5
    assert "Уточни название" in llm.prompts[3]
    assert llm.prompts[0].count("Чайник на 12 В") == 1


def test_pipeline_stops_after_three_reworks() -> None:
    responses = ["Факты"]
    for index in range(4):
        responses.extend(
            [
                f'{{"title": "Версия {index}"}}',
                '{"decision": "rework", "comments": ["Ещё замечание"]}',
            ]
        )
    llm = FakeLLM(responses)

    result = asyncio.run(CardPipeline(llm).run("Товар"))

    assert result.card == {"title": "Версия 3"}
    assert result.review.decision == "rework"
    assert result.review.comments == ["Ещё замечание"]
    assert result.revision_count == 3
    assert len(llm.prompts) == 9
