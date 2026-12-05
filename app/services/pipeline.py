import json
from dataclasses import dataclass
from typing import Literal, Protocol

from app.agents.prompts import extraction_prompt, generation_prompt, review_prompt


class LLM(Protocol):
    async def generate(self, prompt: str, *, json_mode: bool = False) -> str: ...


@dataclass
class ReviewResult:
    decision: Literal["approved", "rework"]
    comments: list[str]


@dataclass
class PipelineResult:
    card: dict
    review: ReviewResult
    revision_count: int


class CardPipeline:
    def __init__(self, llm: LLM) -> None:
        self._llm = llm

    async def extract(self, text: str) -> str:
        return await self._llm.generate(extraction_prompt(text))

    async def generate(
        self,
        facts: str,
        current_card: dict | None = None,
        comments: list[str] | None = None,
    ) -> dict:
        response = await self._llm.generate(
            generation_prompt(facts, current_card, comments), json_mode=True
        )
        card = json.loads(response)
        if not isinstance(card, dict):
            raise TypeError("Card must be a JSON object")
        return card

    async def review(self, facts: str, card: dict) -> ReviewResult:
        response = await self._llm.generate(review_prompt(facts, card), json_mode=True)
        payload = json.loads(response)
        review = ReviewResult(**payload)
        if review.decision not in {"approved", "rework"}:
            raise ValueError("Unknown review decision")
        return review

    async def run(self, text: str) -> PipelineResult:
        facts = await self.extract(text)
        card = await self.generate(facts)
        revision_count = 0
        while True:
            review = await self.review(facts, card)
            if review.decision == "approved" or revision_count == 3:
                return PipelineResult(card, review, revision_count)
            revision_count += 1
            card = await self.generate(facts, card, review.comments)
