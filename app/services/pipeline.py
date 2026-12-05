import json
from copy import deepcopy
from dataclasses import dataclass, field
from typing import Any, Literal, Protocol

from pydantic import ValidationError

from app.agents.prompts import (
    card_repair_prompt,
    extraction_prompt,
    field_repair_prompt,
    generation_prompt,
    review_prompt,
)
from app.schemas.cards import GeneratedProductCard, ProductCard
from app.services.json_utils import JSONExtractionError, extract_json_object
from app.services.security import SecurityService, merge_security_reports

FIELD_REPAIR_SCHEMA = {
    "type": "object",
    "properties": {"value": {}},
    "required": ["value"],
    "additionalProperties": False,
}


class LLM(Protocol):
    async def generate(
        self,
        prompt: str,
        *,
        json_mode: bool = False,
        json_schema: dict | None = None,
        schema_name: str = "generic_object",
        use_utility_model: bool = False,
        operation: str = "generation",
    ) -> str: ...


class CardGenerationError(Exception):
    pass


class SecurityBlockedError(Exception):
    def __init__(self, report: dict) -> None:
        super().__init__("Generation blocked by security filter")
        self.report = report


def single_error_path(error: ValidationError) -> tuple[str | int, ...] | None:
    errors = error.errors()
    if len(errors) != 1 or not errors[0]["loc"]:
        return None
    return tuple(errors[0]["loc"])


def replace_field(card: dict, path: tuple[str | int, ...], value: Any) -> None:
    target = card
    for part in path[:-1]:
        target = target[part]
    target[path[-1]] = value


@dataclass
class ReviewResult:
    decision: Literal["approved", "rework"]
    comments: list[str]


@dataclass
class PipelineResult:
    card: dict
    review: ReviewResult
    revision_count: int
    security_report: dict = field(default_factory=dict)


class CardPipeline:
    def __init__(self, llm: LLM) -> None:
        self._llm = llm
        self._security = SecurityService(llm)

    async def extract(self, text: str) -> str:
        return await self._llm.generate(extraction_prompt(text))

    async def generate(
        self,
        facts: str,
        current_card: dict | None = None,
        comments: list[str] | None = None,
        use_source_aliases: bool = False,
    ) -> dict:
        prompt = generation_prompt(
            facts, current_card, comments, use_source_aliases=use_source_aliases
        )
        draft = current_card
        repair_path: tuple[str | int, ...] | None = None
        card_model = GeneratedProductCard if use_source_aliases else ProductCard
        for attempt in range(3):
            schema = (
                card_model.model_json_schema()
                if repair_path is None
                else FIELD_REPAIR_SCHEMA
            )
            schema_name = "product_card" if repair_path is None else "field_repair"
            response = await self._llm.generate(
                prompt,
                json_mode=True,
                json_schema=schema,
                schema_name=schema_name,
            )
            try:
                payload = extract_json_object(response)
                if repair_path is None:
                    draft = payload
                else:
                    if set(payload) != {"value"}:
                        message = "Field repair must return only a value"
                        raise JSONExtractionError(message)
                    if draft is None:
                        raise JSONExtractionError("Missing draft for field repair")
                    draft = deepcopy(draft)
                    replace_field(draft, repair_path, payload["value"])
                return card_model.model_validate(draft).model_dump(mode="json")
            except (JSONExtractionError, ValidationError) as error:
                if attempt == 2:
                    message = "Model returned an invalid card after 3 attempts"
                    raise CardGenerationError(message) from error
                repair_path = (
                    single_error_path(error)
                    if isinstance(error, ValidationError)
                    else None
                )
                if repair_path is not None:
                    if draft is None:
                        raise CardGenerationError("Missing draft for field repair")
                    prompt = field_repair_prompt(facts, draft, repair_path, str(error))
                else:
                    prompt = card_repair_prompt(facts, draft, response, str(error))
        raise RuntimeError("unreachable")

    async def review(self, facts: str, card: dict) -> ReviewResult:
        response = await self._llm.generate(
            review_prompt(facts, card), json_mode=True, use_utility_model=True
        )
        payload = json.loads(response)
        review = ReviewResult(**payload)
        if review.decision not in {"approved", "rework"}:
            raise ValueError("Unknown review decision")
        return review

    async def run(self, text: str) -> PipelineResult:
        protected = self._security.protect_text(text)
        security_report = protected.report
        facts = await self.extract(protected.text)
        card = await self.generate(facts)
        revision_count = 0
        while True:
            filtered = await self._security.filter_output(card)
            security_report = merge_security_reports(security_report, filtered.report)
            if filtered.blocked_reason is not None:
                raise SecurityBlockedError(security_report)
            card = filtered.card
            review = await self.review(facts, card)
            if review.decision == "approved" or revision_count == 3:
                return PipelineResult(card, review, revision_count, security_report)
            revision_count += 1
            card = await self.generate(facts, card, review.comments)
