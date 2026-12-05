import json
from copy import deepcopy
from dataclasses import dataclass, field
from typing import Any, Literal, Protocol

from pydantic import ValidationError

from app.agents.prompts import (
    card_repair_prompt,
    critic_agent,
    extraction_prompt,
    extractor_agent,
    field_repair_prompt,
    generation_prompt,
    review_prompt,
)
from app.llm.client import run_agent
from app.schemas.cards import (
    CardDraft,
    CritiqueReport,
    GeneratedProductCard,
    ProductCard,
    SupplierFacts,
)
from app.services.json_utils import (
    JSONExtractionError,
    extract_json_object,
    parse_llm_json,
)
from app.services.security import SecurityService, merge_security_reports
from app.services.structured import confidence_gate, validate_or_retry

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


async def extract(supplier_text: str) -> SupplierFacts:
    output = await run_agent(extractor_agent, supplier_text)
    if isinstance(output, SupplierFacts):
        return output
    return SupplierFacts.model_validate(parse_llm_json(output))


async def generate(
    facts: SupplierFacts, feedback: list[str] | None = None
) -> CardDraft:
    prompt = "Факты о товаре:\n" + facts.model_dump_json(indent=2)
    prefix = ""
    if feedback:
        prefix = (
            "Замечания критика, учти:\n"
            + "\n".join(f"- {issue}" for issue in feedback)
            + "\n\n"
        )
    return await validate_or_retry(prompt, feedback_prefix=prefix)


async def critique(facts: SupplierFacts, draft: CardDraft) -> CritiqueReport:
    prompt = (
        "Факты о товаре:\n"
        + facts.model_dump_json(indent=2)
        + "\n\nЧерновик карточки для проверки:\n"
        + draft.model_dump_json(indent=2)
    )
    output = await run_agent(critic_agent, prompt)
    if isinstance(output, CritiqueReport):
        return output
    return CritiqueReport.model_validate(parse_llm_json(output))


async def run_pipeline(supplier_text: str, max_attempts: int = 3):
    facts = await extract(supplier_text)
    feedback: list[str] = []
    attempts = 0
    draft = None
    verdict = "rejected"
    while attempts < max_attempts:
        attempts += 1
        draft = await generate(facts, feedback or None)
        report = await critique(facts, draft)
        if report.verdict == "approve":
            verdict = "approved"
            break
        feedback = report.issues
    status = confidence_gate(draft) if verdict == "approved" and draft else "rejected"
    return draft, attempts, verdict, status
