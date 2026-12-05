from uuid import UUID

import structlog
from temporalio import activity

from app.core.config import settings
from app.llm.client import LLMClient
from app.repositories.jobs import JobsRepository
from app.services.pipeline import CardPipeline, ReviewResult

logger = structlog.get_logger()
_pipeline: CardPipeline | None = None


def log_activity(event: str, stage: str) -> None:
    info = activity.info()
    logger.info(
        event,
        job_id=info.workflow_id.removeprefix("job-"),
        workflow_id=info.workflow_id,
        stage=stage,
    )


def pipeline() -> CardPipeline:
    global _pipeline
    if _pipeline is None:
        from openai import AsyncOpenAI

        provider = AsyncOpenAI(
            base_url=settings.llm_base_url,
            api_key=settings.llm_api_key,
            max_retries=0,
        )
        _pipeline = CardPipeline(LLMClient(settings, provider))
    return _pipeline


@activity.defn
async def extract_facts(text: str) -> str:
    log_activity("llm_activity_started", "extracting")
    result = await pipeline().extract(text)
    log_activity("llm_activity_completed", "extracting")
    return result


@activity.defn
async def generate_card(
    facts: str, current_card: dict | None, comments: list[str]
) -> dict:
    log_activity("llm_activity_started", "generating")
    result = await pipeline().generate(facts, current_card, comments)
    log_activity("llm_activity_completed", "generating")
    return result


@activity.defn
async def review_card(facts: str, card: dict) -> ReviewResult:
    log_activity("llm_activity_started", "reviewing")
    result = await pipeline().review(facts, card)
    log_activity("llm_activity_completed", "reviewing")
    return result


@activity.defn
def update_job_status(
    job_id: str,
    status: str,
    result: dict | None = None,
    review_comments: list[str] | None = None,
    error: str | None = None,
    revision_count: int | None = None,
) -> None:
    log_activity("job_status_update", status)
    JobsRepository().update(
        UUID(job_id),
        status,
        result=result,
        review_comments=review_comments,
        error=error,
        revision_count=revision_count,
    )
