from functools import lru_cache
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException
from openai import AsyncOpenAI

from app.core.config import settings
from app.llm.client import (
    LLMClient,
    LLMTimeoutError,
    NonRetryableLLMError,
    RetryableLLMError,
)
from app.repositories.llm_calls import LLMCallsRepository
from app.schemas.jobs import GenerateRequest
from app.services.pipeline import (
    CardGenerationError,
    CardPipeline,
    PipelineResult,
    SecurityBlockedError,
)

router = APIRouter()


@lru_cache
def get_pipeline() -> CardPipeline:
    provider = AsyncOpenAI(
        base_url=settings.llm_base_url,
        api_key=settings.llm_api_key,
        max_retries=0,
    )
    return CardPipeline(LLMClient(settings, provider, LLMCallsRepository()))


@router.post("/generate")
async def generate(
    request: GenerateRequest,
    pipeline: Annotated[CardPipeline, Depends(get_pipeline)],
) -> PipelineResult:
    try:
        assert request.text is not None
        return await pipeline.run(request.text)
    except LLMTimeoutError:
        raise HTTPException(504, "Model request timed out") from None
    except RetryableLLMError:
        raise HTTPException(503, "Model temporarily unavailable") from None
    except NonRetryableLLMError:
        raise HTTPException(502, "Model rejected the request") from None
    except CardGenerationError:
        raise HTTPException(502, "Model returned an invalid card") from None
    except SecurityBlockedError:
        raise HTTPException(422, "Generation blocked by security filter") from None
