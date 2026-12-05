import asyncio
import json
import random
import time
from uuid import UUID

import structlog
from openai import APIConnectionError, APIStatusError, APITimeoutError, AsyncOpenAI

from app.core.config import Settings, settings
from app.llm.cost import calculate_cost
from app.repositories.llm_calls import LLMCallsRepository

logger = structlog.get_logger()


class RetryableLLMError(Exception):
    pass


class LLMTimeoutError(RetryableLLMError):
    pass


class NonRetryableLLMError(Exception):
    pass


class LLMClient:
    def __init__(
        self,
        settings: Settings,
        provider: AsyncOpenAI,
        calls: LLMCallsRepository | None = None,
    ) -> None:
        self._settings = settings
        self._provider = provider
        self._calls = calls

    async def generate(
        self,
        prompt: str,
        *,
        json_mode: bool = False,
        json_schema: dict | None = None,
        schema_name: str = "generic_object",
        use_utility_model: bool = False,
        operation: str = "generation",
    ) -> str:
        model = (
            self._settings.llm_utility_model
            if use_utility_model
            else self._settings.llm_model
        )
        input_price = (
            self._settings.llm_utility_input_price_per_million
            if use_utility_model
            else self._settings.llm_input_price_per_million
        )
        output_price = (
            self._settings.llm_utility_output_price_per_million
            if use_utility_model
            else self._settings.llm_output_price_per_million
        )
        schema = json_schema or {"type": "object"}
        options = {}
        if json_mode and self._settings.llm_strict_schema:
            options["response_format"] = {
                "type": "json_schema",
                "json_schema": {
                    "name": schema_name,
                    "strict": True,
                    "schema": schema,
                },
            }
        elif json_mode:
            options["response_format"] = {"type": "json_object"}
        content = prompt
        if json_schema is not None:
            serialized_schema = json.dumps(json_schema, ensure_ascii=False)
            content += f"\nСоблюдай JSON Schema:\n{serialized_schema}"
        for attempt in range(self._settings.llm_max_attempts):
            started = time.monotonic()
            try:
                response = await self._provider.chat.completions.create(
                    model=model,
                    messages=[{"role": "user", "content": content}],
                    timeout=self._settings.llm_timeout_seconds,
                    **options,
                )
                duration_seconds = time.monotonic() - started
                if self._calls is not None:
                    if response.usage is None:
                        raise NonRetryableLLMError(
                            "Model response did not include token usage"
                        )
                    context = structlog.contextvars.get_contextvars()
                    job_id = context.get("job_id")
                    self._calls.record(
                        job_id=UUID(str(job_id)) if job_id is not None else None,
                        request_id=context.get("request_id"),
                        model=response.model,
                        input_tokens=response.usage.prompt_tokens,
                        output_tokens=response.usage.completion_tokens,
                        cost=calculate_cost(
                            input_tokens=response.usage.prompt_tokens,
                            output_tokens=response.usage.completion_tokens,
                            input_price_per_million=input_price,
                            output_price_per_million=output_price,
                        ),
                        duration_ms=max(0, round(duration_seconds * 1000)),
                        operation=operation,
                    )
                logger.info(
                    "llm_request_succeeded",
                    model=model,
                    attempt=attempt + 1,
                    duration_seconds=duration_seconds,
                )
                return response.choices[0].message.content or ""
            except APIStatusError as error:
                retryable = error.status_code in {408, 429} or error.status_code >= 500
                logger.warning(
                    "llm_request_failed",
                    model=model,
                    attempt=attempt + 1,
                    error_type=type(error).__name__,
                    retryable=retryable,
                )
                if not retryable:
                    raise NonRetryableLLMError(
                        "Model provider rejected the request"
                    ) from error
                if attempt + 1 == self._settings.llm_max_attempts:
                    message = f"Model request failed after {attempt + 1} attempts"
                    raise RetryableLLMError(message) from error
                delay_cap = min(
                    self._settings.llm_retry_max_delay_seconds,
                    self._settings.llm_retry_initial_delay_seconds * (2**attempt),
                )
                await asyncio.sleep(random.uniform(0, delay_cap))
            except APITimeoutError as error:
                logger.warning(
                    "llm_request_failed",
                    model=model,
                    attempt=attempt + 1,
                    error_type=type(error).__name__,
                    retryable=True,
                )
                if attempt + 1 == self._settings.llm_max_attempts:
                    raise LLMTimeoutError("Model request timed out") from error
                delay_cap = min(
                    self._settings.llm_retry_max_delay_seconds,
                    self._settings.llm_retry_initial_delay_seconds * (2**attempt),
                )
                await asyncio.sleep(random.uniform(0, delay_cap))
            except APIConnectionError as error:
                logger.warning(
                    "llm_request_failed",
                    model=model,
                    attempt=attempt + 1,
                    error_type=type(error).__name__,
                    retryable=True,
                )
                if attempt + 1 == self._settings.llm_max_attempts:
                    message = f"Model request failed after {attempt + 1} attempts"
                    raise RetryableLLMError(message) from error
                delay_cap = min(
                    self._settings.llm_retry_max_delay_seconds,
                    self._settings.llm_retry_initial_delay_seconds * (2**attempt),
                )
                await asyncio.sleep(random.uniform(0, delay_cap))

        raise RuntimeError("unreachable")


Runner = None


def setup_llm() -> None:
    return None


def _retryable(error: Exception) -> bool:
    if isinstance(error, (APIConnectionError, APITimeoutError)):
        return True
    if isinstance(error, APIStatusError):
        return error.status_code == 429 or error.status_code >= 500
    return False


def _log_call(agent, result, started: float) -> None:
    logger.info(
        "llm_agent_succeeded",
        agent=agent.name,
        duration_seconds=time.monotonic() - started,
    )


def _log_failure(agent, error: Exception, started: float, attempt: int) -> None:
    logger.warning(
        "llm_agent_failed",
        agent=agent.name,
        attempt=attempt,
        duration_seconds=time.monotonic() - started,
        error_type=type(error).__name__,
    )


async def run_agent(agent, prompt: str):
    if Runner is None:
        raise RuntimeError("Agent runner is not configured")
    setup_llm()
    for attempt in range(1, settings.llm_max_retries + 1):
        started = time.monotonic()
        try:
            result = await asyncio.wait_for(
                Runner.run(agent, prompt), timeout=settings.llm_timeout_s
            )
            _log_call(agent, result, started)
            return result.final_output
        except Exception as error:
            if attempt == settings.llm_max_retries or not _retryable(error):
                _log_failure(agent, error, started, attempt)
                raise
            delay = min(2**attempt * 0.5, 8.0) * (1 + random.random() * 0.25)
            await asyncio.sleep(delay)
