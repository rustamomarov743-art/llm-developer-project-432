import asyncio
import random
import time

import structlog
from openai import APIConnectionError, APIStatusError, APITimeoutError, AsyncOpenAI

from app.core.config import Settings

logger = structlog.get_logger()


class RetryableLLMError(Exception):
    pass


class LLMTimeoutError(RetryableLLMError):
    pass


class NonRetryableLLMError(Exception):
    pass


class LLMClient:
    def __init__(self, settings: Settings, provider: AsyncOpenAI) -> None:
        self._settings = settings
        self._provider = provider

    async def generate(self, prompt: str, *, json_mode: bool = False) -> str:
        options = (
            {
                "response_format": {
                    "type": "json_schema",
                    "json_schema": {
                        "name": "generic_object",
                        "strict": True,
                        "schema": {"type": "object"},
                    },
                }
            }
            if json_mode
            else {}
        )
        for attempt in range(self._settings.llm_max_attempts):
            started = time.monotonic()
            try:
                response = await self._provider.chat.completions.create(
                    model=self._settings.llm_model,
                    messages=[{"role": "user", "content": prompt}],
                    timeout=self._settings.llm_timeout_seconds,
                    **options,
                )
                logger.info(
                    "llm_request_succeeded",
                    model=self._settings.llm_model,
                    attempt=attempt + 1,
                    duration_seconds=time.monotonic() - started,
                )
                return response.choices[0].message.content or ""
            except APIStatusError as error:
                retryable = error.status_code in {408, 429} or error.status_code >= 500
                logger.warning(
                    "llm_request_failed",
                    model=self._settings.llm_model,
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
                    model=self._settings.llm_model,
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
                    model=self._settings.llm_model,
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
