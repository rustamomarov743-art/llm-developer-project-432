import asyncio
import json

import httpx
import pytest
from openai import AsyncOpenAI

from app.core.config import Settings
from app.llm.client import (
    LLMClient,
    LLMTimeoutError,
    NonRetryableLLMError,
    RetryableLLMError,
)
from app.schemas.cards import ProductCard


def test_generate_returns_model_text() -> None:
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(
            200,
            json={
                "id": "chat-1",
                "object": "chat.completion",
                "created": 1,
                "model": "test-model",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": "Готово"},
                        "finish_reason": "stop",
                    }
                ],
            },
        )

    async def scenario() -> None:
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
            provider = AsyncOpenAI(
                api_key="test",
                base_url="http://lm-studio.test/v1",
                max_retries=0,
                http_client=http,
            )
            client = LLMClient(
                Settings(
                    llm_model="test-model",
                    llm_retry_initial_delay_seconds=0,
                    llm_retry_max_delay_seconds=0,
                ),
                provider=provider,
            )

            assert await client.generate("Извлеки факты") == "Готово"

    asyncio.run(scenario())

    payload = json.loads(requests[0].content)
    assert payload["model"] == "test-model"
    assert payload["messages"] == [{"role": "user", "content": "Извлеки факты"}]


def test_generate_passes_strict_json_schema() -> None:
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(
            200,
            json={
                "id": "chat-json",
                "object": "chat.completion",
                "created": 1,
                "model": "test-model",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": '{"ok": true}'},
                        "finish_reason": "stop",
                    }
                ],
            },
        )

    async def scenario() -> None:
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
            provider = AsyncOpenAI(
                api_key="test",
                base_url="http://lm-studio.test/v1",
                max_retries=0,
                http_client=http,
            )
            client = LLMClient(Settings(), provider=provider)

            schema = ProductCard.model_json_schema()
            assert (
                await client.generate(
                    "JSON",
                    json_mode=True,
                    json_schema=schema,
                    schema_name="product_card",
                )
                == '{"ok": true}'
            )

    asyncio.run(scenario())

    payload = json.loads(requests[0].content)
    schema = ProductCard.model_json_schema()
    assert payload["response_format"] == {
        "type": "json_schema",
        "json_schema": {
            "name": "product_card",
            "strict": True,
            "schema": schema,
        },
    }
    assert payload["messages"] == [
        {
            "role": "user",
            "content": (
                f"JSON\nСоблюдай JSON Schema:\n{json.dumps(schema, ensure_ascii=False)}"
            ),
        }
    ]


def test_generate_uses_textual_schema_when_strict_mode_is_disabled() -> None:
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(
            200,
            json={
                "id": "chat-json-fallback",
                "object": "chat.completion",
                "created": 1,
                "model": "test-model",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": '{"ok": true}'},
                        "finish_reason": "stop",
                    }
                ],
            },
        )

    async def scenario() -> None:
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
            provider = AsyncOpenAI(
                api_key="test",
                base_url="http://lm-studio.test/v1",
                max_retries=0,
                http_client=http,
            )
            client = LLMClient(Settings(llm_strict_schema=False), provider=provider)

            await client.generate(
                "JSON",
                json_mode=True,
                json_schema=ProductCard.model_json_schema(),
                schema_name="product_card",
            )

    asyncio.run(scenario())

    payload = json.loads(requests[0].content)
    assert payload["response_format"] == {"type": "json_object"}
    assert "JSON Schema" in payload["messages"][0]["content"]


def test_generate_retries_rate_limit() -> None:
    attempts = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            return httpx.Response(429, json={"error": {"message": "busy"}})
        return httpx.Response(
            200,
            json={
                "id": "chat-2",
                "object": "chat.completion",
                "created": 1,
                "model": "test-model",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": "После повтора"},
                        "finish_reason": "stop",
                    }
                ],
            },
        )

    async def scenario() -> None:
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
            provider = AsyncOpenAI(
                api_key="test",
                base_url="http://lm-studio.test/v1",
                max_retries=0,
                http_client=http,
            )
            client = LLMClient(
                Settings(
                    llm_model="test-model",
                    llm_retry_initial_delay_seconds=0,
                    llm_retry_max_delay_seconds=0,
                ),
                provider=provider,
            )

            assert await client.generate("Повтори") == "После повтора"

    asyncio.run(scenario())

    assert attempts == 2


def test_generate_does_not_retry_bad_request() -> None:
    attempts = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        return httpx.Response(400, json={"error": {"message": "bad request"}})

    async def scenario() -> None:
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
            provider = AsyncOpenAI(
                api_key="test",
                base_url="http://lm-studio.test/v1",
                max_retries=0,
                http_client=http,
            )
            client = LLMClient(Settings(), provider=provider)

            with pytest.raises(NonRetryableLLMError, match="rejected"):
                await client.generate("Не повторять")

    asyncio.run(scenario())

    assert attempts == 1


def test_generate_stops_after_configured_attempts() -> None:
    attempts = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        return httpx.Response(500, json={"error": {"message": "broken"}})

    async def scenario() -> None:
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
            provider = AsyncOpenAI(
                api_key="test",
                base_url="http://lm-studio.test/v1",
                max_retries=0,
                http_client=http,
            )
            client = LLMClient(
                Settings(
                    llm_max_attempts=3,
                    llm_retry_initial_delay_seconds=0,
                    llm_retry_max_delay_seconds=0,
                ),
                provider=provider,
            )

            with pytest.raises(RetryableLLMError, match="after 3 attempts"):
                await client.generate("Исчерпай попытки")

    asyncio.run(scenario())

    assert attempts == 3


def test_generate_classifies_timeout() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("slow", request=request)

    async def scenario() -> None:
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
            provider = AsyncOpenAI(
                api_key="test",
                base_url="http://lm-studio.test/v1",
                max_retries=0,
                http_client=http,
            )
            client = LLMClient(Settings(llm_max_attempts=1), provider=provider)

            with pytest.raises(LLMTimeoutError, match="timed out"):
                await client.generate("Таймаут")

    asyncio.run(scenario())


def test_generate_retries_connection_error() -> None:
    attempts = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise httpx.ConnectError("offline", request=request)
        return httpx.Response(
            200,
            json={
                "id": "chat-3",
                "object": "chat.completion",
                "created": 1,
                "model": "test-model",
                "choices": [
                    {
                        "index": 0,
                        "message": {
                            "role": "assistant",
                            "content": "Соединение восстановлено",
                        },
                        "finish_reason": "stop",
                    }
                ],
            },
        )

    async def scenario() -> None:
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
            provider = AsyncOpenAI(
                api_key="test",
                base_url="http://lm-studio.test/v1",
                max_retries=0,
                http_client=http,
            )
            client = LLMClient(
                Settings(
                    llm_retry_initial_delay_seconds=0,
                    llm_retry_max_delay_seconds=0,
                ),
                provider=provider,
            )

            assert await client.generate("Проверь сеть") == "Соединение восстановлено"

    asyncio.run(scenario())

    assert attempts == 2
