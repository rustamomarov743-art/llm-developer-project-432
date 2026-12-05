import json
import re
from typing import Any


class JSONExtractionError(ValueError):
    pass


def _as_object(payload: Any) -> dict:
    if not isinstance(payload, dict):
        raise JSONExtractionError("Model response must contain a JSON object")
    return payload


def extract_json_object(response: str) -> dict:
    if not response.strip():
        raise JSONExtractionError("Model returned an empty response")

    try:
        return _as_object(json.loads(response))
    except json.JSONDecodeError:
        pass

    fence = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", response.strip(), re.DOTALL)
    if fence is not None:
        try:
            return _as_object(json.loads(fence.group(1)))
        except json.JSONDecodeError as error:
            raise JSONExtractionError("Model returned malformed fenced JSON") from error

    decoder = json.JSONDecoder()
    start = response.find("{")
    while start >= 0:
        try:
            payload, _ = decoder.raw_decode(response, start)
            return _as_object(payload)
        except json.JSONDecodeError:
            start = response.find("{", start + 1)

    raise JSONExtractionError("Model response does not contain a valid JSON object")


LLMJsonError = JSONExtractionError
parse_llm_json = extract_json_object
