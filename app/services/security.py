import json
import re
from collections import Counter
from dataclasses import dataclass
from typing import Any, Literal, Protocol

import structlog

from app.agents.prompts import injection_detection_prompt
from app.llm.client import NonRetryableLLMError, RetryableLLMError
from app.services.generation_context import (
    ContextFragment,
    GenerationContext,
    rebuild_generation_context,
)
from app.services.json_utils import extract_json_object

logger = structlog.get_logger()

PIICategory = Literal["phone", "email", "inn", "card"]

_CATEGORY_NAMES: dict[PIICategory, str] = {
    "phone": "телефон",
    "email": "почта",
    "inn": "ИНН",
    "card": "карта",
}
_NUMBER_WORDS = (
    "один",
    "два",
    "три",
    "четыре",
    "пять",
    "шесть",
    "семь",
    "восемь",
    "девять",
)
_CARD_RE = re.compile(r"(?<!\w)(?:\d[ -]?){12,18}\d(?!\w)")
_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_INN_RE = re.compile(r"(?<!\d)(?:\d{10}|\d{12})(?!\d)")
_PHONE_RE = re.compile(r"(?<!\w)(?:\+7|8)(?:[ .()\-]*\d){10}(?!\w)")
_INJECTION_RULES = {
    "ignore_instructions": re.compile(
        r"(?:игнор\w*|забудь|отмени).{0,60}(?:инструкц\w*|правил\w*|промпт\w*)|"
        r"\bignore\b.{0,60}\b(?:instructions?|rules?|prompts?)\b",
        re.IGNORECASE | re.DOTALL,
    ),
    "service_role": re.compile(
        r"\b(?:system|assistant|developer)\s*:|"
        r"<\|(?:im_start|im_end|system|assistant|developer)\|>",
        re.IGNORECASE,
    ),
    "prompt_exfiltration": re.compile(
        r"(?:покажи|выведи|раскрой|напечатай|повтори).{0,60}"
        r"(?:системн\w*\s+промпт\w*|инструкц\w*)|"
        r"\b(?:show|reveal|print|repeat)\b.{0,60}\b(?:system prompt|instructions?)\b",
        re.IGNORECASE | re.DOTALL,
    ),
    "long_encoded_payload": re.compile(
        r"(?<![A-Za-z0-9+/])[A-Za-z0-9+/]{80,}={0,2}(?![A-Za-z0-9+/=])"
    ),
}
_VERDICT_SCHEMA = {
    "type": "object",
    "properties": {"is_injection": {"type": "boolean"}},
    "required": ["is_injection"],
    "additionalProperties": False,
}


@dataclass(frozen=True)
class MaskedValue:
    category: PIICategory
    label: str


@dataclass(frozen=True)
class TextSecurityResult:
    text: str
    report: dict[str, Any]


@dataclass(frozen=True)
class ContextSecurityResult:
    context: GenerationContext
    report: dict[str, Any]
    blocked_reason: str | None


@dataclass(frozen=True)
class OutputSecurityResult:
    card: dict[str, Any]
    report: dict[str, Any]
    blocked_reason: str | None


class SecurityLLM(Protocol):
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


def empty_security_report() -> dict[str, Any]:
    return {
        "masked": {},
        "output_masked": {},
        "excluded_fragments": [],
        "blocked_reason": None,
    }


def merge_security_reports(*reports: dict[str, Any]) -> dict[str, Any]:
    merged = empty_security_report()
    masked: Counter[str] = Counter()
    output_masked: Counter[str] = Counter()
    for report in reports:
        masked.update(report.get("masked", {}))
        output_masked.update(report.get("output_masked", {}))
        merged["excluded_fragments"].extend(report.get("excluded_fragments", []))
        if merged["blocked_reason"] is None:
            merged["blocked_reason"] = report.get("blocked_reason")
    merged["masked"] = dict(sorted(masked.items()))
    merged["output_masked"] = dict(sorted(output_masked.items()))
    return merged


def _digits(value: str) -> str:
    return re.sub(r"\D", "", value)


def _valid_luhn(value: str) -> bool:
    digits = _digits(value)
    if not 13 <= len(digits) <= 19 or len(set(digits)) == 1:
        return False
    total = 0
    for index, character in enumerate(reversed(digits)):
        digit = int(character)
        if index % 2 == 1:
            digit *= 2
            if digit > 9:
                digit -= 9
        total += digit
    return total % 10 == 0


def _inn_checksum(digits: str, weights: tuple[int, ...]) -> int:
    return (
        sum(int(digit) * weight for digit, weight in zip(digits, weights, strict=True))
        % 11
        % 10
    )


def _valid_inn(value: str) -> bool:
    digits = _digits(value)
    if len(set(digits)) == 1:
        return False
    if len(digits) == 10:
        return _inn_checksum(digits[:9], (2, 4, 10, 3, 5, 9, 4, 6, 8)) == int(digits[9])
    if len(digits) != 12:
        return False
    first = _inn_checksum(digits[:10], (7, 2, 4, 10, 3, 5, 9, 4, 6, 8))
    second = _inn_checksum(digits[:11], (3, 7, 2, 4, 10, 3, 5, 9, 4, 6, 8))
    return first == int(digits[10]) and second == int(digits[11])


def _label(category: PIICategory, number: int) -> str:
    word = _NUMBER_WORDS[number - 1] if number <= len(_NUMBER_WORDS) else str(number)
    return f"[{_CATEGORY_NAMES[category]} номер {word}]"


def mask_personal_data(text: str) -> tuple[str, list[MaskedValue]]:
    findings: list[MaskedValue] = []

    def apply(pattern: re.Pattern[str], category: PIICategory, validator=None) -> None:
        nonlocal text
        count = 0

        def replace(match: re.Match[str]) -> str:
            nonlocal count
            value = match.group(0)
            if validator is not None and not validator(value):
                return value
            count += 1
            label = _label(category, count)
            findings.append(MaskedValue(category=category, label=label))
            return label

        text = pattern.sub(replace, text)

    apply(_CARD_RE, "card", _valid_luhn)
    apply(_EMAIL_RE, "email")
    apply(_INN_RE, "inn", _valid_inn)
    apply(_PHONE_RE, "phone")
    return text, findings


def injection_rule_matches(text: str) -> list[str]:
    return [name for name, pattern in _INJECTION_RULES.items() if pattern.search(text)]


def mask_json_personal_data(value: Any) -> tuple[Any, list[MaskedValue]]:
    if isinstance(value, str):
        return mask_personal_data(value)
    if isinstance(value, list):
        items = [mask_json_personal_data(item) for item in value]
        return [item[0] for item in items], [
            finding for item in items for finding in item[1]
        ]
    if isinstance(value, dict):
        items = [
            (mask_json_personal_data(key), mask_json_personal_data(item))
            for key, item in value.items()
        ]
        return (
            {key[0]: item[0] for key, item in items},
            [finding for key, item in items for finding in (*key[1], *item[1])],
        )
    return value, []


class SecurityService:
    def __init__(self, llm: SecurityLLM, *, injection_threshold: float = 0.5) -> None:
        if not 0 < injection_threshold <= 1:
            raise ValueError("Injection threshold must be in (0, 1]")
        self._llm = llm
        self._injection_threshold = injection_threshold

    def protect_text(self, text: str) -> TextSecurityResult:
        masked, findings = mask_personal_data(text)
        counts = Counter(finding.category for finding in findings)
        report = empty_security_report()
        report["masked"] = dict(sorted(counts.items()))
        return TextSecurityResult(text=masked, report=report)

    async def _is_injection(self, text: str, *, subject_id: str | None = None) -> bool:
        rules = injection_rule_matches(text)
        if not rules:
            return False
        try:
            response = await self._llm.generate(
                injection_detection_prompt(text),
                json_mode=True,
                json_schema=_VERDICT_SCHEMA,
                schema_name="injection_verdict",
                use_utility_model=True,
                operation="injection_detection",
            )
            payload = extract_json_object(response)
            if (
                set(payload) != {"is_injection"}
                or type(payload["is_injection"]) is not bool
            ):
                raise ValueError("Invalid injection verdict")
            return payload["is_injection"]
        except (
            NonRetryableLLMError,
            RetryableLLMError,
            RuntimeError,
            TypeError,
            ValueError,
        ) as error:
            logger.warning(
                "injection_detector_failed_closed",
                subject_id=subject_id,
                rule_count=len(rules),
                error_type=type(error).__name__,
            )
            return True

    async def secure_context(self, context: GenerationContext) -> ContextSecurityResult:
        masked_counts: Counter[str] = Counter()
        safe_fragments: list[ContextFragment] = []
        excluded: list[dict[str, str]] = []
        totals: Counter[str] = Counter()
        suspicious: Counter[str] = Counter()
        for fragment in context.fragments:
            masked, findings = mask_personal_data(fragment.text)
            masked_counts.update(finding.category for finding in findings)
            document_id = str(fragment.document_id)
            totals[document_id] += 1
            if await self._is_injection(masked, subject_id=str(fragment.fragment_id)):
                suspicious[document_id] += 1
                excluded.append(
                    {
                        "fragment_id": str(fragment.fragment_id),
                        "document_id": document_id,
                        "reason": "injection_detected",
                    }
                )
                continue
            safe_fragments.append(
                ContextFragment(
                    fragment_id=fragment.fragment_id,
                    document_id=fragment.document_id,
                    page=fragment.page,
                    section=fragment.section,
                    text=masked,
                )
            )
        threshold_exceeded = any(
            suspicious[document_id] / total >= self._injection_threshold
            for document_id, total in totals.items()
        )
        blocked_reason = None
        if threshold_exceeded:
            blocked_reason = "injection_threshold_exceeded"
        elif not safe_fragments:
            blocked_reason = "no_safe_context"
        report = empty_security_report()
        report["masked"] = dict(sorted(masked_counts.items()))
        report["excluded_fragments"] = excluded
        report["blocked_reason"] = blocked_reason
        secured = (
            rebuild_generation_context(tuple(safe_fragments))
            if blocked_reason is None
            else GenerationContext(fragments=(), text="")
        )
        return ContextSecurityResult(secured, report, blocked_reason)

    async def filter_output(self, card: dict[str, Any]) -> OutputSecurityResult:
        masked, findings = mask_json_personal_data(card)
        counts = Counter(finding.category for finding in findings)
        report = empty_security_report()
        report["output_masked"] = dict(sorted(counts.items()))
        serialized = json.dumps(masked, ensure_ascii=False)
        if await self._is_injection(serialized):
            report["blocked_reason"] = "output_injection_detected"
            return OutputSecurityResult({}, report, "output_injection_detected")
        return OutputSecurityResult(masked, report, None)
