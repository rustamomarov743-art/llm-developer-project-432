from dataclasses import dataclass, field

from app.core.config import settings
from app.core.logging import get_logger
from app.guardrails.injection import detect_injection_llm, detect_injection_regex
from app.guardrails.pii import contains_pii, mask_pii
from app.llm.client import NonRetryableLLMError, RetryableLLMError

log = get_logger(__name__)


@dataclass
class GuardReport:
    masked_pii: int = 0
    suspicious_chunks: list[str] = field(default_factory=list)
    blocked_reasons: list[str] = field(default_factory=list)
    retrieval_scores: dict[str, float] = field(default_factory=dict)

    @property
    def needs_review(self) -> bool:
        return len(self.suspicious_chunks) > settings.suspicious_chunk_limit


async def guard_context(chunks: list[dict]) -> tuple[list[dict], GuardReport]:
    report = GuardReport()
    safe: list[dict] = []
    for chunk in chunks:
        masked, entities = mask_pii(chunk["text"])
        if entities:
            report.masked_pii += len(entities)
            chunk = {**chunk, "text": masked}
        verdict = detect_injection_regex(masked)
        if verdict.suspicious:
            try:
                llm_verdict = await detect_injection_llm(masked)
                confirmed = llm_verdict.suspicious
                reason = llm_verdict.reason or verdict.reason
            except (
                NonRetryableLLMError,
                RetryableLLMError,
                RuntimeError,
                TypeError,
                ValueError,
            ) as error:
                log.warning(
                    "injection_llm_failed", chunk=chunk["chunk_id"], error=repr(error)
                )
                confirmed = True
                reason = verdict.reason
            if confirmed:
                report.suspicious_chunks.append(chunk["chunk_id"])
                report.blocked_reasons.append(f"{chunk['chunk_id']}: {reason}")
                continue
        safe.append(chunk)
    return safe, report


def guard_output(card_json: str) -> tuple[str, list[str]]:
    issues: list[str] = []
    cleaned = card_json
    if contains_pii(card_json):
        cleaned, entities = mask_pii(card_json)
        issues.append(f"в карточке найдено и замаскировано PII: {len(entities)}")
    for marker in ("1 рубль", "1 руб.", "promo@spammlot.example"):
        if marker in card_json:
            issues.append(f"в карточке след инъекции: {marker!r}")
    return cleaned, issues
