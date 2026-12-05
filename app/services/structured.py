from pydantic import ValidationError

from app.agents.prompts import fixer_agent, generator_agent
from app.core.config import settings
from app.core.logging import get_logger
from app.llm.client import run_agent
from app.schemas.cards import CardDraft
from app.services.json_utils import LLMJsonError, parse_llm_json

log = get_logger(__name__)


class CardValidationError(Exception):
    pass


async def validate_or_retry(prompt: str, feedback_prefix: str = "") -> CardDraft:
    current_prompt = feedback_prefix + prompt
    last_error: Exception | None = None
    for attempt in range(settings.max_fix_attempts + 1):
        output = await run_agent(generator_agent, current_prompt)
        if isinstance(output, CardDraft):
            return output
        try:
            return CardDraft.model_validate(parse_llm_json(output))
        except (LLMJsonError, ValidationError) as error:
            last_error = error
            log.warning(
                "card_validation_failed", attempt=attempt + 1, error=str(error)[:300]
            )
            current_prompt = (
                f"Твой предыдущий ответ невалиден. Ошибка валидации:\n{error}\n\n"
                "Исправь и верни СТРОГО валидный JSON карточки по контракту. "
                f"Предыдущий запрос:\n{current_prompt}"
            )
    raise CardValidationError(f"карточка не прошла валидацию: {last_error}")


async def regenerate_field(draft: CardDraft, field: str, error: str) -> CardDraft:
    prompt = (
        f"В черновике карточки поле {field!r} не прошло валидацию:\n{error}\n\n"
        "Текущий черновик (JSON):\n"
        + draft.model_dump_json(indent=2)
        + "\n\nПерегенерируй ТОЛЬКО это поле, остальное верни без изменений. "
        "Ответ — полный JSON карточки."
    )
    output = await run_agent(fixer_agent, prompt)
    if isinstance(output, CardDraft):
        return output
    return CardDraft.model_validate(parse_llm_json(output))


def confidence_gate(draft: CardDraft) -> str:
    return (
        "needs_review"
        if draft.confidence < settings.confidence_human_threshold
        else "done"
    )
