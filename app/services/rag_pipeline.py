from collections.abc import Mapping

from pydantic import ValidationError

from app.agents.prompts import (
    CONTEXT_INSTRUCTION,
    CRITIC_CONTRACT,
    context_generator_agent,
    critic_agent,
)
from app.core import db
from app.core.config import settings
from app.core.logging import get_logger
from app.guardrails import GuardReport, guard_context, guard_output
from app.llm.client import run_agent
from app.rag.context import build_context, context_chunk_ids
from app.rag.retrieval import search
from app.repositories import chunks as chunks_repo
from app.schemas.cards import CardDraft, CritiqueReport
from app.services.json_utils import LLMJsonError, parse_llm_json

log = get_logger(__name__)


class SourceValidationError(Exception):
    pass


async def retrieve_context_async(
    query: str, doc_ids: list[str] | None = None
) -> tuple[str, GuardReport]:
    if doc_ids:
        with db.connection() as conn:
            chunks = chunks_repo.get_chunks_by_doc_ids(conn, doc_ids)
        chunks, report = await guard_context(chunks)
        report.retrieval_scores = {}
        return build_context(chunks), report

    chunks = search(
        query,
        mode="hybrid",
        doc_ids=doc_ids,
        top_k=settings.generation_search_limit,
    )
    chunks, report = await guard_context(chunks)
    report.retrieval_scores = {
        chunk["chunk_id"]: chunk.get("score") or chunk.get("rrf_score")
        for chunk in chunks
    }
    return build_context(chunks), report


async def generate_from_context(
    context: str,
    feedback: list[str] | None = None,
    scores: dict[str, float] | None = None,
) -> CardDraft:
    prefix = ""
    if feedback:
        prefix = (
            "Замечания критика, учти:\n"
            + "\n".join(f"- {issue}" for issue in feedback)
            + "\n\n"
        )
    prompt = CONTEXT_INSTRUCTION + "\nКОНТЕКСТ:\n" + context
    allowed = context_chunk_ids(context)
    current_prompt = prefix + prompt
    last_error: Exception | None = None
    for attempt in range(settings.max_fix_attempts + 1):
        output = await run_agent(context_generator_agent, current_prompt)
        try:
            draft = _coerce_card(output)
            known = _validate_sources(draft, allowed)
            _enrich_sources(draft, known, scores or {})
            return draft
        except (LLMJsonError, ValidationError, SourceValidationError) as error:
            last_error = error
            log.warning("rag_card_invalid", attempt=attempt + 1, error=str(error)[:300])
            current_prompt = (
                f"Твой предыдущий ответ отклонён. Причина:\n{error}\n\n"
                "Исправь и верни валидный JSON карточки. Разрешённые chunk_id "
                f"для sources: {sorted(allowed)}. Исходный запрос:\n{current_prompt}"
            )
    raise SourceValidationError(f"карточка не прошла валидацию: {last_error}")


def _coerce_card(output) -> CardDraft:
    if isinstance(output, CardDraft):
        return output
    return CardDraft.model_validate(parse_llm_json(output))


def _validate_sources(draft: CardDraft, allowed: set[str]) -> dict[str, dict]:
    if not draft.sources:
        return {}
    claimed = {source.chunk_id for source in draft.sources}
    unknown = claimed - allowed
    if unknown:
        raise SourceValidationError(
            f"выдуманные источники (не было в контексте): {sorted(unknown)}"
        )
    with db.connection() as conn:
        known = chunks_repo.get_chunks_by_ids(conn, sorted(claimed))
    missing = claimed - set(known)
    if missing:
        raise SourceValidationError(f"источники не существуют в БД: {sorted(missing)}")
    return known


def _enrich_sources(
    draft: CardDraft, known: dict[str, dict], scores: dict[str, float]
) -> None:
    for source in draft.sources:
        info = known.get(source.chunk_id)
        if info is None:
            continue
        if not source.doc_id:
            source.doc_id = info["doc_id"]
        page = (info.get("metadata") or {}).get("page")
        if source.page is None and page is not None:
            source.page = int(page)
        if source.score is None:
            score = scores.get(source.chunk_id)
            if score is not None:
                source.score = round(float(score), 4)


def critic_prompt(context: str, draft: CardDraft) -> str:
    return (
        "Проверь черновик карточки против КОНТЕКСТА с источниками [chunk_id].\n"
        "Правила:\n"
        "1. title не длиннее 60 символов\n"
        "2. Характеристики подтверждаются контекстом\n"
        "3. description и benefits не содержат фактов вне контекста\n"
        "4. sources указывают на чанки, где данные реально есть\n"
        + CRITIC_CONTRACT
        + "\n\nКОНТЕКСТ:\n"
        + context
        + "\n\nЧерновик:\n"
        + draft.model_dump_json(indent=2)
    )


async def critique_with_context(context: str, draft: CardDraft) -> CritiqueReport:
    output = await run_agent(critic_agent, critic_prompt(context, draft))
    if isinstance(output, CritiqueReport):
        return output
    return CritiqueReport.model_validate(parse_llm_json(output))


def cited_chunk_texts(draft: CardDraft) -> dict[str, str]:
    ids = sorted({source.chunk_id for source in draft.sources})
    if not ids:
        return {}
    with db.connection() as conn:
        known = chunks_repo.get_chunks_by_ids(conn, ids)
    return {chunk_id: chunk["text"] for chunk_id, chunk in known.items()}


def decide_status(
    draft: CardDraft | None,
    verdict: str,
    guard_report: GuardReport,
    chunk_texts: Mapping[str, str] | None = None,
) -> str:
    if draft is None or verdict != "approved":
        return "rejected"
    coverage = draft.derived_source_coverage(chunk_texts)
    if (
        not draft.sources
        or guard_report.needs_review
        or coverage < settings.source_coverage_threshold
        or draft.confidence < settings.confidence_human_threshold
    ):
        return "needs_review"
    return "done"


async def run_rag_pipeline(
    query: str,
    doc_ids: list[str] | None = None,
    max_attempts: int | None = None,
    context: str | None = None,
    guard_report: GuardReport | None = None,
):
    rounds = settings.max_pipeline_rounds if max_attempts is None else max_attempts
    if context is None or guard_report is None:
        context, guard_report = await retrieve_context_async(query, doc_ids)
    feedback: list[str] = []
    attempts = 0
    draft = None
    verdict = "rejected"
    while attempts < rounds:
        attempts += 1
        draft = await generate_from_context(
            context, feedback or None, guard_report.retrieval_scores
        )
        report = await critique_with_context(context, draft)
        if report.verdict == "approve":
            verdict = "approved"
            break
        feedback = report.issues

    if verdict == "approved" and draft is not None:
        cleaned, issues = guard_output(draft.model_dump_json())
        if issues:
            log.warning("guard_output_issues", issues=issues)
        draft = CardDraft.model_validate_json(cleaned)

    status = decide_status(
        draft,
        verdict,
        guard_report,
        cited_chunk_texts(draft)
        if draft is not None and verdict == "approved"
        else None,
    )
    return draft, attempts, verdict, status, guard_report
