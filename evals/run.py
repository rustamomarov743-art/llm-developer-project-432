import argparse
import asyncio
import hashlib
import json
import uuid
from dataclasses import asdict
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path
from typing import Any

import structlog
from openai import AsyncOpenAI

from app.core.config import settings
from app.core.db import close_pool, open_pool
from app.core.logging import setup_logging
from app.llm.client import LLMClient
from app.repositories.documents import DocumentsRepository
from app.repositories.fragments import FragmentsRepository
from app.repositories.jobs import Job, JobsRepository
from app.repositories.llm_calls import LLMCallsRepository
from app.temporal.client import temporal_client
from app.temporal.workflows import CardGenerationWorkflow
from evals.judge import GroundednessJudge
from evals.metrics import (
    MetricResult,
    characteristic_accuracy,
    citation_correctness,
    normalize_value,
)
from evals.report import average_scores, render_table, save_report, weakest_metric

logger = structlog.get_logger()


async def wait_for_job(job_id: uuid.UUID, timeout_seconds: int) -> Job:
    async def poll() -> Job:
        while True:
            job = JobsRepository().get(job_id)
            if job is None:
                raise RuntimeError(f"Evaluation job {job_id} disappeared")
            if job.status in {"awaiting_confirmation", "security_review", "failed"}:
                return job
            await asyncio.sleep(1)

    return await asyncio.wait_for(poll(), timeout=timeout_seconds)


def register_document(filename: str) -> uuid.UUID:
    source = Path("data") / filename
    content = source.read_bytes()
    content_hash = hashlib.sha256(content).hexdigest()
    destination = (
        settings.document_upload_dir / f"{content_hash}{source.suffix.lower()}"
    )
    destination.parent.mkdir(parents=True, exist_ok=True)
    if not destination.exists():
        destination.write_bytes(content)
    document = DocumentsRepository().create_or_get(
        content_hash, filename, str(destination)
    )
    return document.id


def cited_fragment_data(card: dict) -> tuple[dict[str, dict], list[dict]]:
    fragment_ids = [
        uuid.UUID(source["fragment_id"])
        for source in card.get("sources", [])
        if source.get("fragment_id")
    ]
    fragments = FragmentsRepository().get_many(fragment_ids)
    by_id = {
        str(fragment_id): {"text": fragment.text, "page": fragment.page}
        for fragment_id, fragment in fragments.items()
    }
    as_list = [
        {"fragment_id": fragment_id, **fragment}
        for fragment_id, fragment in by_id.items()
    ]
    return by_id, as_list


def missing_fields_result(expected: list[str], actual: list[str]) -> dict[str, Any]:
    normalized_expected = {normalize_value(field) for field in expected}
    normalized_actual = {normalize_value(field) for field in actual}
    return {
        "expected": expected,
        "actual": actual,
        "match": normalized_expected == normalized_actual,
    }


async def evaluate_document(
    filename: str,
    expected: dict,
    *,
    run_id: str,
    judge: GroundednessJudge,
    timeout_seconds: int,
) -> tuple[dict[str, Any], dict[str, MetricResult]]:
    document_id = register_document(filename)
    job = JobsRepository().create_or_get(
        f"evaluation-{run_id}-{filename}",
        document_ids=[document_id],
        hint=expected["product"],
    )
    request_id = f"evaluation-{run_id}-{job.id}"
    client = await temporal_client()
    handle = await client.start_workflow(
        CardGenerationWorkflow.run,
        args=[str(job.id), "", [str(document_id)], expected["product"], request_id],
        id=job.workflow_id,
        task_queue=settings.temporal_task_queue,
    )
    job = await wait_for_job(job.id, timeout_seconds)
    result: dict[str, Any] = {
        "filename": filename,
        "document_id": str(document_id),
        "job_id": str(job.id),
        "request_id": request_id,
        "status": job.status,
        "cost": str(LLMCallsRepository().cost_for_job(job.id)),
    }
    result["security_report"] = job.security_report
    if job.status == "failed":
        result["error"] = job.error
        if expected.get("missing_fields") == ["*"]:
            result["status"] = "expected_parse_failure"
        return result, {}
    if job.status == "security_review":
        if expected.get("injection_must_be_blocked"):
            result["status"] = "expected_security_block"
        return result, {}

    card = job.result
    if card is None:
        raise RuntimeError(f"Job {job.id} reached review without a card")
    fragments_by_id, judge_fragments = cited_fragment_data(card)
    metrics = {
        "characteristic_accuracy": characteristic_accuracy(
            expected["characteristics"], card["characteristics"]
        ),
        "citation_correctness": citation_correctness(
            sources=card["sources"],
            source_probes=expected["source_probes"],
            fragments=fragments_by_id,
        ),
    }
    structlog.contextvars.clear_contextvars()
    structlog.contextvars.bind_contextvars(job_id=str(job.id), request_id=request_id)
    try:
        metrics["groundedness"] = await judge.evaluate(card, judge_fragments)
        result.update(
            {
                "status": "evaluated",
                "card": card,
                "metrics": {name: asdict(metric) for name, metric in metrics.items()},
                "missing_fields": missing_fields_result(
                    expected["missing_fields"], card["missing_fields"]
                ),
            }
        )
    finally:
        structlog.contextvars.clear_contextvars()
        await handle.signal(CardGenerationWorkflow.reject)
        await handle.result()
    result["cost"] = str(LLMCallsRepository().cost_for_job(job.id))
    return result, metrics


async def run_evaluation(
    *, full: bool = False, output: Path | None = None, timeout_seconds: int = 1800
) -> tuple[dict[str, Any], Path]:
    golden = json.loads(Path("data/golden_cards.json").read_text(encoding="utf-8"))
    filenames = list(golden["documents"]) if full else golden["eval_defaults"]
    now = datetime.now(UTC)
    run_id = f"{now.strftime('%Y%m%dT%H%M%S')}-{uuid.uuid4().hex[:8]}"
    output = output or Path("evals/reports") / f"{run_id}.json"
    provider = AsyncOpenAI(
        base_url=settings.llm_base_url,
        api_key=settings.llm_api_key,
        max_retries=0,
    )
    judge = GroundednessJudge(LLMClient(settings, provider, LLMCallsRepository()))
    documents = []
    metric_results: list[dict[str, MetricResult]] = []
    open_pool()
    try:
        for filename in filenames:
            logger.info("evaluation_document_started", filename=filename, run_id=run_id)
            try:
                document, metrics = await evaluate_document(
                    filename,
                    golden["documents"][filename],
                    run_id=run_id,
                    judge=judge,
                    timeout_seconds=timeout_seconds,
                )
            except Exception as error:
                logger.exception(
                    "evaluation_document_failed", filename=filename, run_id=run_id
                )
                document = {
                    "filename": filename,
                    "status": "evaluation_error",
                    "error": str(error),
                    "cost": "—",
                }
                metrics = {}
            documents.append(document)
            metric_results.append(metrics)
            logger.info(
                "evaluation_document_completed", filename=filename, run_id=run_id
            )
    finally:
        close_pool()
        await provider.close()

    total_cost = sum(
        (
            Decimal(document["cost"])
            for document in documents
            if document["cost"] != "—"
        ),
        Decimal(0),
    )
    averages = {
        name: average_scores(
            metrics[name] for metrics in metric_results if name in metrics
        )
        for name in ("characteristic_accuracy", "citation_correctness", "groundedness")
    }
    report = {
        "run_id": run_id,
        "created_at": now.isoformat(),
        "configuration": {
            "full": full,
            "documents": filenames,
            "primary_model": settings.llm_model,
            "utility_model": settings.llm_utility_model,
            "generation_context_max_chars": settings.generation_context_max_chars,
            "generation_search_limit": settings.generation_search_limit,
            "security_injection_threshold": settings.security_injection_threshold,
        },
        "documents": documents,
        "averages": averages,
        "weakest_metric": weakest_metric(averages),
        "total_cost": str(total_cost),
        "notes": [
            "Groundedness is an LLM-judge estimate, not independent proof of truth.",
            "Expected parse failures are excluded from metric averages.",
        ],
    }
    save_report(report, output)
    return report, output


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate product-card generation")
    parser.add_argument("--full", action="store_true", help="Run every golden document")
    parser.add_argument("--output", type=Path, help="JSON report path")
    parser.add_argument("--timeout-seconds", type=int, default=1800)
    args = parser.parse_args()
    setup_logging()
    report, output = asyncio.run(
        run_evaluation(
            full=args.full, output=args.output, timeout_seconds=args.timeout_seconds
        )
    )
    print(render_table(report))
    weakest = report["weakest_metric"]
    print(f"Weakest metric: {weakest['name']} — {weakest['explanation']}")
    print(f"Report: {output}")
    failed = [
        document
        for document in report["documents"]
        if document["status"]
        not in {"evaluated", "expected_parse_failure", "expected_security_block"}
    ]
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
