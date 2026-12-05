import json
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from evals.metrics import MetricResult


def average_scores(results: Iterable[MetricResult]) -> float | None:
    scores = [result.score for result in results if result.score is not None]
    return sum(scores) / len(scores) if scores else None


def weakest_metric(averages: dict[str, float | None]) -> dict[str, Any]:
    available = [(name, score) for name, score in averages.items() if score is not None]
    if not available:
        return {
            "name": None,
            "score": None,
            "explanation": "Нет документов, пригодных для расчёта метрик.",
        }
    name, score = min(available, key=lambda item: item[1])
    explanations = {
        "characteristic_accuracy": (
            "Часть ожидаемых значений отсутствует в карточках или отличается от эталона."
        ),
        "citation_correctness": (
            "Не для каждого проверяемого значения найден указанный источник "
            "с нужной страницей и текстом."
        ),
        "groundedness": (
            "Модель-судья признала подтверждёнными источниками не все утверждения."
        ),
    }
    return {"name": name, "score": score, "explanation": explanations[name]}


def save_report(report: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


def _score(value: float | None) -> str:
    return f"{value:.3f}" if value is not None else "—"


def render_table(report: dict[str, Any]) -> str:
    lines = [
        "Document | Accuracy | Citation | Groundedness | Cost | Status",
        "--- | ---: | ---: | ---: | ---: | ---",
    ]
    for document in report["documents"]:
        metrics = document.get("metrics", {})
        lines.append(
            " | ".join(
                [
                    document["filename"],
                    _score(metrics.get("characteristic_accuracy", {}).get("score")),
                    _score(metrics.get("citation_correctness", {}).get("score")),
                    _score(metrics.get("groundedness", {}).get("score")),
                    document.get("cost", "—"),
                    document["status"],
                ]
            )
        )
    averages = report["averages"]
    lines.append(
        " | ".join(
            [
                "AVERAGE",
                _score(averages["characteristic_accuracy"]),
                _score(averages["citation_correctness"]),
                _score(averages["groundedness"]),
                report["total_cost"],
                "",
            ]
        )
    )
    return "\n".join(lines)
