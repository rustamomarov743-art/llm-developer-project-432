import json
from pathlib import Path

import pytest

from evals.metrics import MetricResult
from evals.report import average_scores, save_report, weakest_metric


def test_average_scores_excludes_unavailable_metrics() -> None:
    scores = average_scores(
        [
            MetricResult(score=0.5, matched=1, total=2, details=[]),
            MetricResult(score=None, matched=0, total=0, details=[]),
            MetricResult(score=1.0, matched=1, total=1, details=[]),
        ]
    )

    assert scores == pytest.approx(0.75)


def test_save_report_preserves_unicode_and_decimal_strings(tmp_path: Path) -> None:
    path = tmp_path / "reports" / "evaluation.json"

    save_report(
        {
            "run_id": "run-1",
            "documents": [{"filename": "чайник.pdf", "cost": "0.012500"}],
        },
        path,
    )

    assert json.loads(path.read_text(encoding="utf-8")) == {
        "run_id": "run-1",
        "documents": [{"filename": "чайник.pdf", "cost": "0.012500"}],
    }


def test_weakest_metric_is_named_and_explained() -> None:
    result = weakest_metric(
        {
            "characteristic_accuracy": 0.8,
            "citation_correctness": 0.5,
            "groundedness": 1.0,
        }
    )

    assert result["name"] == "citation_correctness"
    assert result["score"] == 0.5
    assert "источник" in result["explanation"]
