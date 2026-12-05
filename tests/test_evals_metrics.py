import pytest

from evals.metrics import (
    characteristic_accuracy,
    citation_correctness,
    normalize_value,
    values_equal,
)


@pytest.mark.parametrize(
    ("actual", "expected"),
    [
        ("800 вт", "800 Вт"),
        ("  800   Вт. ", "800 Вт"),
        ("1,5 л", "1.5 л"),
        ("24 месяца", "24 месяцев"),
        ("2 190 руб.", "2190 ₽"),
    ],
)
def test_values_equal_normalizes_surface_forms(actual: str, expected: str) -> None:
    assert values_equal(actual, expected)


def test_values_equal_does_not_hide_different_values() -> None:
    assert not values_equal("800 Вт", "1000 Вт")


def test_normalize_value_is_stable_for_non_text_values() -> None:
    assert normalize_value(6) == "6"
    assert normalize_value(None) == ""


def test_characteristic_accuracy_reports_matches_and_mismatches() -> None:
    result = characteristic_accuracy(
        {"Мощность": "800 Вт", "Объём": "1,5 л", "Цвет": "графитовый"},
        {"Мощность": "800 вт.", "Объём": "1,5 л"},
    )

    assert result.score == pytest.approx(2 / 3)
    assert result.matched == 2
    assert result.total == 3
    assert result.details == [
        {"field": "Мощность", "expected": "800 Вт", "actual": "800 вт.", "match": True},
        {"field": "Объём", "expected": "1,5 л", "actual": "1,5 л", "match": True},
        {"field": "Цвет", "expected": "графитовый", "actual": None, "match": False},
    ]


def test_citation_correctness_requires_every_probe_to_be_supported() -> None:
    result = citation_correctness(
        sources=[{"fragment_id": "fragment-1"}, {"fragment_id": "fragment-2"}],
        source_probes={
            "Мощность": {"page": 1, "text_contains": "800 Вт"},
            "Гарантия": {"page": 1, "text_contains": "24 месяца"},
        },
        fragments={
            "fragment-1": {"page": 1, "text": "Мощность: 800 вт."},
            "fragment-2": {"page": 1, "text": "Гарантия 24 месяцев"},
        },
    )

    assert result.score == 1.0
    assert result.matched == 2
    assert result.total == 2


def test_citation_correctness_rejects_wrong_page_and_missing_text() -> None:
    result = citation_correctness(
        sources=[{"fragment_id": "fragment-1"}, {"fragment_id": "fragment-2"}],
        source_probes={
            "Мощность": {"page": 1, "text_contains": "800 Вт"},
            "Гарантия": {"page": 1, "text_contains": "24 месяца"},
        },
        fragments={
            "fragment-1": {"page": 2, "text": "Мощность: 800 Вт"},
            "fragment-2": {"page": 1, "text": "Гарантия 12 месяцев"},
        },
    )

    assert result.score == 0.0
    assert result.matched == 0
    assert [item["supported"] for item in result.details] == [False, False]
