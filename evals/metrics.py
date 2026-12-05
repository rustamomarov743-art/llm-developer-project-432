import re
import unicodedata
from dataclasses import dataclass
from typing import Any

_TOKEN_ALIASES = {
    "месяц": "мес",
    "месяца": "мес",
    "месяцев": "мес",
    "рубль": "руб",
    "рубля": "руб",
    "рублей": "руб",
}


@dataclass
class MetricResult:
    score: float | None
    matched: int
    total: int
    details: list[dict[str, Any]]


def normalize_value(value: Any) -> str:
    if value is None:
        return ""
    text = str(value).casefold().replace("ё", "е").replace("₽", " руб ")
    text = re.sub(r"(?<=\d),(?=\d)", ".", text)
    normalized = []
    for index, character in enumerate(text):
        is_decimal_point = (
            character == "."
            and index > 0
            and index + 1 < len(text)
            and text[index - 1].isdigit()
            and text[index + 1].isdigit()
        )
        if unicodedata.category(character).startswith("P") and not is_decimal_point:
            normalized.append(" ")
        else:
            normalized.append(character)
    text = re.sub(r"(?<=\d)\s+(?=\d{3}\b)", "", "".join(normalized))
    tokens = [_TOKEN_ALIASES.get(token, token) for token in text.split()]
    return " ".join(tokens)


def values_equal(actual: Any, expected: Any) -> bool:
    return normalize_value(actual) == normalize_value(expected)


def citation_correctness(
    *,
    sources: list[dict],
    source_probes: dict,
    fragments: dict[str, dict],
) -> MetricResult:
    cited_fragments = [
        (str(source.get("fragment_id")), fragments.get(str(source.get("fragment_id"))))
        for source in sources
    ]
    details = []
    for field, probe in source_probes.items():
        expected_text = normalize_value(probe["text_contains"])
        expected_page = probe.get("page")
        matched_fragment_id = None
        for fragment_id, fragment in cited_fragments:
            if fragment is None or expected_text not in normalize_value(
                fragment["text"]
            ):
                continue
            if expected_page is not None and fragment["page"] != expected_page:
                continue
            matched_fragment_id = fragment_id
            break
        details.append(
            {
                "field": field,
                "supported": matched_fragment_id is not None,
                "fragment_id": matched_fragment_id,
            }
        )
    matched = sum(item["supported"] for item in details)
    total = len(details)
    return MetricResult(
        score=(1.0 if matched == total else 0.0) if total else None,
        matched=matched,
        total=total,
        details=details,
    )


def characteristic_accuracy(expected: dict, actual: dict) -> MetricResult:
    details = []
    for field, expected_value in expected.items():
        actual_value = actual.get(field)
        details.append(
            {
                "field": field,
                "expected": expected_value,
                "actual": actual_value,
                "match": values_equal(actual_value, expected_value),
            }
        )
    matched = sum(item["match"] for item in details)
    total = len(details)
    return MetricResult(
        score=matched / total if total else None,
        matched=matched,
        total=total,
        details=details,
    )
