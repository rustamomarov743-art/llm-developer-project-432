from collections import Counter
from dataclasses import dataclass

from app.services.security import _valid_inn, mask_personal_data


@dataclass
class MaskedEntity:
    kind: str
    placeholder: str
    original: str = ""


def _inn_checksum(digits: str) -> bool:
    return _valid_inn(digits)


def mask_pii(text: str) -> tuple[str, list[MaskedEntity]]:
    cleaned, findings = mask_personal_data(text)
    counters: Counter[str] = Counter()
    entities: list[MaskedEntity] = []
    for finding in findings:
        counters[finding.category] += 1
        placeholder = f"[{finding.category.upper()}_{counters[finding.category]}]"
        cleaned = cleaned.replace(finding.label, placeholder, 1)
        entities.append(MaskedEntity(finding.category, placeholder))
    return cleaned, entities


def contains_pii(text: str) -> bool:
    cleaned, found = mask_pii(text)
    return bool(found) and cleaned != text
