from copy import deepcopy
from dataclasses import dataclass

from app.services.generation_context import GenerationContext


@dataclass(frozen=True)
class SourceResolution:
    card: dict
    errors: list[str]


def resolve_card_sources(card: dict, context: GenerationContext) -> SourceResolution:
    resolved_card = deepcopy(card)
    fragments_by_alias = {
        f"S{position}": fragment
        for position, fragment in enumerate(context.fragments, start=1)
    }
    errors: list[str] = []
    for position, source in enumerate(resolved_card.get("sources", []), start=1):
        source_id = source.pop("source_id", None)
        if source_id is None:
            errors.append(f"Источник №{position} не содержит source_id")
            continue
        fragment = fragments_by_alias.get(source_id)
        if fragment is None:
            errors.append(f"Источник {source_id} не входил в контекст генерации")
            continue
        source["fragment_id"] = str(fragment.fragment_id)
    return SourceResolution(card=resolved_card, errors=errors)


def card_for_model_review(card: dict, context: GenerationContext) -> dict:
    reviewed_card = deepcopy(card)
    aliases_by_fragment_id = {
        str(fragment.fragment_id): f"S{position}"
        for position, fragment in enumerate(context.fragments, start=1)
    }
    for source in reviewed_card.get("sources", []):
        fragment_id = source.pop("fragment_id", None)
        if fragment_id in aliases_by_fragment_id:
            source["source_id"] = aliases_by_fragment_id[fragment_id]
    return reviewed_card
