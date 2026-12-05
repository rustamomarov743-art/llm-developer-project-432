from typing import Protocol
from uuid import UUID

from app.schemas.cards import ProductCard
from app.services.generation_context import GenerationContext


class FragmentLookup(Protocol):
    def list_existing_ids(self, fragment_ids: list[UUID]) -> set[UUID]: ...


class SourceValidator:
    def __init__(self, repository: FragmentLookup) -> None:
        self._repository = repository

    def validate(self, card: ProductCard, context: GenerationContext) -> list[str]:
        cited_ids = [
            source.fragment_id
            for source in card.sources
            if source.fragment_id is not None
        ]
        existing_ids = {
            str(item) for item in self._repository.list_existing_ids(cited_ids)
        }
        context_ids = {str(fragment.fragment_id) for fragment in context.fragments}
        errors: list[str] = []
        for position, source in enumerate(card.sources, start=1):
            fragment_id = source.fragment_id
            if fragment_id is None:
                errors.append(f"Источник №{position} не содержит fragment_id")
            elif str(fragment_id) not in existing_ids:
                errors.append(f"Фрагмент {fragment_id} не существует в базе")
            elif str(fragment_id) not in context_ids:
                errors.append(f"Фрагмент {fragment_id} не входил в контекст генерации")
        return errors
