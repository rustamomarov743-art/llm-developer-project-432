from uuid import UUID

from app.schemas.cards import ProductCard
from app.services.generation_context import ContextFragment, GenerationContext
from app.services.source_validation import SourceValidator
from tests.card_examples import valid_card_payload


class FragmentLookupStub:
    def __init__(self, existing_ids: set[UUID]) -> None:
        self.existing_ids = existing_ids

    def list_existing_ids(self, fragment_ids: list[UUID]) -> set[UUID]:
        return self.existing_ids.intersection(fragment_ids)


def context_with(fragment_id: UUID) -> GenerationContext:
    return GenerationContext(
        fragments=(
            ContextFragment(
                fragment_id=fragment_id,
                document_id=UUID("00000000-0000-0000-0000-000000000010"),
                page=1,
                section="Характеристики",
                text="Объём: 1 л",
            ),
        ),
        text="контекст",
    )


def test_source_validator_accepts_existing_fragment_from_context() -> None:
    fragment_id = UUID("00000000-0000-0000-0000-000000000001")
    card = ProductCard.model_validate(
        valid_card_payload(
            sources=[
                {
                    "fragment_id": str(fragment_id),
                    "document": "kettle_manual.pdf",
                    "page": 1,
                    "quote": "Объём: 1 л",
                }
            ]
        )
    )

    errors = SourceValidator(FragmentLookupStub({fragment_id})).validate(
        card, context_with(fragment_id)
    )

    assert errors == []


def test_source_validator_rejects_missing_and_out_of_context_fragments() -> None:
    existing_but_hidden_id = UUID("00000000-0000-0000-0000-000000000002")
    unknown_id = UUID("00000000-0000-0000-0000-000000000003")
    shown_id = UUID("00000000-0000-0000-0000-000000000001")
    card = ProductCard.model_validate(
        valid_card_payload(
            sources=[
                {
                    "fragment_id": str(existing_but_hidden_id),
                    "document": "kettle_manual.pdf",
                    "page": 1,
                    "quote": "Объём: 1 л",
                },
                {
                    "fragment_id": str(unknown_id),
                    "document": "invented.pdf",
                    "page": 99,
                    "quote": "Выдумка",
                },
            ]
        )
    )

    errors = SourceValidator(
        FragmentLookupStub({shown_id, existing_but_hidden_id})
    ).validate(card, context_with(shown_id))

    assert len(errors) == 2
    assert str(existing_but_hidden_id) in errors[0]
    assert "не входил в контекст" in errors[0]
    assert str(unknown_id) in errors[1]
    assert "не существует" in errors[1]
