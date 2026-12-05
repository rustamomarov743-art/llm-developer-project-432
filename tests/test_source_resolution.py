from uuid import UUID

from app.services.generation_context import ContextFragment, GenerationContext
from app.services.source_resolution import resolve_card_sources
from tests.card_examples import valid_card_payload

FRAGMENT_ID = UUID("00000000-0000-0000-0000-000000000001")


def context() -> GenerationContext:
    return GenerationContext(
        fragments=(
            ContextFragment(
                fragment_id=FRAGMENT_ID,
                document_id=UUID("00000000-0000-0000-0000-000000000010"),
                page=1,
                section="Характеристики",
                text="Объём: 1 л",
            ),
        ),
        text='{"source_id":"S1"}',
    )


def test_code_resolves_model_alias_to_real_fragment_id() -> None:
    card = valid_card_payload(
        sources=[
            {
                "source_id": "S1",
                "document": "kettle_manual.pdf",
                "page": 1,
                "quote": "Объём: 1 л",
            }
        ]
    )

    resolution = resolve_card_sources(card, context())

    assert resolution.errors == []
    assert resolution.card["sources"] == [
        {
            "fragment_id": str(FRAGMENT_ID),
            "document": "kettle_manual.pdf",
            "page": 1,
            "quote": "Объём: 1 л",
        }
    ]


def test_unknown_model_alias_is_rework_error_without_invented_uuid() -> None:
    card = valid_card_payload(
        sources=[
            {
                "source_id": "S99",
                "document": "invented.pdf",
                "page": 99,
                "quote": "Выдумка",
            }
        ]
    )

    resolution = resolve_card_sources(card, context())

    assert resolution.errors == ["Источник S99 не входил в контекст генерации"]
    assert "fragment_id" not in resolution.card["sources"][0]
