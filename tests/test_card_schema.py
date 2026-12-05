import pytest
from pydantic import ValidationError

from app.schemas.cards import ProductCard
from tests.card_examples import valid_card_payload


def test_product_card_accepts_nested_seo_sources_and_missing_scalars() -> None:
    payload = valid_card_payload(
        title=None,
        description=None,
        seo={"title": None, "description": None, "keywords": []},
        missing_fields=["title", "description"],
        confidence=0.2,
        sources=[],
    )

    card = ProductCard.model_validate(payload)

    assert card.title is None
    assert card.seo.title is None
    assert card.missing_fields == ["title", "description"]
    assert card.sources == []


@pytest.mark.parametrize(
    "payload",
    [
        valid_card_payload(title="а" * 121),
        valid_card_payload(confidence=-0.01),
        valid_card_payload(confidence=1.01),
        valid_card_payload(confidence=1.0, missing_fields=["Гарантия"]),
        valid_card_payload(characteristics={"Объём": "   "}),
        valid_card_payload(characteristics={"Объём": "1 л"}, missing_fields=["Объём"]),
        valid_card_payload(unexpected="value"),
    ],
)
def test_product_card_rejects_contract_violations(payload: dict) -> None:
    with pytest.raises(ValidationError):
        ProductCard.model_validate(payload)


def test_characteristic_schema_forbids_empty_values_for_strict_providers() -> None:
    value_schema = ProductCard.model_json_schema()["properties"]["characteristics"]
    assert value_schema["additionalProperties"]["minLength"] == 1
