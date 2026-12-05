from decimal import Decimal

from app.llm.cost import calculate_cost


def test_calculate_cost_uses_token_prices_per_million() -> None:
    cost = calculate_cost(
        input_tokens=1_000_000,
        output_tokens=500_000,
        input_price_per_million=Decimal("2.50"),
        output_price_per_million=Decimal("10.00"),
    )

    assert cost == Decimal("7.50")


def test_calculate_cost_preserves_fractional_token_cost() -> None:
    cost = calculate_cost(
        input_tokens=123,
        output_tokens=456,
        input_price_per_million=Decimal("0.15"),
        output_price_per_million=Decimal("0.60"),
    )

    assert cost == Decimal("0.000292050")
