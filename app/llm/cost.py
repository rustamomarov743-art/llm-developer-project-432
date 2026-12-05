from decimal import Decimal

TOKENS_PER_MILLION = Decimal(1_000_000)


def calculate_cost(
    *,
    input_tokens: int,
    output_tokens: int,
    input_price_per_million: Decimal,
    output_price_per_million: Decimal,
) -> Decimal:
    input_cost = Decimal(input_tokens) * input_price_per_million
    output_cost = Decimal(output_tokens) * output_price_per_million
    return (input_cost + output_cost) / TOKENS_PER_MILLION
