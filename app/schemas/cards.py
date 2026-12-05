from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class ContractModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class SEOBlock(ContractModel):
    title: str | None
    description: str | None
    keywords: list[str]


class CardSource(ContractModel):
    document: str
    page: int | None = Field(default=None, ge=1)
    quote: str


class ProductCard(ContractModel):
    title: str | None = Field(max_length=120)
    description: str | None
    characteristics: dict[str, str]
    seo: SEOBlock
    missing_fields: list[str]
    confidence: float = Field(ge=0, le=1)
    sources: list[CardSource]

    @field_validator("characteristics")
    @classmethod
    def reject_empty_characteristics(cls, value: dict[str, str]) -> dict[str, str]:
        if any(not item.strip() for item in value.values()):
            raise ValueError("Characteristic values must not be empty")
        return value

    @model_validator(mode="after")
    def reject_missing_characteristic_overlap(self) -> "ProductCard":
        overlap = set(self.characteristics).intersection(self.missing_fields)
        if overlap:
            names = ", ".join(sorted(overlap))
            raise ValueError(f"Fields cannot be present and missing at once: {names}")
        return self
