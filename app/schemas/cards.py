from typing import Annotated
from uuid import UUID

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StringConstraints,
    field_validator,
    model_serializer,
    model_validator,
)


class ContractModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class SEOBlock(ContractModel):
    title: str | None
    description: str | None
    keywords: list[str]


class CardSource(ContractModel):
    fragment_id: UUID | None = None
    document: str
    page: int | None = Field(default=None, ge=1)
    quote: str

    @model_serializer(mode="wrap")
    def omit_empty_fragment_id(self, handler) -> dict:
        data = handler(self)
        if data.get("fragment_id") is None:
            data.pop("fragment_id", None)
        return data


class GeneratedCardSource(ContractModel):
    source_id: str = Field(pattern=r"^S[1-9][0-9]*$")
    document: str
    page: int | None = Field(default=None, ge=1)
    quote: str


NonEmptyString = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]


class ProductCard(ContractModel):
    title: str | None = Field(max_length=120)
    description: str | None
    characteristics: dict[str, NonEmptyString]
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
        if self.missing_fields and self.confidence == 1:
            raise ValueError("A card with missing fields cannot have confidence 1")
        return self


class GeneratedProductCard(ProductCard):
    sources: list[GeneratedCardSource]
