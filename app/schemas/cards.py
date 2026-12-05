import re
from collections.abc import Mapping
from typing import Annotated, Literal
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


def evidence_key(text: str) -> str:
    return re.sub(r"[^\w]+", "", str(text).lower().replace("\u00a0", " "))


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


class SupplierFacts(BaseModel):
    product_name: str
    characteristics: dict[str, str] = Field(default_factory=dict)
    missing_fields: list[str] = Field(default_factory=list)


class SourceRef(BaseModel):
    chunk_id: str
    doc_id: str = ""
    page: int | None = None
    score: float | None = None


class Seo(BaseModel):
    title: str = ""
    description: str = ""
    keywords: list[str] = Field(default_factory=list)


class CardDraft(BaseModel):
    title: str
    description: str
    characteristics: dict[str, str] = Field(default_factory=dict)
    benefits: list[str] = Field(default_factory=list)
    seo: Seo = Field(default_factory=Seo)
    sources: list[SourceRef] = Field(default_factory=list)
    missing_fields: list[str] = Field(default_factory=list)
    confidence: float = Field(default=0.5, ge=0, le=1)

    @field_validator("title")
    @classmethod
    def title_max_length(cls, value: str) -> str:
        if len(value) > 60:
            raise ValueError(f"заголовок длиннее 60 символов ({len(value)}): сократи")
        return value

    @field_validator("characteristics")
    @classmethod
    def drop_empty_characteristics(cls, value: dict[str, str]) -> dict[str, str]:
        return {key: item for key, item in value.items() if item.strip()}

    @model_validator(mode="after")
    def missing_fields_not_in_characteristics(self) -> "CardDraft":
        overlap = set(self.missing_fields).intersection(self.characteristics)
        if overlap:
            raise ValueError(
                f"поля одновременно в characteristics и missing_fields: {sorted(overlap)}"
            )
        return self

    def derived_source_coverage(
        self, chunk_texts: Mapping[str, str] | None = None
    ) -> float:
        if not self.characteristics or not self.sources:
            return 0.0
        corpus = [
            key
            for source in self.sources
            if chunk_texts
            and (key := evidence_key(chunk_texts.get(source.chunk_id, "")))
        ]
        if not corpus:
            return 0.0
        covered = sum(
            1
            for value in self.characteristics.values()
            if (value_key := evidence_key(value))
            and any(value_key in chunk for chunk in corpus)
        )
        return covered / len(self.characteristics)


class CritiqueReport(BaseModel):
    verdict: Literal["approve", "regenerate"]
    issues: list[str] = Field(default_factory=list)
