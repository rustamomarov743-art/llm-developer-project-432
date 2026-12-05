from uuid import UUID

from pydantic import BaseModel, ConfigDict


class SearchResultResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    fragment_id: UUID
    document_id: UUID
    position: int
    text: str
    score: float
    page: int
    section: str
    article: str | None
    brand: str | None


class SearchResponse(BaseModel):
    results: list[SearchResultResponse]
