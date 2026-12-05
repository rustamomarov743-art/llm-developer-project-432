from datetime import datetime
from typing import Any
from uuid import UUID

from pydantic import BaseModel, Field, model_validator


class GenerateRequest(BaseModel):
    text: str | None = Field(default=None, min_length=1)
    document_ids: list[UUID] = Field(default_factory=list, max_length=20)
    hint: str | None = Field(default=None, min_length=1, max_length=500)

    @model_validator(mode="after")
    def require_exactly_one_input_mode(self) -> "GenerateRequest":
        if (self.text is None) == (not self.document_ids):
            raise ValueError("Provide either text or document_ids")
        if self.text is not None and self.hint is not None:
            raise ValueError("A hint is only supported with document_ids")
        return self


class JobCreateResponse(BaseModel):
    job_id: UUID
    status: str


class JobResponse(BaseModel):
    job_id: UUID
    status: str
    result: dict[str, Any] | None
    security_report: dict[str, Any] | None
    review_comments: list[str]
    error: str | None
    revision_count: int
    created_at: datetime
    updated_at: datetime
