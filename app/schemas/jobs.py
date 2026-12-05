from datetime import datetime
from typing import Any
from uuid import UUID

from pydantic import BaseModel, Field


class GenerateRequest(BaseModel):
    text: str = Field(min_length=1)


class JobCreateResponse(BaseModel):
    job_id: UUID
    status: str


class JobResponse(BaseModel):
    job_id: UUID
    status: str
    result: dict[str, Any] | None
    review_comments: list[str]
    error: str | None
    revision_count: int
    created_at: datetime
    updated_at: datetime
