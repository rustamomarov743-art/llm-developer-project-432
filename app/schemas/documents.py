from datetime import datetime
from uuid import UUID

from pydantic import BaseModel


class DocumentCreateResponse(BaseModel):
    document_id: UUID
    status: str


class DocumentResponse(BaseModel):
    document_id: UUID
    filename: str
    status: str
    fragment_count: int
    error: str | None
    created_at: datetime
    updated_at: datetime
