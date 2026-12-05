import hashlib
import json
import uuid
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any
from uuid import UUID

from psycopg import errors
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb

from app.core.db import connection


class IdempotencyConflictError(Exception):
    pass


@dataclass
class Job:
    id: UUID
    idempotency_key: str
    request_hash: str
    input_text: str
    workflow_id: str
    status: str
    result: dict[str, Any] | None
    review_comments: list[str]
    error: str | None
    revision_count: int
    created_at: datetime
    updated_at: datetime
    document_ids: list[UUID] = field(default_factory=list)
    hint: str | None = None
    security_report: dict[str, Any] | None = None


class JobsRepository:
    def create_or_get(
        self,
        idempotency_key: str,
        text: str | None = None,
        document_ids: list[UUID] | None = None,
        hint: str | None = None,
    ) -> Job:
        document_ids = document_ids or []
        input_text = text or ""
        request_hash = hashlib.sha256(
            json.dumps(
                {
                    "text": text,
                    "document_ids": [str(item) for item in document_ids],
                    "hint": hint,
                },
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
            ).encode()
        ).hexdigest()
        job_id = uuid.uuid4()
        try:
            with connection() as conn, conn.cursor(row_factory=dict_row) as cursor:
                row = cursor.execute(
                    """
                    INSERT INTO jobs (
                        id, idempotency_key, request_hash, input_text, workflow_id,
                        document_ids, hint
                    )
                    VALUES (%s, %s, %s, %s, %s, %s, %s)
                    RETURNING *
                    """,
                    (
                        job_id,
                        idempotency_key,
                        request_hash,
                        input_text,
                        f"job-{job_id}",
                        document_ids,
                        hint,
                    ),
                ).fetchone()
            return Job(**row)
        except errors.UniqueViolation:
            with connection() as conn, conn.cursor(row_factory=dict_row) as cursor:
                row = cursor.execute(
                    "SELECT * FROM jobs WHERE idempotency_key = %s",
                    (idempotency_key,),
                ).fetchone()
            existing = Job(**row)
            if existing.request_hash != request_hash:
                raise IdempotencyConflictError(idempotency_key) from None
            return existing

    def get(self, job_id: UUID) -> Job | None:
        with connection() as conn, conn.cursor(row_factory=dict_row) as cursor:
            row = cursor.execute(
                "SELECT * FROM jobs WHERE id = %s", (job_id,)
            ).fetchone()
        return Job(**row) if row is not None else None

    def update(
        self,
        job_id: UUID,
        status: str,
        *,
        result: dict[str, Any] | None = None,
        review_comments: list[str] | None = None,
        error: str | None = None,
        revision_count: int | None = None,
        security_report: dict[str, Any] | None = None,
    ) -> Job:
        with connection() as conn, conn.cursor(row_factory=dict_row) as cursor:
            row = cursor.execute(
                """
                UPDATE jobs
                SET status = %s,
                    result = COALESCE(%s, result),
                    review_comments = COALESCE(%s, review_comments),
                    error = COALESCE(%s, error),
                    revision_count = COALESCE(%s, revision_count),
                    security_report = COALESCE(%s, security_report),
                    updated_at = now()
                WHERE id = %s
                RETURNING *
                """,
                (
                    status,
                    Jsonb(result) if result is not None else None,
                    Jsonb(review_comments) if review_comments is not None else None,
                    error,
                    revision_count,
                    Jsonb(security_report) if security_report is not None else None,
                    job_id,
                ),
            ).fetchone()
        if row is None:
            raise ValueError(f"Job {job_id} does not exist")
        return Job(**row)
