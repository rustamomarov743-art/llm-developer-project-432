import uuid
from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal
from uuid import UUID

from psycopg.rows import dict_row

from app.core.db import connection


@dataclass
class LLMCall:
    id: UUID
    job_id: UUID | None
    request_id: str | None
    model: str
    input_tokens: int
    output_tokens: int
    cost: Decimal
    duration_ms: int
    created_at: datetime
    operation: str = "generation"


class LLMCallsRepository:
    def record(
        self,
        *,
        job_id: UUID | None,
        request_id: str | None,
        model: str,
        input_tokens: int,
        output_tokens: int,
        cost: Decimal,
        duration_ms: int,
        operation: str = "generation",
    ) -> LLMCall:
        with connection() as conn, conn.cursor(row_factory=dict_row) as cursor:
            row = cursor.execute(
                """
                INSERT INTO llm_calls (
                    id, job_id, request_id, model, input_tokens, output_tokens,
                    cost, duration_ms, operation
                )
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
                RETURNING *
                """,
                (
                    uuid.uuid4(),
                    job_id,
                    request_id,
                    model,
                    input_tokens,
                    output_tokens,
                    cost,
                    duration_ms,
                    operation,
                ),
            ).fetchone()
        return LLMCall(**row)

    def cost_for_job(self, job_id: UUID) -> Decimal:
        with connection() as conn, conn.cursor() as cursor:
            row = cursor.execute(
                "SELECT COALESCE(SUM(cost), 0) AS cost FROM llm_calls WHERE job_id = %s",
                (job_id,),
            ).fetchone()
        return row[0]

    def summary_by_model(self) -> list[tuple[str, int, Decimal]]:
        with connection() as conn, conn.cursor() as cursor:
            rows = cursor.execute(
                """
                SELECT model, COUNT(*) AS call_count, SUM(cost) AS total_cost
                FROM llm_calls
                GROUP BY model
                ORDER BY model
                """
            ).fetchall()
        return [(row[0], row[1], row[2]) for row in rows]
