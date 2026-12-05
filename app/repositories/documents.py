import uuid
from dataclasses import dataclass
from datetime import datetime
from uuid import UUID

from psycopg import errors
from psycopg.rows import dict_row

from app.core.db import connection
from app.services.document_processing.models import Fragment


@dataclass(frozen=True)
class Document:
    id: UUID
    content_hash: str
    original_filename: str
    storage_path: str
    workflow_id: str
    status: str
    error: str | None
    created_at: datetime
    updated_at: datetime
    fragment_count: int
    filename: str | None = None
    kind: str | None = None


class DocumentsRepository:
    def create_or_get(
        self, content_hash: str, original_filename: str, storage_path: str
    ) -> Document:
        document_id = uuid.uuid4()
        try:
            with connection() as conn, conn.cursor(row_factory=dict_row) as cursor:
                row = cursor.execute(
                    """
                    INSERT INTO documents (
                        id, content_hash, original_filename, storage_path, workflow_id
                    )
                    VALUES (%s, %s, %s, %s, %s)
                    RETURNING *
                    """,
                    (
                        str(document_id),
                        content_hash,
                        original_filename,
                        storage_path,
                        f"document-{document_id}",
                    ),
                ).fetchone()
            return Document(**row, fragment_count=0)
        except errors.UniqueViolation:
            return self.get_by_hash(content_hash)

    def get_by_hash(self, content_hash: str) -> Document:
        with connection() as conn, conn.cursor(row_factory=dict_row) as cursor:
            row = cursor.execute(
                """
                SELECT d.*, COUNT(f.id)::int AS fragment_count
                FROM documents d
                LEFT JOIN document_fragments f ON f.document_id = d.id
                WHERE d.content_hash = %s
                GROUP BY d.id
                """,
                (content_hash,),
            ).fetchone()
        if row is None:
            raise ValueError("Document does not exist")
        return Document(**row)

    def get(self, document_id: UUID) -> Document | None:
        with connection() as conn, conn.cursor(row_factory=dict_row) as cursor:
            row = cursor.execute(
                """
                SELECT d.*, COUNT(f.id)::int AS fragment_count
                FROM documents d
                LEFT JOIN document_fragments f ON f.document_id = d.id
                WHERE d.id = %s
                GROUP BY d.id
                """,
                (str(document_id),),
            ).fetchone()
        return Document(**row) if row is not None else None

    def update_status(
        self, document_id: UUID, status: str, error: str | None = None
    ) -> Document:
        with connection() as conn:
            row = conn.execute(
                """
                UPDATE documents
                SET status = %s, error = %s, updated_at = now()
                WHERE id = %s
                RETURNING id
                """,
                (status, error, str(document_id)),
            ).fetchone()
        if row is None:
            raise ValueError(f"Document {document_id} does not exist")
        document = self.get(document_id)
        assert document is not None
        return document

    def replace_fragments(self, document_id: UUID, fragments: list[Fragment]) -> None:
        with connection() as conn, conn.transaction(), conn.cursor() as cursor:
            cursor.execute(
                "DELETE FROM document_fragments WHERE document_id = %s",
                (str(document_id),),
            )
            cursor.executemany(
                """
                INSERT INTO document_fragments (
                    id, document_id, position, text, page, section, article, brand
                )
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
                """,
                [
                    (
                        str(uuid.uuid4()),
                        str(document_id),
                        fragment.position,
                        fragment.text,
                        fragment.page,
                        fragment.section,
                        fragment.article,
                        fragment.brand,
                    )
                    for fragment in fragments
                ],
            )
            row = cursor.execute(
                """
                UPDATE documents
                SET status = 'parsing', error = NULL, updated_at = now()
                WHERE id = %s
                RETURNING id
                """,
                (str(document_id),),
            ).fetchone()
        if row is None:
            raise ValueError(f"Document {document_id} does not exist")

    def list_fragments(self, document_id: UUID) -> list[Fragment]:
        with connection() as conn, conn.cursor(row_factory=dict_row) as cursor:
            rows = cursor.execute(
                """
                SELECT position, text, page, section, article, brand
                FROM document_fragments
                WHERE document_id = %s
                ORDER BY position
                """,
                (str(document_id),),
            ).fetchall()
        return [Fragment(**row) for row in rows]


def mark_chunks_suspicious(conn, chunk_ids: list[str]) -> int:
    if not chunk_ids:
        return 0
    with conn.cursor() as cursor:
        cursor.execute(
            "UPDATE chunks SET suspicious = TRUE WHERE id = ANY(%s)",
            (list(chunk_ids),),
        )
        return cursor.rowcount
