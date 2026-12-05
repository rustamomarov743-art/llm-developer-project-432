from dataclasses import dataclass
from uuid import UUID

from psycopg.rows import dict_row

from app.core.db import connection


@dataclass(frozen=True)
class SearchFilters:
    document_id: UUID | None = None
    document_ids: tuple[UUID, ...] = ()
    article: str | None = None
    brand: str | None = None
    page: int | None = None
    section: str | None = None


@dataclass(frozen=True)
class CitedFragment:
    fragment_id: UUID
    text: str
    page: int


@dataclass(frozen=True)
class PendingFragment:
    id: UUID
    document_id: UUID
    position: int
    text: str


@dataclass(frozen=True)
class SearchResult:
    fragment_id: UUID
    document_id: UUID
    position: int
    text: str
    score: float
    page: int
    section: str
    article: str | None
    brand: str | None


_RESULT_COLUMNS = """
    f.id AS fragment_id,
    f.document_id,
    f.position,
    f.text,
    f.page,
    f.section,
    f.article,
    f.brand
"""


def _filters(
    filters: SearchFilters, alias: str = "f"
) -> tuple[list[str], list[object]]:
    clauses: list[str] = []
    params: list[object] = []
    for field in ("article", "brand", "section"):
        value = getattr(filters, field)
        if value is not None:
            clauses.append(f"lower({alias}.{field}) = lower(%s)")
            params.append(value)
    if filters.document_id is not None:
        clauses.append(f"{alias}.document_id = %s")
        params.append(str(filters.document_id))
    if filters.document_ids:
        clauses.append(f"{alias}.document_id = ANY(%s)")
        params.append([str(item) for item in filters.document_ids])
    if filters.page is not None:
        clauses.append(f"{alias}.page = %s")
        params.append(filters.page)
    return clauses, params


def _vector_literal(vector: list[float]) -> str:
    return "[" + ",".join(format(value, ".17g") for value in vector) + "]"


class FragmentsRepository:
    def get_many(self, fragment_ids: list[UUID]) -> dict[UUID, CitedFragment]:
        if not fragment_ids:
            return {}
        with connection() as conn, conn.cursor(row_factory=dict_row) as cursor:
            rows = cursor.execute(
                """
                SELECT id AS fragment_id, text, page
                FROM document_fragments
                WHERE id = ANY(%s)
                """,
                ([str(item) for item in fragment_ids],),
            ).fetchall()
        fragments = [CitedFragment(**row) for row in rows]
        return {fragment.fragment_id: fragment for fragment in fragments}

    def list_for_documents(self, document_ids: tuple[UUID, ...]) -> list[SearchResult]:
        if not document_ids:
            return []
        with connection() as conn, conn.cursor(row_factory=dict_row) as cursor:
            rows = cursor.execute(
                f"""
                SELECT {_RESULT_COLUMNS}, 0.0::float AS score
                FROM document_fragments f
                WHERE f.document_id = ANY(%s)
                ORDER BY f.document_id, f.position
                """,
                ([str(item) for item in document_ids],),
            ).fetchall()
        return [SearchResult(**row) for row in rows]

    def list_existing_ids(self, fragment_ids: list[UUID]) -> set[UUID]:
        if not fragment_ids:
            return set()
        with connection() as conn, conn.cursor() as cursor:
            rows = cursor.execute(
                "SELECT id FROM document_fragments WHERE id = ANY(%s)",
                ([str(item) for item in fragment_ids],),
            ).fetchall()
        return {row[0] for row in rows}

    def list_pending(
        self, model_name: str, document_id: UUID | None = None
    ) -> list[PendingFragment]:
        clauses = ["(embedding_model IS NULL OR embedding_model <> %s)"]
        params: list[object] = [model_name]
        if document_id is not None:
            clauses.append("document_id = %s")
            params.append(str(document_id))
        with connection() as conn, conn.cursor(row_factory=dict_row) as cursor:
            rows = cursor.execute(
                f"""
                SELECT id, document_id, position, text
                FROM document_fragments
                WHERE {" AND ".join(clauses)}
                ORDER BY document_id, position
                """,
                params,
            ).fetchall()
        return [PendingFragment(**row) for row in rows]

    def save_embeddings(
        self, embeddings: list[tuple[UUID, list[float]]], *, model_name: str
    ) -> None:
        if not embeddings:
            return
        with connection() as conn, conn.cursor() as cursor:
            cursor.executemany(
                """
                UPDATE document_fragments
                SET embedding = %s::vector, embedding_model = %s
                WHERE id = %s
                """,
                [
                    (_vector_literal(vector), model_name, str(fragment_id))
                    for fragment_id, vector in embeddings
                ],
            )

    def mark_indexed_if_current(self, document_id: UUID, model_name: str) -> None:
        with connection() as conn:
            conn.execute(
                """
                UPDATE documents d
                SET status = 'indexed', error = NULL, updated_at = now()
                WHERE d.id = %s
                  AND NOT EXISTS (
                      SELECT 1
                      FROM document_fragments f
                      WHERE f.document_id = d.id
                        AND (
                            f.embedding_model IS NULL
                            OR f.embedding_model <> %s
                        )
                  )
                """,
                (str(document_id), model_name),
            )

    def search_vector(
        self,
        query_vector: list[float],
        *,
        model_name: str,
        filters: SearchFilters,
        limit: int,
        min_score: float,
    ) -> list[SearchResult]:
        filter_clauses, filter_params = _filters(filters)
        filter_sql = "".join(f" AND {clause}" for clause in filter_clauses)
        with connection() as conn, conn.cursor(row_factory=dict_row) as cursor:
            rows = cursor.execute(
                f"""
                WITH scored AS (
                    SELECT {_RESULT_COLUMNS},
                           1 - (f.embedding <=> %s::vector) AS score
                    FROM document_fragments f
                    WHERE f.embedding IS NOT NULL
                      AND f.embedding_model = %s
                      {filter_sql}
                )
                SELECT * FROM scored
                WHERE score >= %s
                ORDER BY score DESC, fragment_id
                LIMIT %s
                """,
                [
                    _vector_literal(query_vector),
                    model_name,
                    *filter_params,
                    min_score,
                    limit,
                ],
            ).fetchall()
        return [SearchResult(**row) for row in rows]

    def search_fulltext(
        self,
        query: str,
        *,
        filters: SearchFilters,
        limit: int,
        min_score: float,
    ) -> list[SearchResult]:
        filter_clauses, filter_params = _filters(filters)
        filter_sql = "".join(f" AND {clause}" for clause in filter_clauses)
        with connection() as conn, conn.cursor(row_factory=dict_row) as cursor:
            rows = cursor.execute(
                f"""
                WITH scored AS (
                    SELECT {_RESULT_COLUMNS},
                           ts_rank(f.search_vector, plainto_tsquery('russian', %s))
                               AS score
                    FROM document_fragments f
                    WHERE f.search_vector @@ plainto_tsquery('russian', %s)
                      {filter_sql}
                )
                SELECT * FROM scored
                WHERE score >= %s
                ORDER BY score DESC, fragment_id
                LIMIT %s
                """,
                [query, query, *filter_params, min_score, limit],
            ).fetchall()
        return [SearchResult(**row) for row in rows]

    def search_hybrid(
        self,
        query: str,
        query_vector: list[float],
        *,
        model_name: str,
        filters: SearchFilters,
        limit: int,
        min_score: float,
        vector_min_score: float = -1,
        fulltext_min_score: float = 0,
    ) -> list[SearchResult]:
        filter_clauses, filter_params = _filters(filters)
        filter_sql = "".join(f" AND {clause}" for clause in filter_clauses)
        params = [
            _vector_literal(query_vector),
            model_name,
            *filter_params,
            vector_min_score,
            query,
            query,
            *filter_params,
            fulltext_min_score,
            min_score,
            limit,
        ]
        with connection() as conn, conn.cursor(row_factory=dict_row) as cursor:
            rows = cursor.execute(
                f"""
                WITH vector_scored AS (
                    SELECT f.id, f.embedding <=> %s::vector AS distance
                    FROM document_fragments f
                    WHERE f.embedding IS NOT NULL
                      AND f.embedding_model = %s
                      {filter_sql}
                ),
                vector_candidates AS (
                    SELECT id, ROW_NUMBER() OVER (ORDER BY distance) AS rank
                    FROM vector_scored
                    WHERE 1 - distance >= %s
                    ORDER BY distance
                    LIMIT 50
                ),
                fulltext_scored AS (
                    SELECT f.id,
                           ts_rank(f.search_vector, plainto_tsquery('russian', %s))
                               AS rank_score
                    FROM document_fragments f
                    WHERE f.search_vector @@ plainto_tsquery('russian', %s)
                      {filter_sql}
                ),
                fulltext_candidates AS (
                    SELECT id, ROW_NUMBER() OVER (ORDER BY rank_score DESC) AS rank
                    FROM fulltext_scored
                    WHERE rank_score >= %s
                    ORDER BY rank_score DESC
                    LIMIT 50
                ),
                contributions AS (
                    SELECT id, 1.0 / (60 + rank) AS score FROM vector_candidates
                    UNION ALL
                    SELECT id, 1.0 / (60 + rank) AS score FROM fulltext_candidates
                ),
                merged AS (
                    SELECT id, sum(score) AS score
                    FROM contributions
                    GROUP BY id
                )
                SELECT {_RESULT_COLUMNS}, merged.score
                FROM merged
                JOIN document_fragments f ON f.id = merged.id
                WHERE merged.score >= %s
                ORDER BY merged.score DESC, f.id
                LIMIT %s
                """,
                params,
            ).fetchall()
        return [SearchResult(**row) for row in rows]
