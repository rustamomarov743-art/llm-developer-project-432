from psycopg import Connection

from app.core.config import settings
from app.rag.embedder import embed_query

RRF_K = 60


def upsert_embeddings(conn: Connection, items: list[tuple[str, list[float]]]) -> int:
    if not items:
        return 0
    with conn.cursor() as cursor:
        cursor.executemany(
            "UPDATE chunks SET embedding = %s::vector WHERE id = %s",
            [(_vec_str(vector), chunk_id) for chunk_id, vector in items],
        )
    return len(items)


def _vec_str(vector: list[float]) -> str:
    return "[" + ",".join(f"{value:.6f}" for value in vector) + "]"


def chunks_without_embedding(
    conn: Connection, limit: int = 256, doc_id: str | None = None
) -> list[tuple[str, str]]:
    sql = "SELECT id, text FROM chunks WHERE embedding IS NULL"
    args: list = []
    if doc_id:
        sql += " AND doc_id = %s"
        args.append(doc_id)
    sql += " LIMIT %s"
    args.append(limit)
    with conn.cursor() as cursor:
        cursor.execute(sql, args)
        return cursor.fetchall()


def search_vector(
    conn: Connection,
    query: str,
    *,
    top_k: int | None = None,
    doc_ids: list[str] | None = None,
    threshold: float | None = None,
) -> list[dict]:
    top_k = top_k or settings.retrieval_top_k
    threshold = settings.retrieval_threshold if threshold is None else threshold
    vector = _vec_str(embed_query(query))
    sql = """
        SELECT c.id, c.doc_id, c.text, c.metadata, d.filename,
               1 - (c.embedding <=> %s::vector) AS score
        FROM chunks c
        JOIN documents d ON d.id = c.doc_id
        WHERE c.embedding IS NOT NULL AND d.status = 'indexed'
    """
    args: list = [vector]
    if doc_ids:
        sql += " AND c.doc_id = ANY(%s)"
        args.append(doc_ids)
    sql += " ORDER BY c.embedding <=> %s::vector LIMIT %s"
    args += [vector, top_k * 3]
    with conn.cursor() as cursor:
        cursor.execute(sql, args)
        rows = cursor.fetchall()
    return [
        _row_to_dict(row) for row in rows if row[5] is not None and row[5] >= threshold
    ][:top_k]


def search_fts(
    conn: Connection,
    query: str,
    *,
    top_k: int | None = None,
    doc_ids: list[str] | None = None,
) -> list[dict]:
    top_k = top_k or settings.retrieval_top_k
    sql = """
        SELECT c.id, c.doc_id, c.text, c.metadata, d.filename,
               ts_rank(c.tsv, q.query) AS score
        FROM chunks c
        JOIN documents d ON d.id = c.doc_id,
             LATERAL (
               SELECT CASE
                        WHEN qt = '' THEN to_tsquery('russian', 'x & !x')
                        ELSE to_tsquery('russian', replace(qt, ' & ', ' | '))
                      END AS query
               FROM (SELECT plainto_tsquery('russian', %s)::text AS qt) _q
             ) q
        WHERE c.tsv @@ q.query AND d.status = 'indexed'
    """
    args: list = [query]
    if doc_ids:
        sql += " AND c.doc_id = ANY(%s)"
        args.append(doc_ids)
    sql += " ORDER BY score DESC LIMIT %s"
    args.append(top_k)
    with conn.cursor() as cursor:
        cursor.execute(sql, args)
        rows = cursor.fetchall()
    return [_row_to_dict(row) for row in rows]


def search_hybrid(
    conn: Connection,
    query: str,
    *,
    top_k: int | None = None,
    doc_ids: list[str] | None = None,
    threshold: float | None = None,
) -> list[dict]:
    top_k = top_k or settings.retrieval_top_k
    threshold = settings.retrieval_threshold if threshold is None else threshold
    vector = _vec_str(embed_query(query))
    sql = """
        WITH vec AS (
            SELECT c.id,
                   ROW_NUMBER() OVER (ORDER BY c.embedding <=> %s::vector) AS rank,
                   1 - (c.embedding <=> %s::vector) AS cosine
            FROM chunks c
            JOIN documents d ON d.id = c.doc_id
            WHERE c.embedding IS NOT NULL AND d.status = 'indexed'
    """
    args: list = [vector, vector]
    if doc_ids:
        sql += " AND c.doc_id = ANY(%s)"
        args.append(doc_ids)
    sql += """
            LIMIT %s
        ), fts AS (
            SELECT c.id,
                   ROW_NUMBER() OVER (
                       ORDER BY ts_rank(c.tsv, q.query) DESC
                   ) AS rank
            FROM chunks c
            JOIN documents d ON d.id = c.doc_id,
                 LATERAL (
                   SELECT CASE
                            WHEN qt = '' THEN to_tsquery('russian', 'x & !x')
                            ELSE to_tsquery('russian', replace(qt, ' & ', ' | '))
                          END AS query
                   FROM (SELECT plainto_tsquery('russian', %s)::text AS qt) _q
                 ) q
            WHERE c.tsv @@ q.query AND d.status = 'indexed'
    """
    args += [top_k * 2, query]
    if doc_ids:
        sql += " AND c.doc_id = ANY(%s)"
        args.append(doc_ids)
    sql += """
            LIMIT %s
        )
        SELECT c.id, c.doc_id, c.text, c.metadata, d.filename,
               COALESCE(1.0 / (%s + v.rank), 0)
                   + COALESCE(1.0 / (%s + f.rank), 0) AS rrf_score,
               1 - (c.embedding <=> %s::vector) AS vec_score
        FROM chunks c
        JOIN documents d ON d.id = c.doc_id
        LEFT JOIN vec v ON v.id = c.id
        LEFT JOIN fts f ON f.id = c.id
        WHERE (v.id IS NOT NULL OR f.id IS NOT NULL)
          AND (f.id IS NOT NULL OR v.id IS NULL OR v.cosine >= %s)
    """
    args += [top_k * 2, RRF_K, RRF_K, vector, threshold]
    sql += " ORDER BY rrf_score DESC LIMIT %s"
    args.append(top_k)
    with conn.cursor() as cursor:
        cursor.execute(sql, args)
        rows = cursor.fetchall()
    return [
        {
            **_row_to_dict((row[0], row[1], row[2], row[3], row[4], row[6])),
            "rrf_score": float(row[5]),
        }
        for row in rows
    ]


def get_chunks_by_ids(conn: Connection, ids: list[str]) -> dict[str, dict]:
    if not ids:
        return {}
    rows = conn.execute(
        "SELECT id, doc_id, text, metadata FROM chunks WHERE id = ANY(%s)",
        (ids,),
    ).fetchall()
    return {
        chunk_id: {"doc_id": doc_id, "text": text, "metadata": metadata or {}}
        for chunk_id, doc_id, text, metadata in rows
    }


def _row_to_dict(row) -> dict:
    return {
        "chunk_id": row[0],
        "doc_id": row[1],
        "text": row[2],
        "metadata": row[3] if isinstance(row[3], dict) else {},
        "filename": row[4],
        "score": float(row[5]) if row[5] is not None else None,
    }


def get_chunks_by_doc_ids(conn: Connection, doc_ids: list[str]) -> list[dict]:
    if not doc_ids:
        return []
    rows = conn.execute(
        """
        SELECT c.id, c.doc_id, c.text, c.metadata, d.filename, c.ordinal
        FROM chunks c
        JOIN documents d ON d.id = c.doc_id
        WHERE c.doc_id = ANY(%s)
        ORDER BY c.doc_id, c.ordinal
        """,
        (doc_ids,),
    ).fetchall()
    return [
        {
            "chunk_id": chunk_id,
            "doc_id": doc_id,
            "ordinal": ordinal,
            "page": (metadata or {}).get("page"),
            "text": text,
            "metadata": (metadata or {}) | {"ordinal": ordinal},
            "filename": filename,
        }
        for chunk_id, doc_id, text, metadata, filename, ordinal in rows
    ]
