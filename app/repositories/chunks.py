from psycopg import Connection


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
            "metadata": metadata or {},
            "filename": filename,
        }
        for chunk_id, doc_id, text, metadata, filename, ordinal in rows
    ]
