CREATE TABLE documents (
    id UUID PRIMARY KEY,
    content_hash CHAR(64) NOT NULL UNIQUE,
    original_filename TEXT NOT NULL,
    storage_path TEXT NOT NULL UNIQUE,
    workflow_id TEXT NOT NULL UNIQUE,
    status TEXT NOT NULL DEFAULT 'new' CHECK (
        status IN ('new', 'parsing', 'indexed', 'failed')
    ),
    error TEXT,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE document_fragments (
    id UUID PRIMARY KEY,
    document_id UUID NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    position INTEGER NOT NULL CHECK (position >= 0),
    text TEXT NOT NULL,
    page INTEGER NOT NULL CHECK (page > 0),
    section TEXT NOT NULL,
    article TEXT,
    brand TEXT,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    UNIQUE (document_id, position)
);

CREATE INDEX document_fragments_document_idx
    ON document_fragments (document_id);
