ALTER TABLE document_fragments
    DROP CONSTRAINT document_fragments_document_id_fkey;

ALTER TABLE documents
    ALTER COLUMN id TYPE text,
    ALTER COLUMN original_filename SET DEFAULT '',
    ALTER COLUMN storage_path DROP NOT NULL,
    ALTER COLUMN workflow_id DROP NOT NULL,
    ADD COLUMN filename TEXT,
    ADD COLUMN kind TEXT;

ALTER TABLE document_fragments
    ALTER COLUMN id TYPE text,
    ALTER COLUMN document_id TYPE text;

ALTER TABLE document_fragments
    ADD CONSTRAINT document_fragments_document_id_fkey
    FOREIGN KEY (document_id) REFERENCES documents(id) ON DELETE CASCADE;

CREATE TABLE chunks (
    id TEXT PRIMARY KEY,
    doc_id TEXT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    ordinal INTEGER NOT NULL,
    text TEXT NOT NULL,
    metadata JSONB NOT NULL DEFAULT '{}',
    suspicious BOOLEAN NOT NULL DEFAULT FALSE,
    embedding vector(768),
    tsv tsvector GENERATED ALWAYS AS (
        to_tsvector('russian', text)
    ) STORED,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    UNIQUE (doc_id, ordinal)
);

CREATE INDEX chunks_doc_idx ON chunks(doc_id);
CREATE INDEX chunks_embedding_idx ON chunks
    USING hnsw (embedding vector_cosine_ops);
CREATE INDEX chunks_tsv_idx ON chunks USING gin(tsv);
