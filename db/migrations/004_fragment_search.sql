ALTER TABLE document_fragments
    ADD COLUMN embedding vector(768),
    ADD COLUMN embedding_model TEXT,
    ADD COLUMN search_vector tsvector GENERATED ALWAYS AS (
        to_tsvector('russian', text)
    ) STORED,
    ADD CONSTRAINT document_fragments_embedding_model_check CHECK (
        (embedding IS NULL) = (embedding_model IS NULL)
    );

CREATE INDEX document_fragments_embedding_idx
    ON document_fragments USING hnsw (embedding vector_cosine_ops);

CREATE INDEX document_fragments_search_vector_idx
    ON document_fragments USING gin (search_vector);
