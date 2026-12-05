CREATE TABLE jobs (
    id UUID PRIMARY KEY,
    idempotency_key TEXT NOT NULL UNIQUE,
    request_hash TEXT NOT NULL,
    input_text TEXT NOT NULL,
    workflow_id TEXT NOT NULL UNIQUE,
    status TEXT NOT NULL DEFAULT 'pending' CHECK (
        status IN (
            'pending',
            'extracting',
            'generating',
            'reviewing',
            'awaiting_confirmation',
            'completed',
            'rejected',
            'failed'
        )
    ),
    result JSONB,
    review_comments JSONB NOT NULL DEFAULT '[]'::jsonb,
    error TEXT,
    revision_count INTEGER NOT NULL DEFAULT 0 CHECK (revision_count >= 0),
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now()
);
