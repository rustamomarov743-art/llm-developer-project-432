CREATE TABLE llm_calls (
    id UUID PRIMARY KEY,
    job_id UUID REFERENCES jobs(id) ON DELETE CASCADE,
    request_id TEXT,
    model TEXT NOT NULL,
    input_tokens INTEGER NOT NULL CHECK (input_tokens >= 0),
    output_tokens INTEGER NOT NULL CHECK (output_tokens >= 0),
    cost NUMERIC(30, 12) NOT NULL CHECK (cost >= 0),
    duration_ms BIGINT NOT NULL CHECK (duration_ms >= 0),
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX llm_calls_job_id_idx ON llm_calls(job_id);
CREATE INDEX llm_calls_model_idx ON llm_calls(model);
