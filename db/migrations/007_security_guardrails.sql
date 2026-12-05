ALTER TABLE jobs
    DROP CONSTRAINT jobs_status_check;

ALTER TABLE jobs
    ADD CONSTRAINT jobs_status_check CHECK (
        status IN (
            'pending',
            'parsing',
            'indexing',
            'searching',
            'extracting',
            'generating',
            'reviewing',
            'awaiting_confirmation',
            'security_review',
            'completed',
            'rejected',
            'failed'
        )
    ),
    ADD COLUMN security_report JSONB;

ALTER TABLE llm_calls
    ADD COLUMN operation TEXT NOT NULL DEFAULT 'generation';
