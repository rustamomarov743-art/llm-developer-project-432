ALTER TABLE jobs
    ADD COLUMN document_ids UUID[] NOT NULL DEFAULT '{}',
    ADD COLUMN hint TEXT;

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
            'completed',
            'rejected',
            'failed'
        )
    );
