ALTER TABLE jobs
    ADD COLUMN retrieval_context JSONB,
    ADD COLUMN citation_errors JSONB NOT NULL DEFAULT '[]'::jsonb,
    ADD COLUMN citations_valid BOOLEAN;
