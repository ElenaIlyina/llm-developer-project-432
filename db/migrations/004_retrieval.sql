ALTER TABLE chunks
    ADD COLUMN embedding vector(768),
    ADD COLUMN embedding_key TEXT,
    ADD COLUMN embedded_at TIMESTAMPTZ,
    ADD COLUMN search_vector TSVECTOR GENERATED ALWAYS AS (
        setweight(to_tsvector('pg_catalog.russian'::regconfig, text), 'A') ||
        setweight(to_tsvector('pg_catalog.simple'::regconfig, coalesce(sku, '')), 'A')
    ) STORED;
CREATE INDEX chunks_embedding_hnsw_idx ON chunks USING hnsw (embedding vector_cosine_ops);
CREATE INDEX chunks_search_vector_gin_idx ON chunks USING gin (search_vector);
CREATE INDEX chunks_brand_idx ON chunks (lower(brand)) WHERE brand IS NOT NULL;
ALTER TABLE documents
    ADD COLUMN embedding_status TEXT NOT NULL DEFAULT 'pending'
        CHECK (embedding_status IN ('pending', 'indexing', 'ready', 'failed')),
    ADD COLUMN embedding_error TEXT,
    ADD COLUMN embedding_key TEXT;
UPDATE documents SET embedding_status = 'failed', embedding_error = error WHERE status = 'failed';
