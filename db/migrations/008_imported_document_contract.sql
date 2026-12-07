-- Imported, already indexed documents may have no local upload or ingestion job.
ALTER TABLE documents ADD COLUMN content_hash TEXT, ADD COLUMN kind TEXT;
ALTER TABLE documents ALTER COLUMN storage_key DROP NOT NULL,
    ALTER COLUMN size_bytes DROP NOT NULL, ALTER COLUMN job_id DROP NOT NULL;
UPDATE documents SET content_hash=sha256, kind=format;
ALTER TABLE documents ADD CONSTRAINT documents_import_metadata CHECK (
    status='indexed' OR (storage_key IS NOT NULL AND size_bytes IS NOT NULL AND job_id IS NOT NULL)
);
CREATE FUNCTION synchronize_document_names() RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
    IF NEW.sha256 IS NOT NULL AND NEW.content_hash IS NOT NULL AND NEW.sha256<>NEW.content_hash THEN
        RAISE EXCEPTION 'Conflicting document hashes';
    END IF;
    IF NEW.format IS NOT NULL AND NEW.kind IS NOT NULL AND NEW.format<>NEW.kind THEN
        RAISE EXCEPTION 'Conflicting document formats';
    END IF;
    NEW.sha256 := coalesce(NEW.sha256, NEW.content_hash);
    NEW.content_hash := NEW.sha256;
    NEW.format := coalesce(NEW.format, NEW.kind);
    NEW.kind := NEW.format;
    RETURN NEW;
END;
$$;
CREATE TRIGGER documents_names BEFORE INSERT OR UPDATE ON documents
    FOR EACH ROW EXECUTE FUNCTION synchronize_document_names();
ALTER TABLE chunks ADD COLUMN doc_id TEXT;
UPDATE chunks SET doc_id=document_id;
CREATE FUNCTION synchronize_chunk_names() RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
    IF NEW.doc_id IS NOT NULL AND NEW.document_id IS NOT NULL AND NEW.doc_id<>NEW.document_id THEN
        RAISE EXCEPTION 'Conflicting chunk document identifiers';
    END IF;
    NEW.document_id := coalesce(NEW.document_id, NEW.doc_id);
    NEW.doc_id := NEW.document_id;
    NEW.page := coalesce(NEW.page, (NEW.metadata->>'page')::integer, 1);
    NEW.section := coalesce(NEW.section, NEW.metadata->>'section', 'Основной текст');
    RETURN NEW;
END;
$$;
CREATE TRIGGER chunks_names BEFORE INSERT OR UPDATE ON chunks
    FOR EACH ROW EXECUTE FUNCTION synchronize_chunk_names();
