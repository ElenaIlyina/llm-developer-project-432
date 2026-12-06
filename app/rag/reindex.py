"""Fill missing/stale embeddings with short database operations and CPU work in between."""

import argparse

from app.core.config import settings
from app.core.db import close_pool, open_pool
from app.core.logging import get_logger, setup_logging
from app.rag import embedder
from app.repositories import chunks, documents

log = get_logger(__name__)


def reindex(document_id: str | None = None) -> int:
    key = embedder.embedding_key()
    after, updated, touched = "", 0, set()
    while rows := chunks.pending_embeddings(key, settings.embedding_batch_size, document_id, after):
        doc_ids = {row["document_id"] for row in rows}
        for doc_id in doc_ids - touched:
            documents.set_embedding_state(doc_id, "indexing", key)
        touched.update(doc_ids)
        try:
            vectors = embedder.embed_documents([row["text"] for row in rows])
            count = chunks.write_embeddings(rows, vectors, key)
        except Exception as exc:
            for doc_id in doc_ids:
                documents.set_embedding_state(doc_id, "failed", key, type(exc).__name__)
            documents.finalize_embeddings(key, document_id)
            raise
        updated += count
        after = rows[-1]["id"]
        log.info("embedding_batch_indexed", batch=len(rows), updated=updated, embedding_key=key)
    if document_id:
        touched.add(document_id)
    for doc_id in touched:
        summary = documents.embedding_summary(doc_id, key)
        ready = summary["total"] > 0 and summary["total"] == summary["embedded"]
        documents.set_embedding_state(doc_id, "ready" if ready else "pending", key)
    documents.finalize_embeddings(key, document_id)
    log.info("embedding_reindex_finished", updated=updated, embedding_key=key)
    return updated


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--document-id")
    args = parser.parse_args()
    setup_logging()
    open_pool()
    try:
        reindex(args.document_id)
    finally:
        close_pool()


if __name__ == "__main__":
    main()
