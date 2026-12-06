"""Reproducible local cosine calibration; no database or generative model is needed."""

import argparse
import hashlib
import json
from importlib.metadata import version
from pathlib import Path

from app.core.config import settings
from app.parsers.chunker import chunk_blocks
from app.parsers.normalizer import normalize_blocks
from app.parsers.types import DocumentParseError
from app.rag import embedder
from app.services.documents import PARSERS

ROOT = Path(__file__).resolve().parents[2]


def choose_threshold(pairs: list[tuple[float, bool]]) -> dict:
    scores = sorted({score for score, _ in pairs})
    candidates = [0.0, 1.0] + [
        (a + b) / 2 for a, b in zip(scores, scores[1:]) if 0 <= (a + b) / 2 <= 1
    ]
    results = []
    for threshold in candidates:
        tp = sum(score >= threshold and relevant for score, relevant in pairs)
        fp = sum(score >= threshold and not relevant for score, relevant in pairs)
        fn = sum(score < threshold and relevant for score, relevant in pairs)
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        results.append(
            {
                "threshold": threshold,
                "precision": precision,
                "recall": recall,
                "f1": f1,
                "true_positive": tp,
                "false_positive": fp,
                "false_negative": fn,
            }
        )
    return max(
        results, key=lambda row: (row["f1"], row["precision"], row["recall"], -row["threshold"])
    )


def calibrate(data_dir: Path, queries_file: Path) -> dict:
    corpus, skipped = [], []
    for path in sorted(data_dir.iterdir()):
        format = path.suffix.lower().lstrip(".")
        if format not in PARSERS:
            continue
        try:
            blocks = normalize_blocks(PARSERS[format](path))
        except DocumentParseError as exc:
            skipped.append({"filename": path.name, "reason": str(exc)})
            continue
        document_id = hashlib.sha256(path.read_bytes()).hexdigest()
        for chunk in chunk_blocks(blocks, document_id, settings.chunk_size, settings.chunk_overlap):
            corpus.append(
                {
                    "filename": path.name,
                    "chunk_id": chunk.id,
                    "page": chunk.page,
                    "text": chunk.text,
                }
            )
    if not corpus:
        raise ValueError("No readable documents for calibration")
    queries = json.loads(queries_file.read_text())
    doc_vectors = embedder.embed_documents([row["text"] for row in corpus])
    pairs, results = [], []
    for case in queries:
        vector = embedder.embed_query(case["query"])
        hits = []
        for chunk, embedding in zip(corpus, doc_vectors):
            score = sum(a * b for a, b in zip(vector, embedding))
            relevant = any(
                chunk["filename"] == label["filename"]
                and label["contains"].casefold() in chunk["text"].casefold()
                for label in case["relevant"]
            )
            pairs.append((score, relevant))
            hits.append(
                {
                    "chunk_id": chunk["chunk_id"],
                    "filename": chunk["filename"],
                    "page": chunk["page"],
                    "score": score,
                    "relevant": relevant,
                }
            )
        results.append({"query": case["query"], "hits": sorted(hits, key=lambda h: -h["score"])})
    return {
        "model": settings.embedding_model,
        "revision": settings.embedding_revision,
        "dimension": settings.embedding_dim,
        "embedding_key": embedder.embedding_key(),
        "document_prefix": settings.embedding_document_prefix,
        "query_prefix": settings.embedding_query_prefix,
        "chunk_size": settings.chunk_size,
        "chunk_overlap": settings.chunk_overlap,
        "runtime": {
            name: version(name) for name in ["torch", "sentence-transformers", "transformers"]
        },
        "chunk_count": len(corpus),
        "query_count": len(queries),
        "skipped": skipped,
        "selection": choose_threshold(pairs),
        "queries": results,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--queries", type=Path, default=ROOT / "evals/retrieval_queries.json")
    parser.add_argument("--output", type=Path, default=ROOT / "evals/retrieval_calibration.json")
    args = parser.parse_args()
    result = calibrate(args.data_dir, args.queries)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(result["selection"], ensure_ascii=False))


if __name__ == "__main__":
    main()
