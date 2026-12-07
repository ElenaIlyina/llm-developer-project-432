"""File storage and ingestion orchestration, executed outside HTTP/event-loop threads."""

import hashlib
import os
import re
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import BinaryIO

from app.core.config import settings
from app.core.logging import get_logger
from app.parsers import docx, pdf, xlsx
from app.parsers.chunker import chunk_blocks
from app.parsers.normalizer import normalize_blocks
from app.parsers.types import DocumentParseError
from app.repositories import documents

log = get_logger(__name__)
PARSERS = {"pdf": pdf.parse, "docx": docx.parse, "xlsx": xlsx.parse}


class InvalidUpload(ValueError):
    def __init__(self, message: str, status_code: int):
        super().__init__(message)
        self.status_code = status_code


def store_upload(stream: BinaryIO, filename: str | None) -> dict:
    filename = Path((filename or "").replace("\\", "/")).name
    format = Path(filename).suffix.lower().lstrip(".")
    if format not in PARSERS:
        raise InvalidUpload("Supported file extensions: .pdf, .docx, .xlsx", 415)
    root = settings.upload_dir.resolve()
    root.mkdir(parents=True, exist_ok=True)
    digest, size = hashlib.sha256(), 0
    staged = None
    try:
        with NamedTemporaryFile(dir=root, prefix=".upload-", delete=False) as output:
            staged = Path(output.name)
            while piece := stream.read(1024 * 1024):
                size += len(piece)
                if size > settings.max_upload_bytes:
                    raise InvalidUpload(f"File exceeds {settings.max_upload_bytes} bytes", 413)
                digest.update(piece)
                output.write(piece)
        if size == 0:
            raise InvalidUpload("File is empty", 400)
        sha256 = digest.hexdigest()
        try:
            os.link(staged, root / sha256)
        except FileExistsError:
            pass  # Only complete immutable files are ever published at this name.
        return documents.create_document(
            sha256=sha256, filename=filename, format=format, size_bytes=size
        )
    finally:
        if staged is not None:
            staged.unlink(missing_ok=True)


def process_document(document_id: str, chunk_size: int, chunk_overlap: int) -> dict:
    doc = documents.get_document(document_id)
    if doc is None:
        raise KeyError(f"Document not found: {document_id}")
    if doc["status"] in {"indexed", "failed"}:
        return {"document_id": document_id, "status": doc["status"]}
    state = documents.mark_parsing(document_id)
    if state != "parsing":
        return {"document_id": document_id, "status": state}
    try:
        if not re.fullmatch(r"[a-f0-9]{64}", doc["storage_key"]):
            raise DocumentParseError("Invalid stored file identity")
        path = settings.upload_dir.resolve() / doc["storage_key"]
        blocks = PARSERS[doc["format"]](path)
        parsed_chunks = chunk_blocks(
            normalize_blocks(blocks), document_id, chunk_size, chunk_overlap
        )
        if not parsed_chunks:
            raise DocumentParseError("Document contains no usable text after normalization")
    except (DocumentParseError, FileNotFoundError) as exc:
        error = (
            str(exc) if isinstance(exc, DocumentParseError) else "Stored document file is missing"
        )
        documents.mark_failed(document_id, error)
        log.warning("document_rejected", document_id=document_id, error=error)
        return {"document_id": document_id, "status": "failed"}
    state = documents.save_indexed(document_id, parsed_chunks)
    log.info("document_indexed", document_id=document_id, chunk_count=len(parsed_chunks))
    return {"document_id": document_id, "status": state}



def parse_to_chunks(data: bytes, kind: str, document_id: str) -> list[dict]:
    """Parse an in-memory document without storing it or starting a workflow."""
    if kind == "pdf":
        blocks = pdf.parse_pdf(data)
    elif kind == "docx":
        blocks = docx.parse_docx(data)
    elif kind == "xlsx":
        from tempfile import TemporaryDirectory

        with TemporaryDirectory() as directory:
            path = Path(directory) / "source.xlsx"
            path.write_bytes(data)
            blocks = xlsx.parse(path)
    else:
        raise InvalidUpload("Unsupported document format", 415)
    chunks = chunk_blocks(normalize_blocks(blocks), document_id)
    return [{"id": c.id, "text": c.text, "metadata": c["metadata"]} for c in chunks]
