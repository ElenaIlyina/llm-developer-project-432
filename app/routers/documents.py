from fastapi import APIRouter, File, HTTPException, Query, UploadFile
from starlette.concurrency import run_in_threadpool
from temporalio.service import RPCError

from app.repositories import chunks, documents
from app.schemas.documents import DocumentOut
from app.services.documents import InvalidUpload, store_upload
from app.temporal.client import ensure_document_started

router = APIRouter(tags=["documents"])


def _response(doc: dict) -> dict:
    return {**doc, "document_id": doc["id"], "workflow_id": f"document-{doc['id']}"}


@router.post("/documents/", status_code=202, response_model=DocumentOut)
async def upload_document(file: UploadFile = File(...)):
    try:
        doc = await run_in_threadpool(store_upload, file.file, file.filename)
    except InvalidUpload as exc:
        raise HTTPException(exc.status_code, str(exc)) from exc
    finally:
        await file.close()
    try:
        await ensure_document_started(doc)
    except (RPCError, OSError, RuntimeError) as exc:
        raise HTTPException(
            503,
            detail={
                "message": "Temporal unavailable; upload the same file again to retry",
                "document_id": doc["id"],
            },
        ) from exc
    return _response(doc)


@router.get("/documents/{document_id}", response_model=DocumentOut)
def document_status(document_id: str):
    doc = documents.get_document(document_id)
    if doc is None:
        raise HTTPException(404, "document not found")
    return _response(doc)


@router.get("/documents/{document_id}/chunks")
def document_chunks(
    document_id: str, limit: int = Query(100, ge=1, le=200), offset: int = Query(0, ge=0)
):
    if documents.get_document(document_id) is None:
        raise HTTPException(404, "document not found")
    return {"document_id": document_id, "chunks": chunks.list_chunks(document_id, limit, offset)}
