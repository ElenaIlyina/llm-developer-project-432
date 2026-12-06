import hashlib
from io import BytesIO
from pathlib import Path
from unittest.mock import Mock

import pytest

from app.services import documents as service

DATA = Path(__file__).resolve().parents[1] / "data"


@pytest.fixture
def repository(monkeypatch, tmp_path):
    records, fragments = {}, {}

    def create(**kwargs):
        key = kwargs["sha256"]
        if key not in records:
            records[key] = {
                **kwargs,
                "id": key,
                "storage_key": key,
                "status": "new",
                "chunk_count": 0,
                "error": None,
                "job_id": "job-" + key,
            }
        return dict(records[key])

    def parsing(key):
        records[key]["status"] = "parsing"
        return "parsing"

    def indexed(key, chunks):
        fragments[key] = chunks
        records[key].update(status="indexed", chunk_count=len(chunks))
        return "indexed"

    def failed(key, error):
        records[key].update(status="failed", error=error, chunk_count=0)

    monkeypatch.setattr(service.settings, "upload_dir", tmp_path / "uploads")
    monkeypatch.setattr(service.documents, "create_document", create)
    monkeypatch.setattr(service.documents, "get_document", lambda key: dict(records[key]))
    monkeypatch.setattr(service.documents, "mark_parsing", parsing)
    monkeypatch.setattr(service.documents, "save_indexed", indexed)
    monkeypatch.setattr(service.documents, "mark_failed", failed)
    return records, fragments


@pytest.mark.parametrize(
    "name", ["blender_passport.pdf", "blender_kp.docx", "kettle_manual.pdf", "kettle_spec.xlsx"]
)
def test_supplied_documents_end_up_indexed_with_metadata(repository, name):
    records, fragments = repository
    data = (DATA / name).read_bytes()
    doc = service.store_upload(BytesIO(data), name)
    result = service.process_document(doc["id"], 300, 40)
    assert result["status"] == "indexed"
    assert records[doc["id"]]["chunk_count"] > 0
    assert all(
        chunk.document_id == doc["id"] and chunk.page > 0 and chunk.section
        for chunk in fragments[doc["id"]]
    )
    again = service.store_upload(BytesIO(data), "renamed" + Path(name).suffix)
    assert again["id"] == doc["id"] == hashlib.sha256(data).hexdigest()
    assert len(records) == 1
    ids = [chunk.id for chunk in fragments[doc["id"]]]
    service.process_document(doc["id"], 300, 40)
    assert [chunk.id for chunk in fragments[doc["id"]]] == ids


def test_scan_is_failed_with_reason_not_a_silent_empty_result(repository):
    records, fragments = repository
    doc = service.store_upload(BytesIO((DATA / "boiler_scan.pdf").read_bytes()), "scan.pdf")
    assert service.process_document(doc["id"], 300, 40)["status"] == "failed"
    assert "no text layer" in records[doc["id"]]["error"]
    assert not fragments


@pytest.mark.parametrize(
    "name,data,limit,status",
    [
        ("file.exe", b"content", 100, 415),
        ("file.pdf", b"", 100, 400),
        ("file.docx", b"123456", 5, 413),
    ],
)
def test_upload_rejects_wrong_extension_empty_or_oversized_file(
    monkeypatch, tmp_path, name, data, limit, status
):
    monkeypatch.setattr(service.settings, "upload_dir", tmp_path)
    monkeypatch.setattr(service.settings, "max_upload_bytes", limit)
    create = Mock()
    monkeypatch.setattr(service.documents, "create_document", create)
    with pytest.raises(service.InvalidUpload) as error:
        service.store_upload(BytesIO(data), name)
    assert error.value.status_code == status
    create.assert_not_called()
    assert not list(tmp_path.iterdir())
