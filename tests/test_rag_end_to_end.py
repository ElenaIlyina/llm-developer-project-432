"""HTTP + PostgreSQL + Temporal; only model calls/embeddings are replaced."""

import asyncio
import json
import os
import uuid
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from types import SimpleNamespace

import httpx
import psycopg
import pytest
from openpyxl import Workbook
from psycopg import sql
from psycopg.conninfo import make_conninfo
from temporalio.client import Client
from temporalio.worker import Worker

from app.core import db, migrate
from app.llm import client as llm
from app.main import app
from app.rag import embedder
from app.repositories import chunks
from app.routers import workflows as workflow_routes
from app.schemas import CardDraft
from app.services import documents
from app.temporal import client as temporal_client
from app.temporal.tracing import TraceInterceptor
from app.temporal_worker import ACTIVITIES, WORKFLOWS


@pytest.fixture
def rag_database(monkeypatch, tmp_path):
    url = os.getenv("TEST_DATABASE_URL")
    if not url or not os.getenv("TEMPORAL_TEST_HOST"):
        pytest.skip("Set TEST_DATABASE_URL and TEMPORAL_TEST_HOST for RAG end-to-end test")
    schema = "rag_" + uuid.uuid4().hex
    with psycopg.connect(url, autocommit=True) as admin:
        admin.execute(sql.SQL("CREATE SCHEMA {}").format(sql.Identifier(schema)))
        scoped = make_conninfo(url, options=f"-csearch_path={schema},public")
        migrate.migrate(scoped)
        monkeypatch.setattr(db.settings, "database_url", scoped)
        monkeypatch.setattr(documents.settings, "upload_dir", tmp_path / "uploads")
        monkeypatch.setattr(
            embedder, "embed_documents", lambda texts: [[1.0] + [0.0] * 767 for _ in texts]
        )
        monkeypatch.setattr(embedder, "embed_query", lambda text: [1.0] + [0.0] * 767)
        db.close_pool()
        db.open_pool()
        try:
            yield
        finally:
            db.close_pool()
            admin.execute(sql.SQL("DROP SCHEMA {} CASCADE").format(sql.Identifier(schema)))


@pytest.mark.integration
@pytest.mark.temporal
@pytest.mark.asyncio
async def test_upload_normalized_price_regeneration_and_human_approval(
    rag_database, monkeypatch
):
    client = await Client.connect(os.environ["TEMPORAL_TEST_HOST"])
    queue = "rag-e2e-" + uuid.uuid4().hex
    monkeypatch.setattr(temporal_client.settings, "temporal_task_queue", queue)

    async def connect():
        return client

    monkeypatch.setattr(temporal_client, "connect", connect)
    monkeypatch.setattr(workflow_routes, "connect", connect)
    generated = []

    async def model(agent, prompt):
        if agent.name == "RAGCritic.statements":
            payload = json.loads(prompt)
            result = {}
            for atom in payload['statements']:
                decision = {'supported': True, 'source_index': 1,
                            'quote': payload['evidence'][0]['text'], 'reason': 'Подтверждено'}
                if 'fact' not in atom:
                    decision.update(subject='товар', property='характеристика', value=atom['text'])
                result[atom['id']] = decision
            return result
        if agent.name in {"RAGGenerator.evidence", "RAGCritic.evidence"}:
            payload = json.loads(prompt)
            source_index = payload["evidence"][0]["source_index"]
            assignments = {path: [source_index] for path in payload["claims"]}
            if agent.name == "RAGCritic.evidence":
                return {"assignments": assignments, "rejections": []}
            if agent.name == "RAGGenerator.evidence" and len(generated) == 1:
                assignments["/description"] = []
            return assignments
        assert agent.name == "RAGGenerator"
        generated.append(prompt)
        assert '"normalized":"2190 ₽"' in prompt
        assert '"raw":"2 190 ₽"' in prompt
        if len(generated) > 1:
            assert "No verified citation for /description" in prompt
            assert "Numeric price check" in prompt
        return CardDraft(
            title="Чайник KTL-1700",
            description="Мощность 2200 Вт.",
            characteristics={"Мощность": "2200 Вт",
                             "Цена": "190 ₽" if len(generated) == 1 else "2190 ₽"},
            seo={"title": "Чайник KTL-1700", "description": "Мощность 2200 Вт."},
            missing_fields=["Цвет", "Гарантия", "Страна-производитель"],
            confidence=0.4,
        ).model_dump()

    async def run(agent, prompt):
        return SimpleNamespace(final_output=await model(agent, prompt),
                               context_wrapper=SimpleNamespace(usage=SimpleNamespace(
                                   input_tokens=100, output_tokens=20)))

    monkeypatch.setattr(llm, "setup_llm", lambda: None)
    monkeypatch.setattr(llm.Runner, "run", run)
    workbook = Workbook()
    workbook.properties.identifier = queue
    workbook.active.title = "Спецификация"
    workbook.active.append(["Артикул", "Товар", "Бренд", "Мощность", "Цена", "Контакт"])
    workbook.active.append(["KTL-1700", "Чайник", "КеттлПро", "2200 Вт", "2 190 ₽",
                            "person@example.test"])
    content = BytesIO()
    workbook.save(content)
    handle = None
    with ThreadPoolExecutor(max_workers=5) as executor:
        async with Worker(
            client,
            task_queue=queue,
            workflows=WORKFLOWS,
            activities=ACTIVITIES,
            interceptors=[TraceInterceptor()],
            activity_executor=executor,
            max_concurrent_activities=5,
        ):
            async with app.router.lifespan_context(app):
                async with httpx.AsyncClient(
                    transport=httpx.ASGITransport(app=app), base_url="http://test"
                ) as api:
                    try:
                        uploaded = await api.post(
                            "/documents/", files={"file": ("spec.xlsx", content.getvalue())}
                        )
                        assert uploaded.status_code == 202
                        document_id = uploaded.json()["document_id"]
                        document_workflow = client.get_workflow_handle(
                            uploaded.json()["workflow_id"]
                        )
                        await asyncio.wait_for(document_workflow.result(), timeout=60)
                        response = await api.post(
                            "/generate-card",
                            json={"document_ids": [document_id], "product_hint": "KTL-1700"},
                            headers={"Idempotency-Key": queue, "X-Request-ID": "e2e-original"},
                        )
                        assert response.status_code == 202
                        job_id, workflow_id = (
                            response.json()["job_id"],
                            response.json()["workflow_id"],
                        )
                        handle = client.get_workflow_handle(workflow_id)

                        async def state(expected):
                            while True:
                                job = (await api.get(f"/jobs/{job_id}")).json()
                                if job["status"] == expected:
                                    return job
                                assert job["status"] != "failed", job
                                await asyncio.sleep(0.05)

                        review = await asyncio.wait_for(state("awaiting_approval"), timeout=60)
                        assert review["citations_valid"] and not review["citation_errors"]
                        assert review["result"]["characteristics"]["Цена"] == "2190 ₽"
                        assert len(generated) == 2
                        with db.connection() as conn:
                            rows = conn.execute(
                                "SELECT request_id, count(*) FROM model_calls WHERE job_id=%s GROUP BY request_id",
                                (job_id,),
                            ).fetchall()
                        assert len(rows) == 1 and rows[0][0] == "e2e-original" and rows[0][1] >= 5
                        assert response.headers["X-Request-ID"] == "e2e-original"
                        assert review["security_report"]["masked"][0]["findings"][0]["category"] == "EMAIL"
                        assert all("person@example.test" not in prompt for prompt in generated)
                        assert all("[EMAIL_1]" in prompt for prompt in generated)
                        assert review["result"]["missing_fields"] == [
                            "Цвет",
                            "Гарантия",
                            "Страна-производитель",
                        ]
                        source_ids = [source["chunk_id"] for source in review["result"]["sources"]]
                        assert set(source_ids) <= set(chunks.get_chunks_by_ids(source_ids))
                        assert set(source_ids) <= {
                            source["chunk_id"] for source in review["retrieval_context"]["sources"]
                        }
                        assert (
                            await api.post(f"/workflows/{workflow_id}/approve")
                        ).status_code == 200
                        approved = await asyncio.wait_for(state("approved"), timeout=15)
                        assert approved["result"]["sources"]
                        await asyncio.wait_for(handle.result(), timeout=15)
                        repeat = await api.post(
                            "/generate-card",
                            json={"document_ids": [document_id], "product_hint": "changed hint"},
                            headers={"Idempotency-Key": queue},
                        )
                        assert repeat.json()["job_id"] == job_id
                        history = await handle.fetch_history()
                        states = []
                        for event in history.events:
                            if event.HasField("activity_task_scheduled_event_attributes"):
                                attrs = event.activity_task_scheduled_event_attributes
                                if attrs.activity_type.name == "status_activity":
                                    values = await client.data_converter.decode(
                                        attrs.input.payloads
                                    )
                                    states.append(values[1])
                        assert states[:3] == ["parsing", "indexing", "searching"]
                        assert (
                            "validating" in states
                            and "regenerating" in states
                            and "critiquing" in states
                        )
                        assert states[-2:] == ["awaiting_approval", "approved"]
                    finally:
                        if handle is not None:
                            try:
                                await handle.terminate(reason="test cleanup")
                            except Exception:
                                pass
