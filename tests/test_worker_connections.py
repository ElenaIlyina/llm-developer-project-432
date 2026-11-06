from contextlib import contextmanager
from types import SimpleNamespace

from app.workers import tasks


def test_generation_does_not_hold_connection_during_llm(monkeypatch):
    borrowed = 0
    states = []
    sent = []

    @contextmanager
    def connection():
        nonlocal borrowed
        borrowed += 1
        try:
            yield object()
        finally:
            borrowed -= 1

    async def llm(*args):
        assert borrowed == 0
        return SimpleNamespace(model_dump_json=lambda: "{}")

    monkeypatch.setattr(tasks, "connection", connection)
    monkeypatch.setattr(tasks.pipeline, "extract", llm)
    monkeypatch.setattr(tasks.pipeline, "generate", llm)
    monkeypatch.setattr(tasks.jobs, "set_status", lambda c, j, s, **kw: states.append(s))
    monkeypatch.setattr(tasks.celery_app, "send_task", lambda *a, **kw: sent.append(kw))
    tasks.generate_card.run("job", "supplier text")
    assert borrowed == 0
    assert states == ["extracting", "generating", "critiquing"]
    assert sent[0]["queue"] == "card.critique"
