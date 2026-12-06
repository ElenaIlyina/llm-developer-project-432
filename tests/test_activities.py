from unittest.mock import AsyncMock

import pytest
from openai import APIStatusError
from temporalio.exceptions import ApplicationError

from app.temporal import activities


@pytest.mark.asyncio
async def test_permanent_provider_error_does_not_retry_the_activity(monkeypatch):
    error = APIStatusError.__new__(APIStatusError)
    error.status_code = 401
    monkeypatch.setattr(activities.pipeline, "extract", AsyncMock(side_effect=error))
    with pytest.raises(ApplicationError) as exc:
        await activities.extract_activity("text")
    assert exc.value.non_retryable
    assert exc.value.type == "PermanentLLMError"


def test_repeated_status_activity_uses_same_logical_attempt(monkeypatch):
    updates = []
    monkeypatch.setattr(activities.jobs, "update_job", lambda *a, **kw: updates.append((a, kw)))
    activities.status_activity("job", "generating", 2)
    activities.status_activity("job", "generating", 2)
    assert [kwargs["attempts"] for _, kwargs in updates] == [2, 2]
