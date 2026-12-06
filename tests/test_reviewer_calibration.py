import json
from pathlib import Path
from unittest.mock import AsyncMock

import pytest

from app.evals import calibrate_review
from app.evals.judge import JudgeVerdict
from app.rag.context import claim_fields
from app.schemas.cards import CardDraft


def test_human_labels_only_name_existing_claims():
    cases = json.loads((Path(__file__).parents[1] / "evals/reviewer_cases.json").read_text())
    assert len({c["id"] for c in cases}) == len(cases) >= 8
    for case in cases:
        assert set(case["unsupported_fields"]) <= claim_fields(
            CardDraft.model_validate(case["card"])
        )


@pytest.mark.asyncio
async def test_reviewer_failure_is_unknown_and_mismatch_is_preserved(monkeypatch):
    judge = AsyncMock(side_effect=[RuntimeError("unavailable"), JudgeVerdict(grounded=True)])
    review = AsyncMock(return_value=([], ["No evidence"]))
    monkeypatch.setattr(calibrate_review, "judge_card", judge)
    monkeypatch.setattr(calibrate_review, "review_claims", review)
    cases = [
        {
            "id": "probe",
            "card": {"title": "Product", "description": "Facts"},
            "sources": [{"chunk_id": "test", "text": "Product Facts"}],
            "unsupported_fields": [],
        }
    ]
    report = await calibrate_review.measure(cases, repeat=2)
    assert report["summary"]["judge"] == {"attempts": 2, "errors": 1, "matches": 1, "accuracy": 1.0}
    assert report["summary"]["critic"]["matches"] == 0
    assert report["rows"][0]["matches_label"] is None
    assert all("unsupported_fields" not in call.args[0] for call in judge.call_args_list)
