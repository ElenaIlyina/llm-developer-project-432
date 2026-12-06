import json
from unittest.mock import AsyncMock

import pytest

from app.evals import judge
from app.evals.metrics import characteristic_score, normalize


def test_units_decimal_commas_and_whitespace():
    assert normalize("800 Вт.") == normalize("800 вт")
    assert normalize("1,5 л") == normalize("1.5 л")
    assert normalize("2 190 ₽") == normalize("2190 ₽")
    result = characteristic_score(
        {"characteristics": {"Мощность": "800 вт.", "Объём": "1.5 л"}},
        {"Мощность": "800 Вт", "Объём": "1,5 л", "Гарантия": "24 месяца"},
    )
    assert result["matched"] == 2 and result["score"] == 2 / 3


@pytest.mark.asyncio
async def test_judge_gets_card_and_evidence_and_strict_verdict(monkeypatch):
    call = AsyncMock(return_value={"grounded": False, "unsupported_fields": ["/description"]})
    monkeypatch.setattr(judge, "screened_model_call", call)
    verdict = await judge.judge_card(
        {"title": "Чайник", "description": "2200 Вт"},
        {"sources": [{"chunk_id": "c1", "text": "Мощность 1800 Вт"}]},
    )
    assert not verdict.grounded
    assert call.call_args.args[0].name == "EvaluationJudge"
    prompt = call.call_args.args[1]
    assert "1800 Вт" in prompt and "2200 Вт" in prompt


@pytest.mark.asyncio
async def test_judge_scores_claims_without_turning_missing_fields_into_assertions(monkeypatch):
    call = AsyncMock(return_value={'grounded': True, 'unsupported_fields': []})
    monkeypatch.setattr(judge, 'screened_model_call', call)
    await judge.judge_card({'title': 'Товар', 'description': '800 Вт',
                           'missing_fields': ['Гарантия'], 'confidence': 0.2},
                          {'sources': [{'chunk_id': 'c1', 'text': '800 Вт'}]})
    payload = json.loads(call.call_args.args[1])
    assert payload['claims'] == {'/description': '800 Вт', '/title': 'Товар'}
    assert 'card' not in payload


@pytest.mark.asyncio
async def test_judge_cannot_name_an_absent_claim_as_unsupported(monkeypatch):
    from app.services.structured import StructuredOutputError

    call = AsyncMock(return_value={'grounded': False,
                                  'unsupported_fields': ['/characteristics/Гарантия']})
    monkeypatch.setattr(judge, 'screened_model_call', call)
    with pytest.raises(StructuredOutputError):
        await judge.judge_card({'title': 'Товар', 'description': '800 Вт',
                               'missing_fields': ['Гарантия']},
                              {'sources': [{'chunk_id': 'c1', 'text': '800 Вт'}]})
    assert call.await_count == 1


def test_cost_uses_decimal_and_unknown_price_remains_unknown(monkeypatch):
    from decimal import Decimal

    from app.llm.cost import cost_for, settings

    monkeypatch.setattr(settings, "llm_prices_per_million",
                        {"test": (Decimal("0.3"), Decimal("0.8"))})
    assert cost_for("test", 100, 25) == Decimal("0.00005")
    assert cost_for("other", 100, 25) is None


def test_report_does_not_turn_unknown_cost_or_missing_metrics_into_zero():
    from app.evals.report import render

    report = {
        "started_at": "2026-11-29",
        "documents": {"test.pdf": {
            "status": "failed",
            "metrics": {"characteristics": None, "citations": None, "groundedness": None},
            "usage": {"models": [{"cost": None, "unpriced_calls": 1}]},
        }},
    }
    text = render(report)
    assert "неизвестна" in text
    assert "Общая стоимость API" not in text
    assert "| — | — | — |" in text


def test_report_distinguishes_citation_metric_from_process_approval_block():
    from app.evals.report import render

    text = render({
        "started_at": "2026-11-29",
        "documents": {"test.pdf": {
            "status": "awaiting_approval", "citations_valid": False,
            "metrics": {"citations": {"score": 1.0}},
        }},
    })
    assert "awaiting_approval | не пройдена | — | 1.000" in text
    assert "одобрение заблокировано" in text


def test_postgres_numeric_token_sums_are_json_serializable(monkeypatch):
    import json
    from contextlib import contextmanager
    from decimal import Decimal
    from unittest.mock import Mock

    from app.repositories import llm_calls

    connection = Mock()
    connection.execute.return_value.fetchall.return_value = [
        ("test", 2, Decimal(100), Decimal(25), Decimal("0.00005"), 0)
    ]

    @contextmanager
    def fake_connection():
        yield connection

    monkeypatch.setattr(llm_calls, "connection", fake_connection)
    summary = llm_calls.summarize("job")
    assert json.loads(json.dumps(summary))["models"][0]["input_tokens"] == 100


def test_unit_in_key_is_equivalent_to_unit_in_value():
    result = characteristic_score(
        {"characteristics": {"Мощность, Вт": "800", "Объём, л": "1,5"}},
        {"Мощность": "800 Вт", "Объём": "1.5 л"},
    )
    assert result["score"] == 1


def test_conflicting_unit_aliases_do_not_count_as_a_match():
    assert characteristic_score(
        {"characteristics": {"Мощность": "1800 Вт", "Мощность, Вт": "800"}},
        {"Мощность": "800 Вт"},
    )["score"] == 0


def test_catalogue_targets_use_facts_from_original_golden_rows():
    import json
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    golden = json.loads((root / "data/golden_cards.json").read_text())
    cases = json.loads((root / "evals/product_cases.json").read_text())
    for name, case in cases.items():
        sku = case["golden_row"]
        row = normalize(sku + " " + golden["documents"][name]["characteristics"][sku])
        assert all(normalize(value) in row for value in case["characteristics"].values())
        assert case["missing_fields"] == golden["documents"][name]["missing_fields"]
        assert list(case["source_probes"].values()) == [
            golden["documents"][name]["source_probes"][sku]
        ]


@pytest.mark.asyncio
async def test_evaluation_skips_judge_after_failed_citation_check(monkeypatch, tmp_path):
    from types import SimpleNamespace

    from app.evals import run

    class Response:
        def __init__(self, value):
            self.value = value

        def raise_for_status(self):
            pass

        def json(self):
            return self.value

    class API:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            pass

        async def post(self, path, **kwargs):
            return Response({'document_id': 'doc'} if path == '/documents/' else {'job_id': 'job'})

    monkeypatch.setattr(run.httpx, 'AsyncClient', lambda **kw: API())
    monkeypatch.setattr(run, 'wait_for', AsyncMock(side_effect=[
        {'status': 'indexed', 'chunk_count': 1},
        {'status': 'awaiting_approval', 'attempts': 1, 'citations_valid': False,
         'retrieval_context': {'sources': []},
         'result': {'title': 'BLD-800', 'description': '800 Вт', 'characteristics': {},
                    'missing_fields': [], 'sources': []}},
    ]))
    monkeypatch.setattr(run.chunks, 'get_chunks_by_ids', lambda ids: {})
    monkeypatch.setattr(run, 'citation_score', lambda *args: {'score': 0.0, 'errors': ['Missing source']})
    monkeypatch.setattr(run, 'summarize', lambda job: {'models': []})
    judge = AsyncMock()
    monkeypatch.setattr(run, 'judge_card', judge)
    output = tmp_path / 'report.json'
    await run.run(SimpleNamespace(resume=False, documents=['blender_passport.pdf'], all=False,
                                  retry_failed=False, output=output, api='http://test', timeout=10))
    result = json.loads(output.read_text())['documents']['blender_passport.pdf']
    assert result['judge_skipped'] == 'deterministic_citation_check_failed'
    assert result['metrics']['groundedness'] is None
    judge.assert_not_awaited()
