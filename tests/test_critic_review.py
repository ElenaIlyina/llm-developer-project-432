import copy
import json
from unittest.mock import AsyncMock

import pytest
from pydantic import ValidationError

from app.rag.context import build_context, claim_values
from app.schemas import CardDraft, SourceRef
from app.services import rag_pipeline
from app.services.critic_review import review_claims, review_schema


def case():
    draft = CardDraft(
        title='Блендер МиксерПро 800', description='Мощность 800 Вт.',
        characteristics={'Мощность': '800 Вт', 'Цена': '2190 ₽'},
        missing_fields=['Гарантия', 'Цвет', 'Страна-производитель'],
        seo={'title': 'МиксерПро 800', 'description': 'Мощность 800 Вт.',
             'keywords': ['блендер погружной', 'МиксерПро 800']},
    )
    context = build_context([{
        'chunk_id': 'c1', 'document_id': 'd1', 'page': 1, 'section': 'Паспорт',
        'text': 'Блендер погружной «МиксерПро 800». Мощность 800 Вт. Цена 2 190 ₽.',
    }], 1500)
    context['citation_protocol'] = 'per_field_v2'
    return draft, context


def accepted(draft):
    return {'assignments': {path: [1] for path in claim_values(draft)}, 'rejections': []}


def refused(draft, path, reason='Сведений нет', source_index=None, quote=''):
    result = accepted(draft)
    result['assignments'][path] = []
    result['rejections'] = [{'field': path, 'reason': reason,
                             'source_index': source_index, 'quote': quote}]
    return result


def test_claim_values_resolves_escaped_keys_and_excludes_nonfactual_fields():
    draft, _ = case()
    draft.characteristics['Материал/тип~'] = 'сталь'
    values = claim_values(draft)
    assert values['/characteristics/Материал~1тип~0'] == 'сталь'
    assert values['/seo/keywords/1'] == 'МиксерПро 800'
    assert not any('missing_fields' in path or 'confidence' in path for path in values)


@pytest.mark.parametrize('problem', ['missing_reason', 'invented_quote', 'unknown_source',
                                   'unknown_field', 'quote_without_source', 'blank_reason'])
def test_rejection_requires_consistent_explanation_and_real_quote(problem):
    draft, context = case()
    data = refused(draft, '/characteristics/Цена', 'Цена противоречит документу',
                   source_index=1, quote='Цена 2 190 ₽.')
    if problem == 'missing_reason':
        data['rejections'] = []
    elif problem == 'invented_quote':
        data['rejections'][0]['quote'] = 'Цена 190 ₽.'
    elif problem == 'unknown_source':
        data['rejections'][0]['source_index'] = 2
    elif problem == 'unknown_field':
        data['rejections'][0]['field'] = '/missing_fields/0'
    elif problem == 'quote_without_source':
        data['rejections'][0]['source_index'] = None
    elif problem == 'blank_reason':
        data['rejections'][0]['reason'] = ' '
    with pytest.raises(ValidationError):
        review_schema(draft, context).model_validate(data)


@pytest.mark.asyncio
async def test_literal_keyword_refusal_repairs_critic_without_rewriting_card():
    draft, context = case()
    before = copy.deepcopy(draft.model_dump())
    call = AsyncMock(side_effect=[refused(draft, '/seo/keywords/1'), accepted(draft)])
    refs, issues = await review_claims(rag_pipeline.rag_critic_agent, context, draft, call=call)
    assert call.await_count == 2 and not issues
    assert '/seo/keywords/1' in refs[0].fields
    assert draft.model_dump() == before
    payload = json.loads(call.call_args_list[0].args[1])
    assert payload['claims']['/seo/keywords/1'] == 'МиксерПро 800'
    assert 'missing_fields' not in payload and 'card' not in payload
    assert 'source_indices' in call.call_args.args[1]
    assert call.call_args.args[0].model_settings.temperature == 0


@pytest.mark.asyncio
@pytest.mark.parametrize('malformed_repair', [False, True])
async def test_repeated_or_malformed_refusal_never_becomes_automatic_approval(malformed_repair):
    draft, context = case()
    rejection = refused(draft, '/seo/keywords/1')
    call = AsyncMock(side_effect=[rejection, {'bad': True} if malformed_repair else rejection])
    refs, issues = await review_claims(rag_pipeline.rag_critic_agent, context, draft, call=call)
    assert call.await_count == 2
    assert '/seo/keywords/1' in issues[0]
    assert all('/seo/keywords/1' not in ref.fields for ref in refs)


@pytest.mark.asyncio
async def test_wrong_price_rejection_preserves_reason_and_quote_without_keyword_retry(monkeypatch):
    draft, context = case()
    draft.characteristics['Цена'] = '190 ₽'
    call = AsyncMock(return_value=refused(
        draft, '/characteristics/Цена', 'В карточке 190 ₽, в источнике 2190 ₽',
        source_index=1, quote='Цена 2 190 ₽.',
    ))
    monkeypatch.setattr(rag_pipeline, 'run_agent', call)
    report = await rag_pipeline.critique(context, None, draft)
    assert report.verdict == 'regenerate' and call.await_count == 1
    assert '2190 ₽' in report.issues[0] and 'Цена 2 190 ₽.' in report.issues[0]
    assert all('/characteristics/Цена' not in ref.fields for ref in report.sources)


@pytest.mark.asyncio
async def test_partial_numeric_keyword_is_not_literal_proof():
    draft, context = case()
    draft.seo.keywords = ['800']
    context['sources'][0]['text'] = 'Блендер с мощностью 1800 Вт.'
    call = AsyncMock(return_value=refused(draft, '/seo/keywords/0'))
    _, issues = await review_claims(rag_pipeline.rag_critic_agent, context, draft, call=call)
    assert call.await_count == 1 and issues


@pytest.mark.asyncio
async def test_invalid_report_stops_after_two_calls_without_fabricated_citations():
    draft, context = case()
    call = AsyncMock(return_value={'invalid': True})
    refs, issues = await review_claims(rag_pipeline.rag_critic_agent, context, draft, call=call)
    assert call.await_count == 2 and not refs
    assert len(issues) == len(claim_values(draft))


@pytest.mark.asyncio
async def test_v2_rejection_blocks_approval_even_for_low_confidence(monkeypatch):
    draft, context = case()
    draft.confidence = 0.05
    draft.sources = [SourceRef(chunk_id='c1', fields=list(claim_values(draft)))]
    monkeypatch.setattr(rag_pipeline, 'run_agent', AsyncMock(return_value=refused(
        draft, '/characteristics/Цена', 'Не подтверждено',
    )))
    monkeypatch.setattr(rag_pipeline.chunks, 'get_chunks_by_ids',
                        lambda _: {'c1': context['sources'][0]})
    monkeypatch.setattr(rag_pipeline.jobs, 'save_citation_check', lambda *args: None)
    report = await rag_pipeline.critique(context, None, draft)
    errors = rag_pipeline.check_critic('job', context, draft, report)
    assert 'No verified citation for /characteristics/Цена' in errors
