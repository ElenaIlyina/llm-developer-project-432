from decimal import Decimal
from unittest.mock import AsyncMock

import pytest

from app.rag.context import build_context, claim_values
from app.schemas import CardDraft, SourceRef
from app.services import rag_pipeline
from app.services.price_evidence import check_prices, ruble_amounts


@pytest.mark.parametrize('text', ['2 190 ₽', '2\u00a0190 рублей', '2190 RUB',
                                  'Цена опт, ₽ 2 190.', '₽ 2190, конец'])
def test_thousands_and_currency_in_value_or_header(text):
    assert ruble_amounts(text) == {Decimal('2190')}


def data(price, key='Цена, шт. от 100'):
    draft = CardDraft(title='МиксерПро', description='Мощность 800 Вт',
                      characteristics={key: price})
    context = build_context([{
        'chunk_id': 'c1', 'document_id': 'd1', 'page': 1, 'section': 'Прайс',
        'text': 'Артикул BLD-190. Цена, шт. от 100 2 190 ₽. Мощность 800 Вт.',
    }], 1000)
    context['citation_protocol'] = 'per_field_v2'
    ref = SourceRef(chunk_id='c1', fields=list(claim_values(draft)))
    return draft, context, [ref]


@pytest.mark.parametrize('value', ['2190 ₽', '2 190 ₽', '2190,00 руб.'])
def test_equivalent_correct_prices_are_retained(value):
    draft, context, refs = data(value)
    verified, issues = check_prices(draft, context, refs)
    assert not issues and verified == refs


def test_wrong_amount_cannot_be_supported_by_sku_or_quantity_numbers():
    draft, context, refs = data('190 ₽')
    before = draft.model_dump()
    verified, issues = check_prices(draft, context, refs)
    assert '190 RUB differs' in issues[0] and '2190 RUB' in issues[0]
    assert all('/characteristics/Цена, шт. от 100' not in ref.fields for ref in verified)
    assert '/description' in verified[0].fields
    assert '/characteristics/Цена, шт. от 100' in refs[0].fields
    assert draft.model_dump() == before


def test_uncited_amount_cannot_rescue_wrong_price():
    draft, context, refs = data('190 ₽')
    context['sources'].append({'chunk_id': 'other', 'text': 'Цена 190 ₽'})
    _, issues = check_prices(draft, context, refs)
    assert issues


def test_currency_from_header_and_fractional_amount():
    draft, context, refs = data('1890,50', 'Цена опт, ₽')
    context['sources'][0]['text'] = 'Цена опт, ₽ 1 890,50'
    assert not check_prices(draft, context, refs)[1]
    draft.characteristics['Цена опт, ₽'] = '890,50'
    assert check_prices(draft, context, refs)[1]


@pytest.mark.parametrize('value', ['10 USD', '190–2190 ₽'])
def test_conversions_and_ranges_are_left_to_semantic_review(value):
    draft, context, refs = data(value)
    assert not check_prices(draft, context, refs)[1]


def test_amount_sign_is_preserved():
    draft, context, refs = data('-2190 ₽')
    assert check_prices(draft, context, refs)[1]


def test_wrong_price_in_description_is_blocked_even_when_characteristic_is_correct():
    draft, context, refs = data('2190 ₽')
    draft.description = 'Цена от 190 ₽ за 100 штук.'
    verified, issues = check_prices(draft, context, refs)
    assert '/description' in issues[0]
    assert '/description' not in verified[0].fields
    assert '/characteristics/Цена, шт. от 100' in verified[0].fields


@pytest.mark.asyncio
async def test_model_approval_of_wrong_price_is_blocked_by_code(monkeypatch):
    draft, context, _ = data('190 ₽')
    monkeypatch.setattr(rag_pipeline, 'run_agent', AsyncMock(return_value={
        'assignments': {path: [1] for path in claim_values(draft)}, 'rejections': [],
    }))
    review = await rag_pipeline.critique(context, None, draft)
    assert review.verdict == 'regenerate'
    assert any('Numeric price check' in issue for issue in review.issues)
    assert all('/characteristics/Цена, шт. от 100' not in ref.fields for ref in review.sources)


def test_wrong_price_is_reported_before_critic_when_generator_citations_are_incomplete(monkeypatch):
    draft, context, refs = data('190 ₽')
    refs[0].fields = ['/characteristics/Цена, шт. от 100']
    draft.sources = refs
    monkeypatch.setattr(rag_pipeline.chunks, 'get_chunks_by_ids',
                        lambda _: {'c1': context['sources'][0]})
    saved = []
    monkeypatch.setattr(rag_pipeline.jobs, 'save_citation_check', lambda *args: saved.append(args))
    checked = rag_pipeline.check_sources('job', context, draft)
    assert not checked['valid']
    assert any('Numeric price check' in error and '2190' in error for error in checked['errors'])
    assert 'No verified citation for /description' in checked['errors']
    assert checked['draft']['characteristics']['Цена, шт. от 100'] == '190 ₽'
    assert saved[0][2] == checked['errors']
