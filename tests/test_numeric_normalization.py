import hashlib
import json
from decimal import Decimal

import pytest

from app.parsers.numbers import numeric_normalizations, numeric_tokens
from app.rag.context import build_context, claim_fields, validate_references
from app.schemas import CardDraft, SourceRef
from app.services.price_evidence import ruble_amounts


def source(text):
    return {'chunk_id': 'c1', 'document_id': 'doc', 'page': 1,
            'section': 'Прайс', 'text': text, 'sku': 'BLD-800'}


@pytest.mark.parametrize('raw,canonical', [
    ('2 190 ₽', '2190 ₽'), ('2\u00a0190 ₽', '2190 ₽'),
    ('2\u202f190 руб.', '2190 ₽'), ('Цена опт, ₽ 1 890,50', '1890.5 ₽'),
    ('1,7 л', '1.7 л'), ('0,90 kg', '0.9 кг'),
    ('2,2 кВт', '2.2 кВт'), ('−20,5 °С', '-20.5 °C'),
    ('Объём, л 1,7', '1.7 л'), ('Вес, кг 0,9', '0.9 кг'),
    ('Мощность, Вт 2200', '2200 Вт'),
    ('Напряжение, В 220', '220 В'),
])
def test_equivalent_spelling_preserves_raw_span_and_exact_decimal(raw, canonical):
    text='Начало: ' + raw + '; конец.'
    entries=numeric_normalizations(text)
    assert len(entries)==1 and entries[0]['normalized']==canonical
    entry=entries[0]
    assert text[entry['char_start']:entry['char_end']]==entry['raw']
    assert Decimal(entry['value'])==Decimal(canonical.split()[0])


@pytest.mark.parametrize('text', [
    'BLD-800; KTL-1700; Модель 800; от 100 шт.',
    'Дата 30.11.2026; версия 1.2.3; телефон +7 900 123-45-67',
    'В упаковке 100 в отдельных ячейках',
    'Цена 2,190 ₽', 'Цена 190–2 190 ₽', 'Цена 190 ₽ – 2 190 ₽',
    'Мощность от 10 до 20 Вт',
    'Модель, L 1,7; Артикул, V 220',
    'Доставка, В 2024 году',
])
def test_ambiguous_numbers_identifiers_and_ranges_are_not_reinterpreted(text):
    assert numeric_normalizations(text)==[]


def test_canonical_units_do_not_convert_measurement_or_currency():
    entries=numeric_tokens('500 ml; 1,5 л; 2,2 кВт; 220 В; 50 Гц; 800 Вт; 10 USD')
    assert [(x['value'],x['unit']) for x in entries]==[
        ('500','мл'),('1.5','л'),('2.2','кВт'),('220','В'),('50','Гц'),('800','Вт')]
    assert ruble_amounts('2 190 ₽')=={Decimal('2190')}


def test_quantities_do_not_consume_adjacent_minimum_order_number():
    text='Цена, шт. от 100 2 190 ₽'
    entries=numeric_normalizations(text)
    assert len(entries)==1 and entries[0]['raw']=='2 190 ₽'
    assert entries[0]['value']=='2190'


def test_normalizations_fit_budget_without_displacing_raw_sources():
    hits=[source('Цена 2 190 ₽'), {**source('Объём 1,7 л'),'chunk_id':'c2'}]
    original=build_context(hits,2000)
    exact=build_context(hits,max(256,original['char_count']),normalize_numbers=True)
    assert exact['sources']==original['sources']
    assert exact['numeric_normalizations_added']==0
    assert exact['numeric_normalizations_omitted']==2
    expanded=build_context(hits,2000,normalize_numbers=True)
    assert [s['text'] for s in expanded['sources']]==[s['text'] for s in original['sources']]
    assert expanded['numeric_normalizations_added']==2
    assert expanded['char_count']==len(expanded['text'])<=2000
    assert expanded['sha256']==hashlib.sha256(expanded['text'].encode()).hexdigest()


def test_derived_numbers_cannot_be_forged_even_with_a_new_snapshot_checksum():
    hit=source('Цена 2 190 ₽')
    context=build_context([hit],2000,normalize_numbers=True)
    draft=CardDraft(title='BLD-800',description='Цена 2190 ₽')
    ref=SourceRef(chunk_id='c1',fields=sorted(claim_fields(draft)),quote='2 190 ₽')
    assert not validate_references([ref],draft,context,{'c1':hit})
    context['sources'][0]['numeric_normalizations'][0]['normalized']='190 ₽'
    context['text']=json.dumps({'sources':context['sources']},ensure_ascii=False,separators=(',',':'))
    context['sha256']=hashlib.sha256(context['text'].encode()).hexdigest()
    assert 'Numeric normalizations do not match' in validate_references(
        [ref],draft,context,{'c1':hit})[0]


def test_normalized_spelling_does_not_become_a_fabricated_verbatim_quote():
    hit=source('Цена 2 190 ₽')
    context=build_context([hit],2000,normalize_numbers=True)
    draft=CardDraft(title='BLD-800',description='Цена 2190 ₽')
    ref=SourceRef(chunk_id='c1',fields=sorted(claim_fields(draft)),quote='2190 ₽')
    errors=validate_references([ref],draft,context,{'c1':hit})
    assert any('Quote not present' in e for e in errors)


def test_opt_in_preserves_legacy_snapshots_and_bounds_annotations():
    assert 'numeric_normalizations' not in build_context([source('2 190 ₽')],2000)['sources'][0]
    assert len(numeric_normalizations(' '.join(['2 190 ₽;']*100)))==64
