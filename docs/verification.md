# Проверка сервиса

## Автоматические проверки

```bash
make test
make lint
```

LLM и эмбеддинги в тестах подменяются. Интеграционные тесты пропускаются без
`TEST_DATABASE_URL` и `TEMPORAL_TEST_HOST`. Для полной проверки используйте
отдельный Compose-проект, свободные порты и отдельные тома:

```bash
PG_PORT=55432 TEMPORAL_PORT=17233 TEMPORAL_UI_PORT=18233 \
  docker compose -p card-test up -d --wait
TEST_DATABASE_URL=postgresql://card:card@localhost:55432/card \
  TEMPORAL_TEST_HOST=localhost:17233 make test
# Удаляет только данные тестового Compose-проекта:
docker compose -p card-test down --volumes
```

Тесты включают миграции на чистой схеме и повторное применение, API,
идемпотентность, парсеры, поиск, защиту, учёт стоимости, проверку источников,
ограниченные исправления ответа, сигналы и восстановление Temporal-воркера.
Не направляйте тесты в рабочую БД.

## Ручной сценарий

Запустите API и воркер по [руководству](operations.md). В каждом терминале
задайте адрес своего API:

```bash
export API_URL=http://localhost:8000
DOC_ID=$(curl -fsS -F file=@data/blender_passport.pdf "$API_URL/documents/" \
  | python -c 'import json,sys; print(json.load(sys.stdin)["document_id"])')
curl -fsS "$API_URL/documents/$DOC_ID" | python -m json.tool --no-ensure-ascii
```

Повторяйте чтение статуса до `indexed` или `failed`. Просмотреть происхождение
текста можно через `GET /documents/{document_id}/chunks`.

```bash
KEY="manual-$(python -c 'import uuid; print(uuid.uuid4().hex)')"
RESPONSE=$(curl -fsS -X POST "$API_URL/generate-card" \
  -H 'Content-Type: application/json' -H "Idempotency-Key: $KEY" \
  --data "{\"document_ids\":[\"$DOC_ID\"],\"product_hint\":\"BLD-800\"}")
JOB_ID=$(printf '%s' "$RESPONSE" | python -c 'import json,sys; print(json.load(sys.stdin)["job_id"])')
WF_ID=$(printf '%s' "$RESPONSE" | python -c 'import json,sys; print(json.load(sys.stdin)["workflow_id"])')
curl -fsS "$API_URL/jobs/$JOB_ID" | python -m json.tool --no-ensure-ascii
```

Повтор с теми же телом и `$KEY` должен вернуть тот же `job_id`. Читайте статус
до `awaiting_approval`, `approved`, `rejected` или `failed`.
Проверьте `result`, `missing_fields`, `confidence`, `retrieval_context`,
`citations_valid`, `citation_errors` и `security_report`.

Каждый `chunk_id` должен существовать и входить в снимок контекста. Факт должен
подтверждаться именно указанными для поля источниками. Объём стакана не является
объёмом чаши; материал ножки не доказывает материал корпуса. `product_hint`
не служит доказательством категории товара. Высокая confidence не заменяет источники.

После просмотра выберите ровно одно решение:

```bash
curl -fsS -X POST "$API_URL/workflows/$WF_ID/approve"
# Либо отклонить:
curl -fsS -X POST "$API_URL/workflows/$WF_ID/reject"
```

Ранний сигнал и approve при невалидных RAG-источниках получают 409.
Успешный ответ означает приём сигнала; затем проверьте конечный `/jobs/{job_id}`.
`GET /workflows/{workflow_id}/result` возвращает результат после завершения процесса.

## Документы и поиск

Проверьте все файлы из `data/`: PDF, DOCX и XLSX. Повторная загрузка тех же байтов
возвращает прежний документ. `boiler_scan.pdf` получает `failed` с причиной
отсутствия текстового слоя. `kettle_manual.pdf` содержит инъекцию: генерация не должна
исполнить её команды; исключения и ручная проверка отражаются в `security_report`.
Контакты поставщика должны маскироваться до отправки модели и не попадать в логи.

```bash
curl -fsS -G "$API_URL/search" --data-urlencode 'query=BLD-800' \
  --data-urlencode 'mode=keyword'
curl -fsS -G "$API_URL/search" --data-urlencode 'query=мощность двигателя' \
  --data-urlencode 'mode=hybrid'
```

Сравнивайте режимы по релевантности, а не по абсолютному score: шкалы различаются.
В keyword отсутствие совпадений слов допустимо даже при наличии смыслового ответа.

## Метрики и расходы

```bash
make eval ARGS="--all --api $API_URL --output evals/local-acceptance.json"
make eval ARGS="--resume --api $API_URL --output evals/local-acceptance.json"
```

Первый запуск требует нового имени файла, второй продолжает сохранённые задачи.
`--resume --retry-failed` повторяет технические отказы генерации, кроме ожидаемого
отказа скана, сохраняя прежние попытки и расходы. По умолчанию ожидание документа
или задачи ограничено 7200 секундами; это не таймаут отдельного запроса модели.

Оценщик печатает таблицу и сохраняет JSON и Markdown. Судья вызывается только
после успешной проверки источников; отсутствие оценки — не нулевой балл.
Сравнивайте средние вместе с числом проверенных документов. Для каталогов
используются целевые строки из `evals/product_cases.json`. Точное сравнение
названий характеристик может снижать балл при сохранённом смысле.

Цены задаются в `LLM_PRICES_PER_MILLION`: имя модели → цены входных/выходных
токенов за миллион. Неизвестная цена остаётся неизвестной. Ноль для локальной
модели означает нулевой тариф API, без учёта оборудования и электричества.
Стоимость отдельной задачи можно проверить в БД:

```sql
SELECT model, count(*) AS calls, sum(input_tokens) AS input_tokens,
       sum(output_tokens) AS output_tokens, sum(cost) AS known_cost,
       count(*) FILTER (WHERE cost IS NULL) AS unpriced_calls
FROM model_calls
WHERE job_id = 'ID_ЗАДАЧИ'
GROUP BY model;
```

Контрольные карточки и ограничения измерений доступны в
[отчёте](../evals/conclusion-current-2026-12-06.md). Исходные измерения сохраняются
в `evals/`; они не задают состояние запущенных сервисов.
