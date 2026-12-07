# ИИ-генератор карточки товара

[![hexlet-check](https://github.com/ElenaIlyina/llm-developer-project-432/actions/workflows/hexlet-check.yml/badge.svg)](https://github.com/ElenaIlyina/llm-developer-project-432/actions)

Сервис принимает PDF, DOCX и XLSX поставщика, находит сведения о товаре и создаёт
черновик карточки с характеристиками, источниками, недостающими полями и уверенностью.
Публикация не автоматизирована: оператор проверяет результат и принимает решение.
Учебный проект программы [LLM-разработчик](https://ru.hexlet.io/programs/llm-developer).

## Стек и структура

Python 3.12, FastAPI, Pydantic, OpenAI Agents SDK, PostgreSQL 16 с pgvector,
Temporal, локальные SentenceTransformer-эмбеддинги, pytest и Ruff.

| Каталог | Назначение |
|---|---|
| `app/routers/`, `app/schemas/` | HTTP API и контракты данных |
| `app/services/`, `app/agents/` | Пайплайн и инструкции моделей |
| `app/llm/` | Клиент провайдера и расчёт стоимости |
| `app/parsers/`, `app/rag/` | Разбор, нормализация, эмбеддинги и поиск |
| `app/guardrails/` | Маскирование ПДн и защита от инъекций |
| `app/repositories/`, `app/core/` | SQL, пул БД, конфигурация и логирование |
| `app/temporal/` | Workflow, activities, клиент и трассировка |
| `db/migrations/`, `tests/` | Миграции и автоматические проверки |
| `data/`, `evals/` | Исходные документы, эталоны и отчёты измерений |

## Установка и запуск

Нужны Python 3.12, uv, Docker Compose и OpenAI-совместимый сервер модели.
Команды выполняются из корня репозитория.

```bash
make setup  # uv sync --frozen; make install — совместимый псевдоним
source .venv/bin/activate
cp .env.example .env  # только если .env ещё нет
```

В `.env` укажите адрес сервера и точный ID установленной модели в `LLM_BASE_URL`
и `LLM_MODEL`. При поддержке JSON Schema оставьте `LLM_OUTPUT_MODE=json_schema`.
Для медленной локальной модели задайте достаточный `LLM_TIMEOUT_S`, например 900.
Служебную модель можно отдельно задать через `LLM_SERVICE_MODEL`.

```bash
make infra
make migrate
make api
```

Во втором терминале из того же каталога:

```bash
source .venv/bin/activate
make temporal-worker
```

API: `http://localhost:8000/docs`, Temporal UI: `http://localhost:8233`.
Проверки: `GET /health/live` и `GET /health/ready`; readiness проверяет БД и vector.
API и воркер должны использовать одинаковые настройки и каталог `UPLOAD_DIR`.
Изменения конфигурации требуют перезапуска обоих процессов.
Подробности о портах, моделях и восстановлении — в [руководстве запуска](docs/operations.md).

## Основной сценарий

1. Загрузите документ через `POST /documents/`, multipart-поле `file`.
2. Дождитесь его разбора; статус доступен в `GET /documents/{document_id}`.
3. Отправьте `POST /generate-card` с `document_ids`, необязательным `product_hint`
   и заголовком `Idempotency-Key`.
4. Читайте `GET /jobs/{job_id}` до завершения обработки или ручного ожидания.
5. Проверьте карточку, источники и `security_report`. Решение отправляется в
   `POST /workflows/{workflow_id}/approve` либо `/reject`.

`awaiting_approval` означает ручное ожидание. При `citations_valid=false`
подтверждение блокируется HTTP 409; отклонение доступно. Workflow в этом состоянии
остаётся Running. Подсказка выбирает товар, но не доказывает его свойства.
[Воспроизводимый пример и проверки](docs/verification.md).

## Команды разработки

```bash
make test              # pytest; без живой модели
make lint              # Ruff
make reindex           # недостающие и устаревшие векторы
make calibrate         # калибровка поиска с настоящими весами
make eval ARGS="--all --api http://localhost:8000 --output evals/local-acceptance.json"
```

Интеграционные тесты требуют отдельной БД через `TEST_DATABASE_URL` и Temporal
через `TEMPORAL_TEST_HOST`. Без этих настроек соответствующие тесты пропускаются.
`make setup` синхронизирует окружение с `uv.lock`; зависимости задаются в
`pyproject.toml`, `make lock` обновляет lock-файл. В CI учитывается
`UV_PROJECT_ENVIRONMENT`, локально создаётся `.venv`.

## Качество и ограничения

OCR не реализован: скан без текстового слоя получает отказ с причиной.
Модель может пропустить характеристику, ошибиться в ссылке или ложно отклонить
верный факт. Числовые проверки и критик не отменяют ручную проверку.
Уверенность ниже единицы не является ошибкой для неполных документов.

[Контрольный отчёт](evals/conclusion-current-2026-12-06.md) содержит карточки,
метрики, стоимость и ограничения измерения: один из трёх товарных сценариев прошёл
источники и судью, два остались заблокированы. Оценка судьи относится только
к проверенным им карточкам. В отчёте зафиксировано состояние до переноса модулей;
обязательные пути в текущем коде присутствуют. Рефакторинг и программные интерфейсы проверяются автоматическими тестами и Ruff,
новая живая генерация после переноса не выполнялась. Отчёты измерений в `evals/`
не являются инструкциями запуска. [Состав наборов и результатов](evals/README.md).

`.env`, `uploads/` и виртуальное окружение исключены из Git. Compose запускает
PostgreSQL и Temporal; генеративный сервер модели настраивается отдельно.

## Документация

- [Запуск, конфигурация и эксплуатация](docs/operations.md).
- [Ручная и автоматическая проверка](docs/verification.md).
- [Архитектура и границы слоёв](docs/decisions/001-layered-architecture.md).
- [Проверка утверждений и чисел](docs/decisions/009-fact-verification.md).
- [Ответы на вопросы защиты](docs/defense.md).
