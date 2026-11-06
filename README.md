# ИИ-генератор карточки товара


[![hexlet-check](https://github.com/ElenaIlyina/llm-developer-project-432/actions/workflows/hexlet-check.yml/badge.svg)](https://github.com/ElenaIlyina/llm-developer-project-432/actions)

Соберите бэкенд-сервис, который принимает документы поставщиков в форматах pdf, docx и
xlsx, строит по ним поисковый индекс и генерирует черновик карточки товара — с
указанием источников, списком недостающих данных и уровнем уверенности. По пути
освоите LLM-клиент с ретраями, строгий контракт результата на Pydantic, разбор
офисных документов и чанкинг, локальные эмбеддинги с pgvector и гибридный поиск,
цитирование с проверкой источников, учёт стоимости вызовов, метрики генерации и
защиту от инъекций через документы и утечек персональных данных.

Учебный проект Хекслета: https://ru.hexlet.io/programs/llm-developer


## Стек

- Python 3.12, FastAPI, Pydantic, OpenAI Agents SDK
- PostgreSQL 16 + pgvector, psycopg connection pool
- Temporal (dev server и UI), Celery + RabbitMQ
- pytest, Ruff

## Установка

Для шага 2 подготовлены каркас приложения, миграции и инфраструктура.
Разбор документов и поиск будут добавлены на следующих шагах.

```bash
git clone https://github.com/ElenaIlyina/llm-developer-project-432.git
cd llm-developer-project-432
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements-dev.txt
cp .env.example .env  # только при первом запуске
make infra
make migrate         # Applied: 001_vector.sql и 002_jobs.sql
make migrate         # No new migrations
make api
```

## Использование

```bash
curl -f localhost:8000/health/live
# {"status":"ok"}
curl -f localhost:8000/health/ready
# {"status":"ok","database":"ok","vector":true}
docker compose ps
```

Temporal UI: http://localhost:8233, API документация: http://localhost:8000/docs.
Temporal работает в режиме разработки; история сохраняется в именованном томе.
В отдельных терминалах: `make worker` и `make temporal-worker`.

Для проверки отказа БД: `docker compose stop postgres`. Liveness продолжает возвращать
200, readiness возвращает 503. Восстановление: `docker compose start postgres`.
Не удаляйте тома для этой проверки.

При занятом порте используйте `PG_PORT=5433 make infra` и измените `DATABASE_URL`
в `.env`. Модель настраивается через `LLM_BASE_URL`, `LLM_API_KEY`, `LLM_MODEL`;
для локального OpenAI-совместимого сервера проверьте `curl localhost:1234/v1/models`.
LLM не нужен для миграций, health-проверок и автоматических тестов.
Секреты храните только в `.env`.

### Проверки

```bash
make test
make lint
# Интеграционный тест: отдельная тестовая БД с правами CREATE EXTENSION/SCHEMA.
TEST_DATABASE_URL=postgresql://card:card@localhost:5432/card_test make test
```

Без `TEST_DATABASE_URL` интеграционный тест пропускается. Он проверяет настоящий SQL:
активацию vector, повторный запуск и откат при ошибке, используя временную схему.
Остальные тесты работают без модели и БД, проверяют пайплайн, ретраи, health-контракт
и возврат соединения до ожидания LLM.

### Структура и решения

- `app/routers/`, `app/services/`, `app/repositories/` — HTTP, логика и SQL.
- `app/core/` — настройки, логирование, пул и раннер миграций.
- `db/migrations/` — версионируемая схема, `tests/` — проверки.
- `data/` — пять оригинальных документов и `golden_cards.json` из
  [hexlet-components/data-supplier-docs](https://github.com/hexlet-components/data-supplier-docs),
  без переименования и пересохранения; лицензия включена.
- [ADR 001: слои](docs/decisions/001-layered-architecture.md).
- [ADR 002: SQL-миграции](docs/decisions/002-sql-migrations.md).

Compose использует официальный
[Temporal dev server](https://github.com/temporalio/temporal-server-operations/blob/main/compose/docker-compose-dev.yml).
Запись asciinema будет добавлена после проверки сквозного сценария.


---

<details>
<summary>Автоматические тесты Хекслета</summary>

Тесты запускаются на каждый коммит. За запуск отвечает файл `.github/workflows/hexlet-check.yml` — не удаляйте и не переименовывайте ни его, ни репозиторий.

</details>

## О Хекслете

[Хекслет](https://ru.hexlet.io/) — школа программирования: авторские программы обучения с практикой, поддержкой наставников и реальными проектами, которые остаются в резюме. Этот репозиторий — один из таких проектов.
