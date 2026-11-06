.PHONY: infra api migrate test lint worker temporal-worker
infra:
	docker compose up -d --wait
api:
	python -m uvicorn app.main:app --reload --port 8000
migrate:
	python -m app.core.migrate
test:
	python -m pytest -q
lint:
	python -m ruff check .
worker:
	celery -A app.workers.celery_app worker -Q card.generate,card.critique --concurrency=1 -l info
temporal-worker:
	python -m app.temporal_worker
