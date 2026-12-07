UV ?= uv
RUN = $(UV) run --frozen

.PHONY: setup install lock
setup:
	$(UV) sync --frozen
	@if [ -n "$$DATABASE_URL" ]; then $(RUN) python -m app.core.migrate; fi
install: setup
lock:
	$(UV) lock

.PHONY: infra api migrate test lint temporal-worker
infra:
	docker compose up -d --wait --remove-orphans
api:
	$(RUN) python -m uvicorn app.main:app --reload --port 8000
migrate:
	$(RUN) python -m app.core.migrate
test:
	$(RUN) python -m pytest -q
lint:
	$(RUN) python -m ruff check .
temporal-worker:
	$(RUN) python -m app.temporal_worker

.PHONY: reindex calibrate
reindex:
	$(RUN) python -m app.rag.reindex
calibrate:
	$(RUN) python -m app.rag.calibrate

.PHONY: eval
eval:
	$(RUN) python -m app.evals.run $(ARGS)

.PHONY: calibrate-review
calibrate-review:
	$(RUN) python -m app.evals.calibrate_review $(ARGS)
