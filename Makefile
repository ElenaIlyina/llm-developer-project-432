.PHONY: install lock
install: .venv/pyvenv.cfg
	uv pip sync --python .venv/bin/python --index-strategy unsafe-best-match --require-hashes --extra-index-url https://download.pytorch.org/whl/cpu requirements-dev.lock
lock: .venv/pyvenv.cfg
	uv pip compile requirements-dev.txt --python .venv/bin/python --extra-index-url https://download.pytorch.org/whl/cpu --index-strategy unsafe-best-match --generate-hashes -o requirements-dev.lock

.venv/pyvenv.cfg:
	uv venv --python 3.12 .venv

.PHONY: infra api migrate test lint temporal-worker
infra:
	docker compose up -d --wait --remove-orphans
api:
	python -m uvicorn app.main:app --reload --port 8000
migrate:
	python -m app.core.migrate
test:
	python -m pytest -q
lint:
	python -m ruff check .
temporal-worker:
	python -m app.temporal_worker

.PHONY: reindex calibrate
reindex:
	python -m app.rag.reindex
calibrate:
	python -m app.rag.calibrate

.PHONY: eval
eval:
	python -m app.evals.run $(ARGS)

.PHONY: calibrate-review
calibrate-review:
	python -m app.evals.calibrate_review $(ARGS)
