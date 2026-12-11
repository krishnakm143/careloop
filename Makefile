# CareLoop developer tasks. `make help` lists them.
# Decision support only; not a medical device.

PYTHON       ?= python3
PIP          := $(PYTHON) -m pip
IMAGE        ?= careloop:local
COMPOSE      ?= docker compose
PG_IMAGE     ?= pgvector/pgvector:pg16
PG_CONTAINER ?= careloop-test-pg
PG_PORT      ?= 55432
ARGS         ?=

# Files that are kept `ruff format`-clean. The pre-existing code base is not formatted with ruff format,
# so the format gate covers import order everywhere (ruff check --select I) and formatting for these files.
FORMAT_PATHS := src/careloop/cli_ops.py scripts/wait_for_db.py

.DEFAULT_GOAL := help
.PHONY: help install test test-pg lint format format-check run worker migrate seed evaluate \
        docker-build up down logs clean

help: ## Show this help
	@awk 'BEGIN {FS = ":.*?## "} /^[a-zA-Z_-]+:.*?## / {printf "  \033[36m%-14s\033[0m %s\n", $$1, $$2}' $(MAKEFILE_LIST)

install: ## Install the package with dev dependencies (editable)
	$(PIP) install -e ".[dev]"

test: ## Run the offline test suite (Postgres tests are skipped without DATABASE_URL)
	env -u DATABASE_URL LLM_OFFLINE=1 $(PYTHON) -m pytest -q $(ARGS)

test-pg: ## Run the full suite incl. Postgres tests: uses $DATABASE_URL, else starts a pgvector container
	@set -e; \
	if [ -n "$$DATABASE_URL" ]; then \
	  echo "test-pg: using DATABASE_URL from the environment"; \
	  LLM_OFFLINE=1 $(PYTHON) -m pytest -q $(ARGS); \
	else \
	  command -v docker >/dev/null || { echo "test-pg: set DATABASE_URL or install docker" >&2; exit 1; }; \
	  docker rm -f $(PG_CONTAINER) >/dev/null 2>&1 || true; \
	  trap 'docker rm -f $(PG_CONTAINER) >/dev/null 2>&1 || true' EXIT; \
	  docker run -d --name $(PG_CONTAINER) -e POSTGRES_PASSWORD=careloop-test -e POSTGRES_DB=careloop \
	    -p 127.0.0.1:$(PG_PORT):5432 $(PG_IMAGE) >/dev/null; \
	  url="postgresql://postgres:careloop-test@127.0.0.1:$(PG_PORT)/careloop"; \
	  for i in $$(seq 1 60); do \
	    docker exec $(PG_CONTAINER) pg_isready -U postgres -d careloop >/dev/null 2>&1 && break; sleep 1; \
	  done; \
	  DATABASE_URL=$$url $(PYTHON) scripts/wait_for_db.py --timeout 30; \
	  DATABASE_URL=$$url LLM_OFFLINE=1 $(PYTHON) -m pytest -q $(ARGS); \
	fi

lint: ## ruff check
	$(PYTHON) -m ruff check .

format: ## Apply ruff format to the files that are kept format-clean
	$(PYTHON) -m ruff format $(FORMAT_PATHS)

format-check: ## Verify import order everywhere and ruff format on the files that are kept format-clean
	$(PYTHON) -m ruff check --select I .
	$(PYTHON) -m ruff format --check $(FORMAT_PATHS)

run: ## Serve the API on http://127.0.0.1:8000 (reload on change)
	careloop serve --reload

worker: ## Run the background worker (heartbeats, consolidation, playbooks)
	careloop worker

migrate: ## Apply database migrations (needs DATABASE_URL)
	careloop migrate

seed: ## Create demo goals for the bundled Synthea patients (needs DATABASE_URL; idempotent)
	careloop seed $(ARGS)

evaluate: ## Run the evaluation suites, e.g. make evaluate ARGS="--help"
	LLM_OFFLINE=1 careloop evaluate $(ARGS)

docker-build: ## Build the Docker image (IMAGE=careloop:local)
	docker build -t $(IMAGE) .

.env:
	cp .env.example .env
	@echo "created .env from .env.example; edit POSTGRES_PASSWORD and tokens before sharing this host"

up: .env ## Start db, migrate, api and worker with docker compose (creates .env if missing)
	$(COMPOSE) up -d --build
	@echo "api: http://127.0.0.1:8000/health (API_PORT in .env changes the port)"

down: ## Stop the compose stack (data volumes are kept)
	$(COMPOSE) --profile fhir --profile mcp down

logs: ## Follow compose logs
	$(COMPOSE) logs -f --tail=100

clean: ## Remove caches and build artefacts (does not touch docker volumes)
	rm -rf .pytest_cache .ruff_cache .coverage coverage.xml htmlcov junit.xml dist build
	find . -name __pycache__ -type d -prune -exec rm -rf {} +
	find . -name '*.egg-info' -type d -prune -exec rm -rf {} +
