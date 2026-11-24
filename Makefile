.PHONY: install dev worker ui lint typecheck test eval docker-up docker-down tf-init tf-plan

install:
	uv sync --extra dev --extra ui

dev:
	uv run uvicorn prod_rag.api.main:app --reload --host 0.0.0.0 --port 8000

worker:
	uv run prod-rag-worker

ui:
	uv run streamlit run ui/streamlit_app.py --server.port 8501

lint:
	uv run ruff check src tests
	uv run ruff format --check src tests

typecheck:
	uv run mypy src

test:
	uv run pytest -v

eval:
	uv run prod-rag-eval --dataset evals/golden_dataset.json --docs evals/sample_docs

docker-up:
	docker compose up --build -d

docker-down:
	docker compose down -v

tf-init:
	terraform -chdir=infra/terraform init

tf-plan:
	terraform -chdir=infra/terraform plan
