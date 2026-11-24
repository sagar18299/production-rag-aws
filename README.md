# Production-Grade Enterprise RAG on AWS (`production-rag-aws`)

A complete, production-ready Retrieval-Augmented Generation (RAG) system engineered for **AWS ECS Fargate** with **Amazon Bedrock**, **Stateless LiteLLM Proxy Gateway**, **Qdrant Hybrid Search**, **LangGraph Corrective RAG (CRAG)**, **Amazon DynamoDB**, **Amazon ElastiCache Redis**, **SQS Async Ingestion**, **Cognito JWT + WAF**, and **CI Evaluation Quality Gates**.

---

## Architecture Highlights

- **LLM Gateway (`litellm_config.yaml`):** Stateless LiteLLM Proxy routing logical model aliases (`rag-answer`, `rag-fast`, `rag-embed`, `rag-rerank`) to **AWS Bedrock** (Claude 3.5 Sonnet / Amazon Nova Pro & Lite / Titan Text Embeddings v2 / Cohere Rerank 3.5) with automatic failover to **Groq**, zero static AWS keys (uses ECS IAM Task Role), and PrivateLink VPC routing.
- **Hybrid Retrieval + Zero-Downtime Re-Indexing:** Parent-Child (Small-to-Big) chunking with SHA-256 idempotency, Qdrant Dense + Sparse (BM25) search fused via **Reciprocal Rank Fusion (RRF)**, Cross-Encoder reranking with circuit-breaker fallback, mandatory `tenant_id` + `access_roles` ACL payload filtering, and atomic collection alias swaps (`POST /v1/index/alias`).
- **Corrective RAG (LangGraph):** History-aware query rewriting (`rag-fast`) -> hybrid search -> rerank -> relevance grading -> retry loop -> grounded citation generation (`rag-answer`) with clean abstention.
- **Guardrails & Multi-Tenancy:** Prompt injection detection, PII redaction, optional **AWS Bedrock Guardrails**, Cognito RS256 JWT / API-Key auth, and **tenant-and-role-scoped Redis caching** (`rag:cache:{tenant}:{role_hash}:{query_hash}`).
- **Serverless Operational Store (Amazon DynamoDB):** Replaces RDS Postgres with On-Demand DynamoDB tables (over a free VPC Gateway Endpoint) for **Document Registry / Ingestion Status**, **User Feedback (`👍/👎`)**, and **Per-Request Token Usage Logs**.
- **Async Ingestion Pipeline:** `S3 -> SQS (+ DLQ) -> ECS Ingestion Worker` for large uploads, plus synchronous mode for instant local dev.
- **CI Quality Gate:** GitHub Actions runs `ruff`, `mypy`, `pytest`, `pip-audit`, Trivy container scanning, and enforces `HitRate@5 >= 0.80`, `MRR@5 >= 0.70`, and `Faithfulness >= 0.75` against `evals/golden_dataset.json`.

---

## Quick Start (Zero API Keys Required!)

By default, `LLM_GATEWAY_MODE=offline`, `QDRANT_URL=:memory:`, and `DYNAMODB_MODE=memory` let you run the entire API, tests, and evaluation suite immediately with zero external dependencies:

```bash
# 1. Install dependencies
uv sync --extra dev --extra ui

# 2. Run unit + integration tests
uv run pytest -v

# 3. Run the Golden Dataset Evaluation Quality Gate
uv run prod-rag-eval --dataset evals/golden_dataset.json --docs evals/sample_docs

# 4. Start the FastAPI server
uv run uvicorn prod_rag.api.main:app --reload --port 8000

# 5. (Optional) Launch the Streamlit Console UI in a second terminal
uv run streamlit run ui/streamlit_app.py --server.port 8501
```

---

## Full Local Docker Stack (LiteLLM + Qdrant + Redis + DynamoDB Local)

```bash
cp .env.example .env
# Add AWS credentials (for Bedrock) and/or GROQ_API_KEY in .env
docker compose up --build -d
```

- FastAPI Swagger UI: `http://localhost:8000/docs`
- LiteLLM Proxy Gateway: `http://localhost:4000`
- Qdrant Dashboard: `http://localhost:6333/dashboard`

---

## API Examples

```bash
# Ingest a role-restricted document
curl -X POST http://localhost:8000/v1/ingest \
  -H "X-API-Key: dev-admin-key" \
  -H "Content-Type: application/json" \
  -d '{
    "doc_id": "runbook-1",
    "source": "runbook.md",
    "content": "Disaster recovery RTO is 30 minutes and RPO is 24 hours.",
    "access_roles": ["engineering"]
  }'

# Query with citations & grounding score
curl -X POST http://localhost:8000/v1/query \
  -H "X-API-Key: dev-eng-key" \
  -H "Content-Type: application/json" \
  -d '{"question": "What is our disaster recovery RTO and RPO?"}'

# Stream tokens via SSE
curl -N -X POST http://localhost:8000/v1/query/stream \
  -H "X-API-Key: dev-eng-key" \
  -H "Content-Type: application/json" \
  -d '{"question": "What is our disaster recovery RTO and RPO?"}'

# GDPR Hard Delete
curl -X DELETE http://localhost:8000/v1/documents/runbook-1 \
  -H "X-API-Key: dev-admin-key"
```

---

## Deploying to AWS (Terraform + GitHub OIDC)

1. Enable model access in the **Amazon Bedrock** console (`us-east-1`) for Claude 3.5 Sonnet, Amazon Nova Pro/Lite, Titan Text Embeddings v2, and Cohere Rerank 3.5.
2. Provision AWS infrastructure:
   ```bash
   cd infra/terraform
   terraform init
   terraform plan -var="qdrant_url=https://YOUR-CLUSTER.cloud.qdrant.io:6333"
   terraform apply -var="qdrant_url=https://YOUR-CLUSTER.cloud.qdrant.io:6333"
   ```
3. Set the GitHub repository variable `AWS_DEPLOY_ROLE_ARN` (IAM role trusting GitHub OIDC) so `.github/workflows/deploy-aws.yml` builds, Trivy-scans, pushes to ECR, and rolls out ECS Fargate automatically on every push to `main`.
