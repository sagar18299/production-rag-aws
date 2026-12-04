# Production-Grade Enterprise RAG on AWS (`production-rag-aws`)

A complete, production-hardened Retrieval-Augmented Generation (RAG) platform engineered for **AWS ECS Fargate** with **Amazon Bedrock**, **Stateless LiteLLM Proxy Gateway**, **Qdrant Hybrid Search**, **LangGraph Corrective RAG (CRAG)**, **Amazon DynamoDB**, **Amazon ElastiCache Redis**, **SQS Async Ingestion**, **Cognito RS256 JWT + AWS WAFv2**, **Terraform IaC**, and **CI RAG Evaluation Quality Gates**.

![Production RAG AWS Architecture](docs/aws-architecture.png)

---

## Production Problems Solved

| Production Failure Mode | Engineering Solution Built |
| --- | --- |
| **Poor Recall & Lost Context** | Parent-Child (Small-to-Big) chunking with SHA-256 deterministic UUIDs; Qdrant Hybrid Search (1024-dim Titan v2 Dense + BM25 Sparse fused via RRF); Cohere Rerank 3.5 / Amazon Rerank v1 with circuit-breaker fallback. |
| **Hallucinations & Weak Follow-Ups** | LangGraph Corrective RAG (CRAG): history-aware query rewrite → hybrid retrieve → rerank → batched top-3 relevance grading (with optional high-confidence rerank short-circuiting) → retry loop → inline-cited answer or clean abstention, plus meta-conversation detection, stage timings, and SSE TTFT streaming. |
| **Silent Retrieval Drift & Corpus Gaps** | Zero-latency CloudWatch Log Metric Filters (`RagQueryTotal`, `RagQueryAbstained`, `RagCragRetries`, `RagPreStreamTtftMs`), a `>25%` abstention-rate Metric Math alarm + CloudWatch Dashboard, and PII-redacted DynamoDB abstention logging with `export_abstentions_to_golden()` for golden-dataset expansion. |
| **Cross-Tenant / Cross-Role Leaks** | Amazon Cognito RS256 JWT + RBAC; mandatory `tenant_id` & `access_roles` vector ACL filters; versioned, user- and role-scoped Redis cache keys (`rag:cache:{tenant_id}:v{namespace_version}:{user_id}:{role_sig}:{q_hash}`). |
| **Prompt Injection & PII Exposure** | Input regex prompt-injection blocking, automated PII redaction (email, SSN, phone, AWS keys), optional AWS Bedrock Guardrails API, and output grounding verification. |
| **Vendor Lock-In, Throttling & Static Keys** | Stateless LiteLLM Proxy routing logical aliases (`rag-answer`, `rag-fast`, `rag-embed`, `rag-rerank`) to AWS Bedrock (Claude Sonnet 4.5, Nova Pro/Lite, Titan v2, Cohere Rerank) via keyless ECS IAM Task Roles over VPC PrivateLink, with multi-region & Groq failover. |
| **Heavy RDS Ops, Slow Uploads & Re-Index Downtime** | On-Demand DynamoDB (Document Registry, `👍/👎` Feedback, Token Usage Logs), async `S3 → SQS (+ DLQ) → ECS Worker` ingestion, GDPR hard delete with instant cache invalidation, and atomic zero-downtime Qdrant alias swaps. |
| **Silent Prompt/Retrieval Regressions** | GitHub Actions CI runs `ruff`, `mypy`, `pytest`, `pip-audit`, Trivy container scans, keyless GitHub OIDC deploys, and enforces `HitRate@5 ≥ 0.80`, `MRR@5 ≥ 0.70`, and `Faithfulness ≥ 0.75`. |

---

## Architecture Highlights

- **Stateless LLM Gateway (`litellm_config.yaml`):** Routes logical aliases (`rag-answer`, `rag-fast`, `rag-embed`, `rag-rerank`) to **AWS Bedrock** (Claude Sonnet 4.5 / Amazon Nova Pro & Lite / Titan Text Embeddings v2 / Cohere Rerank 3.5) with automatic cross-region and **Groq** failover, zero static AWS keys (ECS IAM Task Role), and VPC PrivateLink routing.
- **Hybrid Retrieval & Zero-Downtime Re-Indexing:** Multi-format loaders (`PDF`, `MD`, `TXT`, `CSV`, `HTML`), Parent-Child chunking with SHA-256 idempotency, Qdrant Dense + Sparse (BM25) search fused via **RRF**, Cross-Encoder reranking, mandatory `tenant_id` + `access_roles` ACL payload filtering, and atomic alias swaps (`POST /v1/index/alias`).
- **Corrective RAG (LangGraph):** `rewrite → retrieve_and_rerank → grade → retry/generate` state machine with versioned YAML prompts (`prompts/*.yaml`), batched top-3 relevance grading, optional rerank score short-circuiting (`RERANK_SKIP_GRADE_THRESHOLD`), meta-conversation handling, inline citations, grounding score, clean abstention, per-stage latency breakdown (`stage_timings`), and real-time SSE streaming with `ttft_ms`.
- **Guardrails & Multi-Tenancy:** Prompt-injection detection, PII redaction, optional **AWS Bedrock Guardrails**, Cognito RS256 JWT / API-Key dev auth, and versioned tenant/user/role-scoped Redis caching (`rag:cache:{tenant_id}:v{namespace_version}:{user_id}:{role_sig}:{q_hash}`).
- **Serverless Operational Store (Amazon DynamoDB):** On-Demand DynamoDB tables (over a free VPC Gateway Endpoint) for **Document Registry**, **User Feedback (`👍/👎`)**, and **Per-Request Token Usage & Abstention Audit Logs** (PII-redacted `abstained_question`, `rewritten_query`, `abstention_reason` stored only on abstentions, with `export_abstentions_to_golden()` for corpus-gap discovery).
- **Zero-Latency CRAG Observability (`infra/terraform/observability.tf`):** Single structured `rag_query_completed` JSON telemetry log per request (zero PII, zero hot-path `PutMetricData` overhead) feeding CloudWatch Log Metric Filters, a `>25%` abstention-rate Metric Math alarm, and the `rag-observability` CloudWatch Dashboard (abstention rate, CRAG retries, SSE TTFT p50/p95, ALB p95/5xx, SQS DLQ).
- **Async Ingestion Pipeline:** `S3 → SQS (+ DLQ) → ECS Ingestion Worker` for scalable async processing, plus synchronous mode for instant local dev.
- **Interactive Console (`ui/streamlit_app.py`):** Cognito Sign-In + Multi-Tenant ACL Simulator (*Acme Admin*, *Acme Engineer*, *Beta Corp*), file upload with role tags, citations expander, and latency/grounding telemetry.

---

## Quick Start (Zero API Keys Required!)

By default, `LLM_GATEWAY_MODE=offline`, `QDRANT_URL=:memory:`, and `DYNAMODB_MODE=memory` let you run the entire API, test suite, and RAG evaluation gate locally with zero external dependencies:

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

## API Reference

| Method & Endpoint | Description | Auth / Scope |
| --- | --- | --- |
| `POST /v1/ingest` | Ingest raw text/JSON document (sync or async SQS mode) | Tenant JWT / API Key |
| `POST /v1/ingest/file` | Upload & ingest `PDF`, `MD`, `TXT`, `CSV`, or `HTML` with `access_roles` | Tenant JWT / API Key |
| `GET /v1/documents` | List tenant documents and ingestion statuses from DynamoDB | Tenant JWT / API Key |
| `GET /v1/documents/{doc_id}` | Fetch ingestion status for a specific document | Tenant JWT / API Key |
| `DELETE /v1/documents/{doc_id}` | GDPR hard delete (vectors + DynamoDB) with instant tenant cache bust | Tenant JWT / API Key |
| `POST /v1/index/alias` | Atomically swap Qdrant collection alias for zero-downtime re-indexing | Admin RBAC only |
| `POST /v1/query` | Run LangGraph CRAG pipeline returning cited answer, grounding & telemetry | Tenant JWT / API Key |
| `POST /v1/query/stream` | Stream answer tokens in real time via Server-Sent Events (SSE) | Tenant JWT / API Key |
| `POST /v1/feedback` | Record user `👍/👎` feedback in DynamoDB | Tenant JWT / API Key |
| `GET /v1/feedback` | Query tenant feedback records (optional `rating` filter) | Tenant JWT / API Key |
| `GET /health/live` | Liveness probe for ALB / ECS | Public |
| `GET /health/ready` | Deep readiness probe (Qdrant, Redis, DynamoDB, LLM Gateway, prompt versions) | Public |

### Quick `curl` Examples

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

## Load Testing (p95 Latency SLOs & Autoscaling)

```bash
uv sync --extra load
uv run locust -f load_tests/locustfile.py --host http://localhost:8000
```

---

## Repository Structure

```text
├── src/prod_rag/
│   ├── api/            # FastAPI app, Cognito/API-Key deps, routes (query, ingest, health)
│   ├── cache/          # Tenant/user/role-scoped Redis cache, chat history, rate limiting
│   ├── evaluation/     # Golden-dataset RAG metrics (HitRate@5, MRR@5, Faithfulness, AbstentionRate) & exporters
│   ├── gateway/        # OpenAI-compatible LiteLLM client + offline dev fallback
│   ├── guardrails/     # Prompt-injection detection, PII redaction, Bedrock & output guards
│   ├── ingestion/      # Multi-format loaders, Parent-Child chunker, indexer, SQS worker
│   ├── prompts/        # Versioned YAML prompt registry
│   ├── retrieval/      # Dense+Sparse embedder, Qdrant hybrid store, query rewrite, reranker
│   ├── storage/        # On-Demand DynamoDB store (documents, feedback, token usage & abstention logs)
│   └── workflow/       # LangGraph Corrective RAG (CRAG) state machine
├── prompts/            # Externalized YAML prompt templates (v1)
├── ui/                 # Streamlit Console & Multi-Tenant ACL Simulator
├── evals/              # Golden dataset & sample documents for CI quality gate
├── load_tests/         # Locust load testing suite
├── infra/terraform/    # AWS VPC, ECS Fargate, ALB+WAFv2, DynamoDB, ElastiCache, CloudWatch
├── docs/               # AWS architecture diagram & technical showcase assets
└── .github/workflows/  # CI quality/eval gate + keyless GitHub OIDC AWS CD
```

---

## Deploying to AWS (Terraform + GitHub OIDC)

1. Enable model access in the **Amazon Bedrock** console (primary region **`ap-south-1`** for Claude Sonnet 4.5, Amazon Nova Pro/Lite, and Titan Text Embeddings v2; plus **`us-east-1`** / **`us-west-2`** for cross-region fallback and Cohere Rerank 3.5 / Amazon Rerank v1).
2. Provision AWS infrastructure:
   ```bash
   cd infra/terraform
   cp dev.tfvars.example dev.tfvars   # Set your Qdrant Cloud cluster URL
   terraform init
   terraform plan -var-file="dev.tfvars"
   terraform apply -var-file="dev.tfvars"
   ```
3. Set the GitHub repository variable `AWS_DEPLOY_ROLE_ARN` (IAM role trusting GitHub OIDC) so `.github/workflows/deploy-aws.yml` builds, Trivy-scans, pushes immutable images to ECR, and rolls out ECS Fargate automatically on every push to `main`.
