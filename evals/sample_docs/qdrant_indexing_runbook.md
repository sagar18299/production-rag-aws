# Qdrant Hybrid Indexing & Async SQS Ingestion Runbook

## Zero-Downtime Re-Indexing with Collection Aliases
Production queries always target the Qdrant collection alias `docs_active`, never a physical collection name directly. When changing the embedding model or chunking strategy, engineers create a new collection (for example `docs_v2`), backfill all documents from S3, validate quality against the golden dataset, and atomically switch `docs_active` from `docs_v1` to `docs_v2` via `POST /v1/index/alias`.

## Async Ingestion Pipeline (S3 -> SQS -> Worker)
Large PDF and DOCX uploads are written to Amazon S3 and enqueued onto an Amazon SQS queue consumed by a dedicated ECS Fargate Ingestion Worker service. If a document fails parsing or embedding 3 times (`maxReceiveCount = 3`), SQS automatically moves the message to the Dead-Letter Queue (DLQ) and triggers a CloudWatch Alarm so on-call engineers can inspect the corrupt file without blocking live query traffic.

## Operational State in Amazon DynamoDB
Document ingestion status (`QUEUED`, `INDEXED`, `FAILED`, `DELETED`), content SHA-256 hashes for idempotency, user thumbs-up/down feedback, and per-request token usage logs are stored in On-Demand Amazon DynamoDB tables accessed over a free VPC Gateway Endpoint.
