# Multi-Tenant Security, ACLs, and Redis Caching Policy

## Document-Level Access Control (ACL)
Every chunk stored in Qdrant carries mandatory `tenant_id` and `access_roles` payload fields. Caller identity is extracted from Amazon Cognito RS256 JWT tokens (or API keys in dev). Qdrant enforces a mandatory pre-filter on `tenant_id` and `access_roles` on every hybrid search query so users from one tenant or role can never retrieve unauthorized documents.

## Tenant-Scoped ElastiCache Redis Caching
To prevent cross-tenant cache poisoning, every Redis cache key is prefixed with both `tenant_id` and a SHA-256 hash of the caller's sorted `roles` (`rag:cache:{tenant_id}:{role_hash}:{query_hash}`). Cache entries expire automatically after 600 seconds and are immediately invalidated whenever a document is ingested or hard-deleted for GDPR compliance.

## Production SLOs & Recovery Targets
- Target p95 query latency: under 3.0 seconds.
- Target 5xx error rate: below 1 percent.
- Disaster recovery targets: RPO is 24 hours (daily Qdrant snapshots to S3) and RTO is 30 minutes.
