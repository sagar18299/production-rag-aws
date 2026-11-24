"""Locust load test for verifying p95 latency SLOs and ECS Fargate autoscaling."""

from __future__ import annotations

import random

from locust import HttpUser, between, task

SAMPLE_QUESTIONS = [
    "How does zero-downtime re-indexing work in Qdrant?",
    "What is the RTO and RPO for production outages?",
    "How does ECS Fargate authenticate to AWS Bedrock without static keys?",
    "What happens when a document fails ingestion in SQS?",
    "How is tenant isolation enforced in the Redis cache?",
]


class RAGApiUser(HttpUser):
    wait_time = between(0.5, 2.0)

    def on_start(self) -> None:
        self.headers = {"X-API-Key": "dev-eng-key", "Content-Type": "application/json"}

    @task(5)
    def query_knowledge_base(self) -> None:
        self.client.post(
            "/v1/query",
            headers=self.headers,
            json={"question": random.choice(SAMPLE_QUESTIONS), "use_cache": True},
        )

    @task(1)
    def check_readiness(self) -> None:
        self.client.get("/health/ready")
