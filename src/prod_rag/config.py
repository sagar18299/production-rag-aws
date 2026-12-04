"""Typed application configuration using Pydantic Settings."""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

_DEFAULT_DEV_API_KEYS_JSON = (
    '{"dev-admin-key":{"tenant_id":"acme","user_id":"admin-1","roles":["admin","engineering","hr"]},'
    '"dev-eng-key":{"tenant_id":"acme","user_id":"eng-1","roles":["engineering"]},'
    '"dev-beta-key":{"tenant_id":"beta-corp","user_id":"user-1","roles":["engineering"]}}'
)


def _default_prompts_dir() -> Path:
    repo_relative = Path(__file__).resolve().parents[2] / "prompts"
    if repo_relative.exists():
        return repo_relative
    cwd_relative = Path.cwd() / "prompts"
    if cwd_relative.exists():
        return cwd_relative
    return Path("/app/prompts")


class Settings(BaseSettings):
    """Centralized, validated environment configuration for API, Worker, and Eval CLI."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # --- Application ---
    app_name: str = "production-rag-aws"
    app_env: Literal["dev", "staging", "prod", "test"] = "dev"
    log_level: str = "INFO"
    api_host: str = "0.0.0.0"
    api_port: int = 8000
    cors_origins: str = "http://localhost:8501,http://localhost:3000"
    prompts_dir: Path = Field(default_factory=_default_prompts_dir)

    # --- Authentication & Multi-Tenancy ---
    api_keys_json: str = Field(default=_DEFAULT_DEV_API_KEYS_JSON)
    allow_api_key_auth_in_prod: bool = False
    cognito_user_pool_id: str = ""
    cognito_app_client_id: str = ""
    cognito_region: str = "us-east-1"

    # --- LLM Gateway (LiteLLM Proxy -> AWS Bedrock / Groq) ---
    llm_gateway_mode: Literal["gateway", "offline"] = "offline"
    llm_gateway_base_url: str = "http://localhost:4000/v1"
    llm_gateway_api_key: str = "sk-litellm-dev-master-key"
    llm_answer_model: str = "rag-answer"
    llm_fast_model: str = "rag-fast"
    llm_embed_model: str = "rag-embed"
    llm_rerank_model: str = "rag-rerank"
    llm_timeout_seconds: float = 45.0
    llm_max_retries: int = 3
    embedding_batch_size: int = 4
    embedding_max_concurrency: int = 2
    embedding_rate_limit_max_retries: int = 5
    embedding_rate_limit_base_delay: float = 1.0
    embedding_batch_delay_seconds: float = 0.0

    # --- AWS & Bedrock Guardrails ---
    aws_region: str = "us-east-1"
    bedrock_guardrail_id: str = ""
    bedrock_guardrail_version: str = "DRAFT"

    # --- Qdrant Vector Database ---
    qdrant_url: str = ":memory:"
    qdrant_api_key: str = ""
    qdrant_collection_alias: str = "docs_active"
    qdrant_collection_name: str = "docs_v1"
    embedding_dim: int = 384

    # --- Redis / AWS ElastiCache ---
    redis_url: str = ""
    cache_ttl_seconds: int = 600
    cache_degraded_ttl_seconds: int = 60
    cache_abstention_ttl_seconds: int = 30
    cache_min_grounding_score: float = 0.65
    rate_limit_requests_per_minute: int = 60

    # --- AWS DynamoDB (Doc Registry, Feedback, Token Usage) ---
    dynamodb_mode: Literal["memory", "local", "aws"] = "memory"
    dynamodb_endpoint_url: str = ""
    dynamodb_documents_table: str = "rag-documents"
    dynamodb_feedback_table: str = "rag-feedback"
    dynamodb_usage_table: str = "rag-usage"

    # --- Async Ingestion (S3 + SQS) ---
    s3_documents_bucket: str = ""
    sqs_ingestion_queue_url: str = ""

    # --- Retrieval, Chunking & CRAG Tuning ---
    child_chunk_size: int = 350
    child_chunk_overlap: int = 50
    parent_chunk_size: int = 1200
    parent_chunk_overlap: int = 120
    retrieval_top_k: int = 15
    rerank_top_n: int = 5
    rerank_timeout_seconds: float = 1.5
    rerank_skip_grade_threshold: float | None = None
    max_crag_retries: int = 1

    # --- CI Evaluation Quality Gate Thresholds ---
    eval_min_hit_rate: float = 0.80
    eval_min_mrr: float = 0.70
    eval_min_faithfulness: float = 0.75

    def parsed_api_keys(self) -> dict[str, dict[str, Any]]:
        """Parse configured API keys JSON mapping key -> tenant/user/roles.

        Hardcoded default dev keys are strictly disabled when `app_env == "prod"`.
        """
        if self.app_env == "prod" and (
            not self.allow_api_key_auth_in_prod
            or self.api_keys_json.strip() == _DEFAULT_DEV_API_KEYS_JSON
        ):
            return {}
        try:
            data = json.loads(self.api_keys_json)
            return data if isinstance(data, dict) else {}
        except json.JSONDecodeError:
            return {}

    def parsed_cors_origins(self) -> list[str]:
        """Parse comma-separated CORS origins."""
        origins = [o.strip() for o in self.cors_origins.split(",") if o.strip()]
        return origins or ["http://localhost:8501"]


@lru_cache
def get_settings() -> Settings:
    """Return cached singleton Settings instance."""
    return Settings()
