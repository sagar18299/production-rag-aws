"""Pydantic v2 domain models for multi-tenant RAG ingestion, retrieval, generation, and feedback."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any, Literal

from pydantic import BaseModel, Field


class TenantContext(BaseModel):
    """Authenticated caller identity used to enforce Document-Level ACLs and cache isolation."""

    tenant_id: str = Field(..., min_length=1)
    user_id: str = Field(..., min_length=1)
    roles: list[str] = Field(default_factory=lambda: ["general"])


class RawDocument(BaseModel):
    """Loaded document before chunking."""

    doc_id: str
    source: str
    content: str
    tenant_id: str
    access_roles: list[str] = Field(default_factory=lambda: ["general"])
    metadata: dict[str, Any] = Field(default_factory=dict)


class DocumentChunk(BaseModel):
    """Child chunk linked to its larger parent chunk for Small-to-Big retrieval."""

    chunk_id: str
    doc_id: str
    parent_id: str
    child_text: str
    parent_text: str
    source: str
    chunk_index: int
    content_sha256: str
    tenant_id: str
    access_roles: list[str] = Field(default_factory=lambda: ["general"])
    metadata: dict[str, Any] = Field(default_factory=dict)


class RetrievedChunk(BaseModel):
    """Chunk returned from Qdrant hybrid search / reranker."""

    chunk_id: str
    doc_id: str
    parent_id: str
    source: str
    child_text: str
    parent_text: str
    score: float
    rerank_score: float | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class Citation(BaseModel):
    """Verifiable source citation attached to an answer."""

    index: int
    doc_id: str
    chunk_id: str
    source: str
    score: float
    excerpt: str


class IngestTextRequest(BaseModel):
    """Direct text/markdown ingestion payload."""

    doc_id: str | None = None
    source: str = Field(..., min_length=1, examples=["runbooks/ecs_scaling.md"])
    content: str = Field(..., min_length=1)
    access_roles: list[str] = Field(default_factory=lambda: ["engineering"])
    metadata: dict[str, Any] = Field(default_factory=dict)
    async_mode: bool = False


class IngestResponse(BaseModel):
    doc_id: str
    status: Literal["QUEUED", "INDEXED", "SKIPPED_UNCHANGED", "FAILED"]
    chunks_indexed: int = 0
    content_sha256: str = ""
    collection: str = ""
    message: str = ""


class DocumentRecord(BaseModel):
    """Document lifecycle record stored in DynamoDB."""

    doc_id: str
    tenant_id: str
    source: str
    content_sha256: str
    access_roles: list[str] = Field(default_factory=list)
    status: Literal["QUEUED", "INDEXED", "FAILED", "DELETED"] = "INDEXED"
    chunk_count: int = 0
    version: int = 1
    collection: str = ""
    updated_at: str = Field(default_factory=lambda: datetime.now(UTC).isoformat())
    error_message: str | None = None


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=2, max_length=4000)
    session_id: str | None = None
    top_k: int | None = Field(default=None, ge=1, le=50)
    source_filter: str | None = None
    use_cache: bool = True


class StageTimings(BaseModel):
    """Per-stage latency breakdown in milliseconds for CRAG observability."""

    rewrite_ms: float = 0.0
    retrieve_ms: float = 0.0
    rerank_ms: float = 0.0
    grade_ms: float = 0.0
    ttft_ms: float | None = None


class QueryMetadata(BaseModel):
    """Observability and audit metadata returned with every RAG response."""

    request_id: str
    model_answer: str
    model_fast: str
    prompt_version: str
    index_alias: str
    cache_hit: bool = False
    crag_retries: int = 0
    reranker_used: bool = True
    grader_skipped: bool = False
    rewritten_query: str = ""
    latency_ms: float = 0.0
    stage_timings: StageTimings = Field(default_factory=StageTimings)
    prompt_tokens: int = 0
    completion_tokens: int = 0


class QueryResponse(BaseModel):
    answer: str
    citations: list[Citation] = Field(default_factory=list)
    abstained: bool = False
    grounding_score: float = 1.0
    metadata: QueryMetadata


class FeedbackRequest(BaseModel):
    request_id: str = Field(..., min_length=1)
    question: str = Field(..., min_length=1)
    answer: str = Field(..., min_length=1)
    rating: Literal["up", "down"]
    comment: str = ""
    expected_doc_ids: list[str] = Field(default_factory=list)
    prompt_version: str = ""
    model_id: str = ""


class FeedbackRecord(FeedbackRequest):
    feedback_id: str
    tenant_id: str
    user_id: str
    created_at: str = Field(default_factory=lambda: datetime.now(UTC).isoformat())


class UsageRecord(BaseModel):
    """Per-request token usage, latency, and optional abstention audit log persisted to DynamoDB."""

    request_id: str
    tenant_id: str
    user_id: str
    model_id: str
    prompt_tokens: int
    completion_tokens: int
    latency_ms: float
    cache_hit: bool = False
    abstained: bool = False
    crag_retries: int = 0
    abstention_reason: Literal["no_chunks", "grade_failed", "output_guard"] | None = None
    abstained_question: str | None = None
    rewritten_query: str | None = None
    created_at: str = Field(default_factory=lambda: datetime.now(UTC).isoformat())


class AliasSwitchRequest(BaseModel):
    alias_name: str = Field(default="docs_active", min_length=1)
    target_collection: str = Field(..., min_length=1)
