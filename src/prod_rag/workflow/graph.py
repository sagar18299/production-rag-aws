"""LangGraph Corrective RAG (CRAG) workflow orchestrating rewrite -> hybrid retrieve -> rerank -> grade -> generate."""

from __future__ import annotations

import asyncio
import copy
import json
import re
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any, Literal, TypedDict

from langgraph.graph import END, START, StateGraph

from prod_rag.cache.redis_cache import (
    RedisStateStore,
    build_tenant_cache_key,
    normalize_cache_query,
)
from prod_rag.config import Settings
from prod_rag.gateway.llm_client import LLMGatewayClient
from prod_rag.guardrails.input_guard import InputGuardrail
from prod_rag.guardrails.output_guard import OutputGuardrail
from prod_rag.logging_config import get_logger, request_id_ctx
from prod_rag.models.schemas import (
    Citation,
    QueryMetadata,
    QueryRequest,
    QueryResponse,
    RetrievedChunk,
    StageTimings,
    TenantContext,
    UsageRecord,
)
from prod_rag.prompts.registry import PromptRegistry
from prod_rag.retrieval.embeddings import HybridEmbedder
from prod_rag.retrieval.qdrant_store import QdrantHybridStore
from prod_rag.retrieval.query_transform import QueryTransformer
from prod_rag.retrieval.reranker import CrossEncoderReranker
from prod_rag.storage.dynamodb_store import DynamoDBStore

logger = get_logger(__name__)

_META_CONVERSATION_PATTERNS = (
    re.compile(r"\b(previous|last|above)\s+(answer|response|message)\b", re.I),
    re.compile(
        r"\b(make\s+it|make\s+that|make\s+this)\s+(shorter|longer|simpler|concise|brief)\b", re.I
    ),
    re.compile(r"\b(summarize|recap)\s+(our\s+)?(conversation|chat|discussion|above)\b", re.I),
    re.compile(
        r"\b(as\s+a\s+table|in\s+bullet\s+points|bullet\s+list|rephrase\s+(that|it)|rewrite\s+(that|it))\b",
        re.I,
    ),
)


def is_meta_conversation_query(question: str) -> bool:
    """Return True when the query asks to reformat or summarize prior turns rather than retrieve facts."""
    return any(pattern.search(question) for pattern in _META_CONVERSATION_PATTERNS)


class RAGState(TypedDict, total=False):
    question: str
    sanitized_question: str
    rewritten_query: str
    tenant: TenantContext
    history: list[dict[str, str]]
    source_filter: str | None
    top_k: int
    attempt: int
    retrieved_chunks: list[RetrievedChunk]
    reranker_used: bool
    grader_skipped: bool
    docs_relevant: bool
    answer: str
    abstained: bool
    abstention_reason: Literal["no_chunks", "grade_failed", "output_guard"] | None
    grounding_score: float
    citations: list[Citation]
    model_used: str
    prompt_version: str
    prompt_tokens: int
    completion_tokens: int
    rewrite_ms: float
    retrieve_ms: float
    rerank_ms: float
    grade_ms: float


def _format_context(chunks: list[RetrievedChunk]) -> str:
    lines = []
    for idx, chunk in enumerate(chunks, start=1):
        lines.append(
            f"[{idx}] (source: {chunk.source}, doc_id: {chunk.doc_id}): {chunk.parent_text}"
        )
    return "\n\n".join(lines)


class CorrectiveRAGPipeline:
    """End-to-end production RAG pipeline built on LangGraph."""

    def __init__(
        self,
        *,
        settings: Settings,
        gateway: LLMGatewayClient,
        store: QdrantHybridStore,
        embedder: HybridEmbedder,
        reranker: CrossEncoderReranker,
        cache: RedisStateStore,
        db: DynamoDBStore,
        prompts: PromptRegistry,
    ) -> None:
        self.settings = settings
        self.gateway = gateway
        self.store = store
        self.embedder = embedder
        self.reranker = reranker
        self.cache = cache
        self.db = db
        self.prompts = prompts
        self.input_guard = InputGuardrail(settings)
        self.output_guard = OutputGuardrail()
        self.query_transformer = QueryTransformer(settings, gateway, prompts)
        self._inflight_locks: dict[str, tuple[asyncio.Lock, int]] = {}
        self.retrieval_graph = self._build_retrieval_graph()
        self.graph = self._build_graph()

    def _build_retrieval_graph(self) -> Any:
        builder: StateGraph[RAGState] = StateGraph(RAGState)
        builder.add_node("rewrite", self._node_rewrite)
        builder.add_node("retrieve_and_rerank", self._node_retrieve_and_rerank)
        builder.add_node("grade", self._node_grade)

        builder.add_edge(START, "rewrite")
        builder.add_edge("rewrite", "retrieve_and_rerank")
        builder.add_edge("retrieve_and_rerank", "grade")
        builder.add_conditional_edges(
            "grade",
            self._route_after_grade,
            {"retry": "rewrite", "generate": END},
        )
        return builder.compile()

    def _build_graph(self) -> Any:
        builder: StateGraph[RAGState] = StateGraph(RAGState)
        builder.add_node("rewrite", self._node_rewrite)
        builder.add_node("retrieve_and_rerank", self._node_retrieve_and_rerank)
        builder.add_node("grade", self._node_grade)
        builder.add_node("generate", self._node_generate)

        builder.add_edge(START, "rewrite")
        builder.add_edge("rewrite", "retrieve_and_rerank")
        builder.add_edge("retrieve_and_rerank", "grade")
        builder.add_conditional_edges(
            "grade",
            self._route_after_grade,
            {"retry": "rewrite", "generate": "generate"},
        )
        builder.add_edge("generate", END)
        return builder.compile()

    async def _node_rewrite(self, state: RAGState) -> dict[str, Any]:
        attempt = state.get("attempt", 0)
        if attempt == 0 and state.get("rewritten_query"):
            return {"rewritten_query": state["rewritten_query"]}
        t0 = time.perf_counter()
        rewritten = await self.query_transformer.rewrite(
            state["sanitized_question"],
            state.get("history", []),
            attempt=attempt,
        )
        elapsed_ms = round((time.perf_counter() - t0) * 1000, 2)
        return {
            "rewritten_query": rewritten,
            "rewrite_ms": round(state.get("rewrite_ms", 0.0) + elapsed_ms, 2),
        }

    async def _node_retrieve_and_rerank(self, state: RAGState) -> dict[str, Any]:
        query = state["rewritten_query"]
        t_ret = time.perf_counter()
        dense_vec, sparse_vec = await self.embedder.embed_query(query)
        candidates = await asyncio.to_thread(
            self.store.hybrid_search,
            dense_vector=dense_vec,
            sparse_vector=sparse_vec,
            tenant=state["tenant"],
            top_k=state.get("top_k", self.settings.retrieval_top_k),
            source_filter=state.get("source_filter"),
        )
        retrieve_ms = round((time.perf_counter() - t_ret) * 1000, 2)

        t_rerank = time.perf_counter()
        reranked, reranker_used = await self.reranker.rerank(
            query=query,
            chunks=candidates,
            top_n=self.settings.rerank_top_n,
        )
        rerank_ms = round((time.perf_counter() - t_rerank) * 1000, 2)
        return {
            "retrieved_chunks": reranked,
            "reranker_used": reranker_used,
            "retrieve_ms": round(state.get("retrieve_ms", 0.0) + retrieve_ms, 2),
            "rerank_ms": round(state.get("rerank_ms", 0.0) + rerank_ms, 2),
        }

    async def _node_grade(self, state: RAGState) -> dict[str, Any]:
        chunks = state.get("retrieved_chunks", [])
        attempt = state.get("attempt", 0)
        if not chunks:
            return {
                "docs_relevant": False,
                "attempt": attempt + 1,
                "grader_skipped": False,
                "abstention_reason": "no_chunks",
            }

        threshold = self.settings.rerank_skip_grade_threshold
        top_rerank = chunks[0].rerank_score
        if (
            threshold is not None
            and state.get("reranker_used", False)
            and top_rerank is not None
            and top_rerank >= threshold
        ):
            return {
                "docs_relevant": True,
                "grader_skipped": True,
                "abstention_reason": None,
            }

        t_grade = time.perf_counter()
        tpl = self.prompts.get("doc_grader")
        context = _format_context(chunks[:3])
        res = await self.gateway.chat_completion(
            system_prompt=tpl.system,
            user_prompt=tpl.render_user(question=state["rewritten_query"], context=context),
            model=self.settings.llm_fast_model,
            temperature=0.0,
            max_tokens=150,
        )
        grade_ms = round((time.perf_counter() - t_grade) * 1000, 2)
        relevant = True
        try:
            parsed = json.loads(res.content)
            relevant = bool(parsed.get("relevant", True))
        except Exception:
            relevant = "false" not in res.content.lower()

        return {
            "docs_relevant": relevant,
            "attempt": attempt + (0 if relevant else 1),
            "grader_skipped": False,
            "abstention_reason": None if relevant else "grade_failed",
            "grade_ms": round(state.get("grade_ms", 0.0) + grade_ms, 2),
            "prompt_tokens": state.get("prompt_tokens", 0) + res.prompt_tokens,
            "completion_tokens": state.get("completion_tokens", 0) + res.completion_tokens,
        }

    def _route_after_grade(self, state: RAGState) -> str:
        if state.get("docs_relevant", False):
            return "generate"
        if state.get("attempt", 0) <= self.settings.max_crag_retries:
            return "retry"
        return "generate"

    @staticmethod
    def _build_citations(chunks: list[RetrievedChunk]) -> list[Citation]:
        return [
            Citation(
                index=idx,
                doc_id=chunk.doc_id,
                chunk_id=chunk.chunk_id,
                source=chunk.source,
                score=chunk.rerank_score if chunk.rerank_score is not None else chunk.score,
                excerpt=chunk.child_text[:280],
            )
            for idx, chunk in enumerate(chunks, start=1)
        ]

    async def _node_generate(self, state: RAGState) -> dict[str, Any]:
        chunks = state.get("retrieved_chunks", [])
        tpl = self.prompts.get("grounded_answer")

        if not chunks or not state.get("docs_relevant", False):
            return {
                "answer": "I do not have enough information in the provided documents to answer that.",
                "abstained": True,
                "abstention_reason": "no_chunks" if not chunks else "grade_failed",
                "grounding_score": 1.0,
                "citations": [],
                "model_used": self.settings.llm_answer_model,
                "prompt_version": tpl.version_tag,
            }

        context = _format_context(chunks)
        res = await self.gateway.chat_completion(
            system_prompt=tpl.system,
            user_prompt=tpl.render_user(context=context, question=state["sanitized_question"]),
            model=self.settings.llm_answer_model,
            temperature=0.1,
            max_tokens=1200,
        )
        checked = self.output_guard.verify(res.content, chunks)
        citations = self._build_citations(chunks)
        return {
            "answer": checked.answer,
            "abstained": checked.abstained,
            "abstention_reason": "output_guard" if checked.abstained else None,
            "grounding_score": checked.grounding_score,
            "citations": [] if checked.abstained else citations,
            "model_used": res.model,
            "prompt_version": tpl.version_tag,
            "prompt_tokens": state.get("prompt_tokens", 0) + res.prompt_tokens,
            "completion_tokens": state.get("completion_tokens", 0) + res.completion_tokens,
        }

    @asynccontextmanager
    async def _singleflight(self, key: str) -> AsyncIterator[None]:
        """Coalesce concurrent duplicate cache misses in-process without leaking lock objects."""
        lock, waiters = self._inflight_locks.get(key, (asyncio.Lock(), 0))
        self._inflight_locks[key] = (lock, waiters + 1)
        try:
            async with lock:
                yield
        finally:
            cur_lock, cur_waiters = self._inflight_locks[key]
            if cur_waiters <= 1:
                self._inflight_locks.pop(key, None)
            else:
                self._inflight_locks[key] = (cur_lock, cur_waiters - 1)

    def _cache_scope_kwargs(self, req: QueryRequest, snapshot_ver: int) -> dict[str, Any]:
        return {
            "namespace_version": snapshot_ver,
            "top_k": req.top_k or self.settings.retrieval_top_k,
            "collection": self.store.target_collection_name,
            "prompt_version": self.prompts.get("grounded_answer").version_tag,
        }

    def _select_cache_ttl(
        self, *, abstained: bool, grounding_score: float, reranker_used: bool
    ) -> int | None:
        if abstained:
            return self.settings.cache_abstention_ttl_seconds
        if grounding_score < self.settings.cache_min_grounding_score:
            return None
        if self.settings.llm_gateway_mode == "gateway" and not reranker_used:
            return self.settings.cache_degraded_ttl_seconds
        return self.settings.cache_ttl_seconds

    async def _write_two_phase_cache(
        self,
        *,
        tenant: TenantContext,
        req: QueryRequest,
        sanitized_q: str,
        rewritten_q: str,
        history: list[dict[str, str]],
        payload: dict[str, Any],
        scope: dict[str, Any],
        ttl: int | None,
    ) -> None:
        if ttl is None:
            return
        await asyncio.to_thread(
            self.cache.set_cached_response,
            tenant,
            rewritten_q,
            payload,
            req.source_filter,
            ttl_override=ttl,
            **scope,
        )
        if not history and normalize_cache_query(sanitized_q) != normalize_cache_query(rewritten_q):
            await asyncio.to_thread(
                self.cache.set_cached_response,
                tenant,
                sanitized_q,
                payload,
                req.source_filter,
                ttl_override=ttl,
                **scope,
            )

    @staticmethod
    def _log_query_telemetry(
        *,
        endpoint: Literal["query", "stream"],
        abstained: bool,
        abstention_reason: str | None,
        crag_retries: int,
        reranker_used: bool,
        grader_skipped: bool,
        cache_hit: bool,
        latency_ms: float,
        stage_timings: StageTimings,
    ) -> None:
        """Emit a single structured JSON event consumed by CloudWatch Log Metric Filters."""
        fields: dict[str, Any] = {
            "event": "rag_query_completed",
            "endpoint": endpoint,
            "abstained": abstained,
            "abstention_reason": abstention_reason,
            "crag_retries": crag_retries,
            "reranker_used": reranker_used,
            "grader_skipped": grader_skipped,
            "cache_hit": cache_hit,
            "latency_ms": latency_ms,
            "rewrite_ms": stage_timings.rewrite_ms,
            "retrieve_ms": stage_timings.retrieve_ms,
            "rerank_ms": stage_timings.rerank_ms,
            "grade_ms": stage_timings.grade_ms,
        }
        if stage_timings.ttft_ms is not None:
            fields["ttft_ms"] = stage_timings.ttft_ms
        logger.info("RAG query completed", extra={"extra_fields": fields})

    async def _finalize_cache_hit(
        self,
        *,
        cached: dict[str, Any],
        tenant: TenantContext,
        session_id: str | None,
        sanitized_q: str,
        rewritten_q: str,
        req_id: str,
        start: float,
    ) -> QueryResponse:
        copied = copy.deepcopy(cached)
        latency_ms = round((time.perf_counter() - start) * 1000, 2)
        meta = copied.setdefault("metadata", {})
        meta["cache_hit"] = True
        meta["request_id"] = req_id
        meta["latency_ms"] = latency_ms
        meta["rewritten_query"] = rewritten_q
        response = QueryResponse(**copied)

        await asyncio.to_thread(
            self.cache.append_history, tenant.tenant_id, session_id, sanitized_q, response.answer
        )
        await asyncio.to_thread(
            self.db.put_usage,
            UsageRecord(
                request_id=req_id,
                tenant_id=tenant.tenant_id,
                user_id=tenant.user_id,
                model_id=response.metadata.model_answer,
                prompt_tokens=0,
                completion_tokens=0,
                latency_ms=latency_ms,
                cache_hit=True,
                abstained=response.abstained,
                crag_retries=response.metadata.crag_retries,
                abstained_question=sanitized_q if response.abstained else None,
                rewritten_query=rewritten_q if response.abstained else None,
            ),
        )
        self._log_query_telemetry(
            endpoint="query",
            abstained=response.abstained,
            abstention_reason=None,
            crag_retries=response.metadata.crag_retries,
            reranker_used=response.metadata.reranker_used,
            grader_skipped=response.metadata.grader_skipped,
            cache_hit=True,
            latency_ms=latency_ms,
            stage_timings=response.metadata.stage_timings,
        )
        return response

    def _build_query_response(
        self,
        *,
        final_state: RAGState,
        req_id: str,
        sanitized_q: str,
        latency_ms: float,
    ) -> QueryResponse:
        timings = StageTimings(
            rewrite_ms=final_state.get("rewrite_ms", 0.0),
            retrieve_ms=final_state.get("retrieve_ms", 0.0),
            rerank_ms=final_state.get("rerank_ms", 0.0),
            grade_ms=final_state.get("grade_ms", 0.0),
        )
        return QueryResponse(
            answer=final_state["answer"],
            citations=final_state.get("citations", []),
            abstained=final_state.get("abstained", False),
            grounding_score=final_state.get("grounding_score", 1.0),
            metadata=QueryMetadata(
                request_id=req_id,
                model_answer=final_state.get("model_used", self.settings.llm_answer_model),
                model_fast=self.settings.llm_fast_model,
                prompt_version=final_state.get("prompt_version", "grounded_answer@1.0.0"),
                index_alias=self.store.alias_name,
                cache_hit=False,
                crag_retries=final_state.get("attempt", 0),
                reranker_used=final_state.get("reranker_used", False),
                grader_skipped=final_state.get("grader_skipped", False),
                rewritten_query=final_state.get("rewritten_query", sanitized_q),
                latency_ms=latency_ms,
                stage_timings=timings,
                prompt_tokens=final_state.get("prompt_tokens", 0),
                completion_tokens=final_state.get("completion_tokens", 0),
            ),
        )

    async def run(self, req: QueryRequest, tenant: TenantContext) -> QueryResponse:
        start = time.perf_counter()
        req_id = request_id_ctx.get()

        guard_res = await asyncio.to_thread(self.input_guard.validate, req.question)
        sanitized_q = guard_res.sanitized_text
        snapshot_ver = await asyncio.to_thread(self.cache.get_tenant_version, tenant.tenant_id)
        scope = self._cache_scope_kwargs(req, snapshot_ver)
        history = await asyncio.to_thread(self.cache.get_history, tenant.tenant_id, req.session_id)

        # Phase 1: Pre-rewrite cache lookup (when conversation history is empty)
        if req.use_cache and not history:
            cached = await asyncio.to_thread(
                self.cache.get_cached_response,
                tenant,
                sanitized_q,
                req.source_filter,
                **scope,
            )
            if cached:
                return await self._finalize_cache_hit(
                    cached=cached,
                    tenant=tenant,
                    session_id=req.session_id,
                    sanitized_q=sanitized_q,
                    rewritten_q=sanitized_q,
                    req_id=req_id,
                    start=start,
                )

        t_rewrite = time.perf_counter()
        rewritten_q = await self.query_transformer.rewrite(sanitized_q, history, attempt=0)
        initial_rewrite_ms = round((time.perf_counter() - t_rewrite) * 1000, 2)
        can_post_cache = req.use_cache and not is_meta_conversation_query(sanitized_q)
        graph_input: RAGState = {
            "question": req.question,
            "sanitized_question": sanitized_q,
            "rewritten_query": rewritten_q,
            "tenant": tenant,
            "history": history,
            "source_filter": req.source_filter,
            "top_k": req.top_k or self.settings.retrieval_top_k,
            "attempt": 0,
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "rewrite_ms": initial_rewrite_ms,
            "retrieve_ms": 0.0,
            "rerank_ms": 0.0,
            "grade_ms": 0.0,
            "grader_skipped": False,
        }

        if can_post_cache:
            lock_key = build_tenant_cache_key(tenant, rewritten_q, req.source_filter, **scope)
            async with self._singleflight(lock_key):
                # Phase 2: Post-rewrite cache lookup (works across multi-turn sessions)
                cached = await asyncio.to_thread(
                    self.cache.get_cached_response,
                    tenant,
                    rewritten_q,
                    req.source_filter,
                    **scope,
                )
                if cached:
                    return await self._finalize_cache_hit(
                        cached=cached,
                        tenant=tenant,
                        session_id=req.session_id,
                        sanitized_q=sanitized_q,
                        rewritten_q=rewritten_q,
                        req_id=req_id,
                        start=start,
                    )

                final_state: RAGState = await self.graph.ainvoke(graph_input)
                latency_ms = round((time.perf_counter() - start) * 1000, 2)
                response = self._build_query_response(
                    final_state=final_state,
                    req_id=req_id,
                    sanitized_q=sanitized_q,
                    latency_ms=latency_ms,
                )
                ttl = self._select_cache_ttl(
                    abstained=response.abstained,
                    grounding_score=response.grounding_score,
                    reranker_used=response.metadata.reranker_used,
                )
                await self._write_two_phase_cache(
                    tenant=tenant,
                    req=req,
                    sanitized_q=sanitized_q,
                    rewritten_q=rewritten_q,
                    history=history,
                    payload=response.model_dump(),
                    scope=scope,
                    ttl=ttl,
                )
        else:
            final_state = await self.graph.ainvoke(graph_input)
            latency_ms = round((time.perf_counter() - start) * 1000, 2)
            response = self._build_query_response(
                final_state=final_state,
                req_id=req_id,
                sanitized_q=sanitized_q,
                latency_ms=latency_ms,
            )

        await asyncio.to_thread(
            self.cache.append_history,
            tenant.tenant_id,
            req.session_id,
            sanitized_q,
            response.answer,
        )

        # Persist usage & optional abstention audit log to DynamoDB for cost/SLO/corpus-gap tracking
        abstention_reason = final_state.get("abstention_reason")
        await asyncio.to_thread(
            self.db.put_usage,
            UsageRecord(
                request_id=req_id,
                tenant_id=tenant.tenant_id,
                user_id=tenant.user_id,
                model_id=response.metadata.model_answer,
                prompt_tokens=response.metadata.prompt_tokens,
                completion_tokens=response.metadata.completion_tokens,
                latency_ms=response.metadata.latency_ms,
                cache_hit=False,
                abstained=response.abstained,
                crag_retries=response.metadata.crag_retries,
                abstention_reason=abstention_reason if response.abstained else None,
                abstained_question=sanitized_q if response.abstained else None,
                rewritten_query=response.metadata.rewritten_query if response.abstained else None,
            ),
        )
        self._log_query_telemetry(
            endpoint="query",
            abstained=response.abstained,
            abstention_reason=abstention_reason if response.abstained else None,
            crag_retries=response.metadata.crag_retries,
            reranker_used=response.metadata.reranker_used,
            grader_skipped=response.metadata.grader_skipped,
            cache_hit=False,
            latency_ms=response.metadata.latency_ms,
            stage_timings=response.metadata.stage_timings,
        )
        return response

    async def _emit_cached_stream(
        self,
        *,
        cached: dict[str, Any],
        tenant: TenantContext,
        session_id: str | None,
        sanitized_q: str,
        req_id: str,
        start: float,
    ) -> AsyncIterator[str]:
        cached_answer = str(cached.get("answer", ""))
        ttft_ms = round((time.perf_counter() - start) * 1000, 2)
        yield f"data: {json.dumps({'type': 'token', 'content': cached_answer})}\n\n"
        latency_ms = round((time.perf_counter() - start) * 1000, 2)
        cached_abstained = bool(cached.get("abstained", False))
        cached_meta = cached.get("metadata", {})
        cached_retries = int(cached_meta.get("crag_retries", 0))
        cached_rewritten = str(cached_meta.get("rewritten_query", sanitized_q))
        await asyncio.to_thread(
            self.cache.append_history, tenant.tenant_id, session_id, sanitized_q, cached_answer
        )
        await asyncio.to_thread(
            self.db.put_usage,
            UsageRecord(
                request_id=req_id,
                tenant_id=tenant.tenant_id,
                user_id=tenant.user_id,
                model_id=str(
                    cached_meta.get("model_answer", self.settings.llm_answer_model)
                ),
                prompt_tokens=0,
                completion_tokens=0,
                latency_ms=latency_ms,
                cache_hit=True,
                abstained=cached_abstained,
                crag_retries=cached_retries,
                abstained_question=sanitized_q if cached_abstained else None,
                rewritten_query=cached_rewritten if cached_abstained else None,
            ),
        )
        self._log_query_telemetry(
            endpoint="stream",
            abstained=cached_abstained,
            abstention_reason=None,
            crag_retries=cached_retries,
            reranker_used=bool(cached_meta.get("reranker_used", False)),
            grader_skipped=bool(cached_meta.get("grader_skipped", False)),
            cache_hit=True,
            latency_ms=latency_ms,
            stage_timings=StageTimings(ttft_ms=ttft_ms),
        )
        done_payload = {
            "type": "done",
            "citations": cached.get("citations", []),
            "abstained": cached_abstained,
            "grounding_score": float(cached.get("grounding_score", 1.0)),
            "cache_hit": True,
            "ttft_ms": ttft_ms,
        }
        yield f"data: {json.dumps(done_payload)}\n\n"

    async def stream(self, req: QueryRequest, tenant: TenantContext) -> AsyncIterator[str]:
        """Server-Sent Events (SSE) token streaming endpoint sharing the Two-Phase cache."""
        start = time.perf_counter()
        req_id = request_id_ctx.get()

        guard_res = await asyncio.to_thread(self.input_guard.validate, req.question)
        sanitized_q = guard_res.sanitized_text
        snapshot_ver = await asyncio.to_thread(self.cache.get_tenant_version, tenant.tenant_id)
        scope = self._cache_scope_kwargs(req, snapshot_ver)
        history = await asyncio.to_thread(self.cache.get_history, tenant.tenant_id, req.session_id)

        # Phase 1: Pre-rewrite cache lookup
        if req.use_cache and not history:
            cached = await asyncio.to_thread(
                self.cache.get_cached_response,
                tenant,
                sanitized_q,
                req.source_filter,
                **scope,
            )
            if cached:
                async for event in self._emit_cached_stream(
                    cached=cached,
                    tenant=tenant,
                    session_id=req.session_id,
                    sanitized_q=sanitized_q,
                    req_id=req_id,
                    start=start,
                ):
                    yield event
                return

        t_rewrite = time.perf_counter()
        rewritten_q = await self.query_transformer.rewrite(sanitized_q, history, attempt=0)
        initial_rewrite_ms = round((time.perf_counter() - t_rewrite) * 1000, 2)
        can_post_cache = req.use_cache and not is_meta_conversation_query(sanitized_q)

        # Phase 2: Post-rewrite cache lookup
        if can_post_cache:
            cached = await asyncio.to_thread(
                self.cache.get_cached_response,
                tenant,
                rewritten_q,
                req.source_filter,
                **scope,
            )
            if cached:
                async for event in self._emit_cached_stream(
                    cached=cached,
                    tenant=tenant,
                    session_id=req.session_id,
                    sanitized_q=sanitized_q,
                    req_id=req_id,
                    start=start,
                ):
                    yield event
                return

        lock_key = build_tenant_cache_key(tenant, rewritten_q, req.source_filter, **scope)
        async with self._singleflight(lock_key):
            if can_post_cache:
                cached = await asyncio.to_thread(
                    self.cache.get_cached_response,
                    tenant,
                    rewritten_q,
                    req.source_filter,
                    **scope,
                )
                if cached:
                    async for event in self._emit_cached_stream(
                        cached=cached,
                        tenant=tenant,
                        session_id=req.session_id,
                        sanitized_q=sanitized_q,
                        req_id=req_id,
                        start=start,
                    ):
                        yield event
                    return

            retrieval_state: RAGState = await self.retrieval_graph.ainvoke(
                {
                    "question": req.question,
                    "sanitized_question": sanitized_q,
                    "rewritten_query": rewritten_q,
                    "tenant": tenant,
                    "history": history,
                    "source_filter": req.source_filter,
                    "top_k": req.top_k or self.settings.retrieval_top_k,
                    "attempt": 0,
                    "prompt_tokens": 0,
                    "completion_tokens": 0,
                    "rewrite_ms": initial_rewrite_ms,
                    "retrieve_ms": 0.0,
                    "rerank_ms": 0.0,
                    "grade_ms": 0.0,
                    "grader_skipped": False,
                }
            )
            chunks = retrieval_state.get("retrieved_chunks", [])
            tpl = self.prompts.get("grounded_answer")
            final_rewritten_q = retrieval_state.get("rewritten_query", rewritten_q)
            crag_retries = retrieval_state.get("attempt", 0)
            reranker_used = retrieval_state.get("reranker_used", False)
            grader_skipped = retrieval_state.get("grader_skipped", False)

            if not chunks or not retrieval_state.get("docs_relevant", False):
                abstention_msg = (
                    "I do not have enough information in the provided documents to answer that."
                )
                abstention_reason: Literal["no_chunks", "grade_failed", "output_guard"] = (
                    "no_chunks" if not chunks else "grade_failed"
                )
                ttft_ms = round((time.perf_counter() - start) * 1000, 2)
                yield f"data: {json.dumps({'type': 'token', 'content': abstention_msg})}\n\n"
                latency_ms = round((time.perf_counter() - start) * 1000, 2)
                est_prompt = retrieval_state.get("prompt_tokens", 0)
                est_comp = retrieval_state.get("completion_tokens", 0)
                stage_timings = StageTimings(
                    rewrite_ms=retrieval_state.get("rewrite_ms", initial_rewrite_ms),
                    retrieve_ms=retrieval_state.get("retrieve_ms", 0.0),
                    rerank_ms=retrieval_state.get("rerank_ms", 0.0),
                    grade_ms=retrieval_state.get("grade_ms", 0.0),
                    ttft_ms=ttft_ms,
                )
                if can_post_cache:
                    abstained_resp = QueryResponse(
                        answer=abstention_msg,
                        citations=[],
                        abstained=True,
                        grounding_score=1.0,
                        metadata=QueryMetadata(
                            request_id=req_id,
                            model_answer=self.settings.llm_answer_model,
                            model_fast=self.settings.llm_fast_model,
                            prompt_version=tpl.version_tag,
                            index_alias=self.store.alias_name,
                            cache_hit=False,
                            crag_retries=crag_retries,
                            reranker_used=reranker_used,
                            grader_skipped=grader_skipped,
                            rewritten_query=final_rewritten_q,
                            latency_ms=latency_ms,
                            stage_timings=stage_timings,
                            prompt_tokens=est_prompt,
                            completion_tokens=est_comp,
                        ),
                    )
                    await self._write_two_phase_cache(
                        tenant=tenant,
                        req=req,
                        sanitized_q=sanitized_q,
                        rewritten_q=rewritten_q,
                        history=history,
                        payload=abstained_resp.model_dump(),
                        scope=scope,
                        ttl=self.settings.cache_abstention_ttl_seconds,
                    )
                await asyncio.to_thread(
                    self.cache.append_history,
                    tenant.tenant_id,
                    req.session_id,
                    sanitized_q,
                    abstention_msg,
                )
                await asyncio.to_thread(
                    self.db.put_usage,
                    UsageRecord(
                        request_id=req_id,
                        tenant_id=tenant.tenant_id,
                        user_id=tenant.user_id,
                        model_id=self.settings.llm_answer_model,
                        prompt_tokens=est_prompt,
                        completion_tokens=est_comp,
                        latency_ms=latency_ms,
                        cache_hit=False,
                        abstained=True,
                        crag_retries=crag_retries,
                        abstention_reason=abstention_reason,
                        abstained_question=sanitized_q,
                        rewritten_query=final_rewritten_q,
                    ),
                )
                self._log_query_telemetry(
                    endpoint="stream",
                    abstained=True,
                    abstention_reason=abstention_reason,
                    crag_retries=crag_retries,
                    reranker_used=reranker_used,
                    grader_skipped=grader_skipped,
                    cache_hit=False,
                    latency_ms=latency_ms,
                    stage_timings=stage_timings,
                )
                yield (
                    f"data: {json.dumps({'type': 'done', 'citations': [], 'abstained': True, 'grounding_score': 1.0, 'cache_hit': False, 'ttft_ms': ttft_ms})}\n\n"
                )
                return

            rendered_user = tpl.render_user(context=_format_context(chunks), question=sanitized_q)
            full_tokens: list[str] = []
            stream_ttft_ms: float | None = None
            async for token in self.gateway.stream_chat_completion(
                system_prompt=tpl.system,
                user_prompt=rendered_user,
                model=self.settings.llm_answer_model,
            ):
                if stream_ttft_ms is None:
                    stream_ttft_ms = round((time.perf_counter() - start) * 1000, 2)
                full_tokens.append(token)
                yield f"data: {json.dumps({'type': 'token', 'content': token})}\n\n"

            full_answer = "".join(full_tokens).strip()
            checked = self.output_guard.verify(full_answer, chunks)
            citations_models = [] if checked.abstained else self._build_citations(chunks)
            citations_dicts = [c.model_dump() for c in citations_models]
            latency_ms = round((time.perf_counter() - start) * 1000, 2)
            if stream_ttft_ms is None:
                stream_ttft_ms = latency_ms
            est_prompt_tokens = retrieval_state.get("prompt_tokens", 0) + len(rendered_user.split())
            est_completion_tokens = retrieval_state.get("completion_tokens", 0) + len(
                checked.answer.split()
            )
            stage_timings = StageTimings(
                rewrite_ms=retrieval_state.get("rewrite_ms", initial_rewrite_ms),
                retrieve_ms=retrieval_state.get("retrieve_ms", 0.0),
                rerank_ms=retrieval_state.get("rerank_ms", 0.0),
                grade_ms=retrieval_state.get("grade_ms", 0.0),
                ttft_ms=stream_ttft_ms,
            )
            stream_abstention_reason: Literal["no_chunks", "grade_failed", "output_guard"] | None = (
                "output_guard" if checked.abstained else None
            )

            if can_post_cache:
                ttl = self._select_cache_ttl(
                    abstained=checked.abstained,
                    grounding_score=checked.grounding_score,
                    reranker_used=reranker_used,
                )
                cached_response = QueryResponse(
                    answer=checked.answer,
                    citations=citations_models,
                    abstained=checked.abstained,
                    grounding_score=checked.grounding_score,
                    metadata=QueryMetadata(
                        request_id=req_id,
                        model_answer=self.settings.llm_answer_model,
                        model_fast=self.settings.llm_fast_model,
                        prompt_version=tpl.version_tag,
                        index_alias=self.store.alias_name,
                        cache_hit=False,
                        crag_retries=crag_retries,
                        reranker_used=reranker_used,
                        grader_skipped=grader_skipped,
                        rewritten_query=final_rewritten_q,
                        latency_ms=latency_ms,
                        stage_timings=stage_timings,
                        prompt_tokens=est_prompt_tokens,
                        completion_tokens=est_completion_tokens,
                    ),
                )
                await self._write_two_phase_cache(
                    tenant=tenant,
                    req=req,
                    sanitized_q=sanitized_q,
                    rewritten_q=rewritten_q,
                    history=history,
                    payload=cached_response.model_dump(),
                    scope=scope,
                    ttl=ttl,
                )

            await asyncio.to_thread(
                self.cache.append_history,
                tenant.tenant_id,
                req.session_id,
                sanitized_q,
                checked.answer,
            )
            await asyncio.to_thread(
                self.db.put_usage,
                UsageRecord(
                    request_id=req_id,
                    tenant_id=tenant.tenant_id,
                    user_id=tenant.user_id,
                    model_id=self.settings.llm_answer_model,
                    prompt_tokens=est_prompt_tokens,
                    completion_tokens=est_completion_tokens,
                    latency_ms=latency_ms,
                    cache_hit=False,
                    abstained=checked.abstained,
                    crag_retries=crag_retries,
                    abstention_reason=stream_abstention_reason,
                    abstained_question=sanitized_q if checked.abstained else None,
                    rewritten_query=final_rewritten_q if checked.abstained else None,
                ),
            )
            self._log_query_telemetry(
                endpoint="stream",
                abstained=checked.abstained,
                abstention_reason=stream_abstention_reason,
                crag_retries=crag_retries,
                reranker_used=reranker_used,
                grader_skipped=grader_skipped,
                cache_hit=False,
                latency_ms=latency_ms,
                stage_timings=stage_timings,
            )
            done_payload = {
                "type": "done",
                "citations": citations_dicts,
                "abstained": checked.abstained,
                "grounding_score": checked.grounding_score,
                "cache_hit": False,
                "ttft_ms": stream_ttft_ms,
            }
            yield f"data: {json.dumps(done_payload)}\n\n"
