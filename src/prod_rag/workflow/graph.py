"""LangGraph Corrective RAG (CRAG) workflow orchestrating rewrite -> hybrid retrieve -> rerank -> grade -> generate."""

from __future__ import annotations

import json
import time
from collections.abc import AsyncIterator
from typing import Any, TypedDict

from langgraph.graph import END, START, StateGraph

from prod_rag.cache.redis_cache import RedisStateStore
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
    docs_relevant: bool
    answer: str
    abstained: bool
    grounding_score: float
    citations: list[Citation]
    model_used: str
    prompt_version: str
    prompt_tokens: int
    completion_tokens: int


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
        self.graph = self._build_graph()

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
        rewritten = await self.query_transformer.rewrite(
            state["sanitized_question"],
            state.get("history", []),
            attempt=attempt,
        )
        return {"rewritten_query": rewritten}

    async def _node_retrieve_and_rerank(self, state: RAGState) -> dict[str, Any]:
        query = state["rewritten_query"]
        dense_vec, sparse_vec = await self.embedder.embed_query(query)
        candidates = self.store.hybrid_search(
            dense_vector=dense_vec,
            sparse_vector=sparse_vec,
            tenant=state["tenant"],
            top_k=state.get("top_k", self.settings.retrieval_top_k),
            source_filter=state.get("source_filter"),
        )
        reranked, reranker_used = await self.reranker.rerank(
            query=query,
            chunks=candidates,
            top_n=self.settings.rerank_top_n,
        )
        return {"retrieved_chunks": reranked, "reranker_used": reranker_used}

    async def _node_grade(self, state: RAGState) -> dict[str, Any]:
        chunks = state.get("retrieved_chunks", [])
        attempt = state.get("attempt", 0)
        if not chunks:
            return {"docs_relevant": False, "attempt": attempt + 1}

        tpl = self.prompts.get("doc_grader")
        context = _format_context(chunks[:3])
        res = await self.gateway.chat_completion(
            system_prompt=tpl.system,
            user_prompt=tpl.render_user(question=state["rewritten_query"], context=context),
            model=self.settings.llm_fast_model,
            temperature=0.0,
            max_tokens=150,
        )
        relevant = True
        try:
            parsed = json.loads(res.content)
            relevant = bool(parsed.get("relevant", True))
        except Exception:
            relevant = "false" not in res.content.lower()

        return {
            "docs_relevant": relevant,
            "attempt": attempt + (0 if relevant else 1),
            "prompt_tokens": state.get("prompt_tokens", 0) + res.prompt_tokens,
            "completion_tokens": state.get("completion_tokens", 0) + res.completion_tokens,
        }

    def _route_after_grade(self, state: RAGState) -> str:
        if state.get("docs_relevant", False):
            return "generate"
        if state.get("attempt", 0) <= self.settings.max_crag_retries:
            return "retry"
        return "generate"

    async def _node_generate(self, state: RAGState) -> dict[str, Any]:
        chunks = state.get("retrieved_chunks", [])
        tpl = self.prompts.get("grounded_answer")

        if not chunks or not state.get("docs_relevant", False):
            return {
                "answer": "I do not have enough information in the provided documents to answer that.",
                "abstained": True,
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
        citations = [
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
        return {
            "answer": checked.answer,
            "abstained": checked.abstained,
            "grounding_score": checked.grounding_score,
            "citations": [] if checked.abstained else citations,
            "model_used": res.model,
            "prompt_version": tpl.version_tag,
            "prompt_tokens": state.get("prompt_tokens", 0) + res.prompt_tokens,
            "completion_tokens": state.get("completion_tokens", 0) + res.completion_tokens,
        }

    async def run(self, req: QueryRequest, tenant: TenantContext) -> QueryResponse:
        start = time.perf_counter()
        req_id = request_id_ctx.get()

        guard_res = self.input_guard.validate(req.question)
        sanitized_q = guard_res.sanitized_text

        # Tenant-and-role-scoped cache lookup (only for standalone/non-session or repeated queries)
        if req.use_cache and not req.session_id:
            cached = self.cache.get_cached_response(tenant, sanitized_q, req.source_filter)
            if cached:
                cached["metadata"]["cache_hit"] = True
                cached["metadata"]["request_id"] = req_id
                cached["metadata"]["latency_ms"] = round((time.perf_counter() - start) * 1000, 2)
                return QueryResponse(**cached)

        history = self.cache.get_history(tenant.tenant_id, req.session_id)
        final_state: RAGState = await self.graph.ainvoke(
            {
                "question": req.question,
                "sanitized_question": sanitized_q,
                "tenant": tenant,
                "history": history,
                "source_filter": req.source_filter,
                "top_k": req.top_k or self.settings.retrieval_top_k,
                "attempt": 0,
                "prompt_tokens": 0,
                "completion_tokens": 0,
            }
        )

        latency_ms = round((time.perf_counter() - start) * 1000, 2)
        response = QueryResponse(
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
                rewritten_query=final_state.get("rewritten_query", sanitized_q),
                latency_ms=latency_ms,
                prompt_tokens=final_state.get("prompt_tokens", 0),
                completion_tokens=final_state.get("completion_tokens", 0),
            ),
        )

        if req.use_cache and not req.session_id and not response.abstained:
            self.cache.set_cached_response(
                tenant, sanitized_q, response.model_dump(), req.source_filter
            )
        self.cache.append_history(tenant.tenant_id, req.session_id, sanitized_q, response.answer)

        # Persist usage log to DynamoDB for cost/SLO tracking
        self.db.put_usage(
            UsageRecord(
                request_id=req_id,
                tenant_id=tenant.tenant_id,
                user_id=tenant.user_id,
                model_id=response.metadata.model_answer,
                prompt_tokens=response.metadata.prompt_tokens,
                completion_tokens=response.metadata.completion_tokens,
                latency_ms=latency_ms,
                cache_hit=False,
            )
        )
        return response

    async def stream(self, req: QueryRequest, tenant: TenantContext) -> AsyncIterator[str]:
        """Server-Sent Events (SSE) token streaming endpoint."""
        guard_res = self.input_guard.validate(req.question)
        sanitized_q = guard_res.sanitized_text
        history = self.cache.get_history(tenant.tenant_id, req.session_id)
        rewritten = await self.query_transformer.rewrite(sanitized_q, history)
        dense_vec, sparse_vec = await self.embedder.embed_query(rewritten)
        candidates = self.store.hybrid_search(
            dense_vector=dense_vec,
            sparse_vector=sparse_vec,
            tenant=tenant,
            top_k=req.top_k or self.settings.retrieval_top_k,
            source_filter=req.source_filter,
        )
        chunks, _ = await self.reranker.rerank(
            rewritten, candidates, top_n=self.settings.rerank_top_n
        )
        if not chunks:
            yield f"data: {json.dumps({'type': 'token', 'content': 'I do not have enough information in the provided documents to answer that.'})}\n\n"
            yield f"data: {json.dumps({'type': 'done', 'citations': []})}\n\n"
            return

        tpl = self.prompts.get("grounded_answer")
        full_tokens: list[str] = []
        async for token in self.gateway.stream_chat_completion(
            system_prompt=tpl.system,
            user_prompt=tpl.render_user(context=_format_context(chunks), question=sanitized_q),
            model=self.settings.llm_answer_model,
        ):
            full_tokens.append(token)
            yield f"data: {json.dumps({'type': 'token', 'content': token})}\n\n"

        citations = [
            {
                "index": idx,
                "doc_id": c.doc_id,
                "source": c.source,
                "score": c.rerank_score if c.rerank_score is not None else c.score,
            }
            for idx, c in enumerate(chunks, start=1)
        ]
        self.cache.append_history(
            tenant.tenant_id, req.session_id, sanitized_q, "".join(full_tokens)
        )
        yield f"data: {json.dumps({'type': 'done', 'citations': citations})}\n\n"
