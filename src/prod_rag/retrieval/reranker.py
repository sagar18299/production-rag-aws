"""Cross-Encoder Reranker (Bedrock Cohere Rerank via LiteLLM) with timeout & circuit breaker."""

from __future__ import annotations

from prod_rag.config import Settings
from prod_rag.gateway.llm_client import CircuitBreaker, LLMGatewayClient
from prod_rag.logging_config import get_logger
from prod_rag.models.schemas import RetrievedChunk

logger = get_logger(__name__)


class CrossEncoderReranker:
    """Reranks top-K hybrid candidates with graceful degradation back to RRF scores."""

    def __init__(self, settings: Settings, gateway: LLMGatewayClient) -> None:
        self.settings = settings
        self.gateway = gateway
        self.breaker = CircuitBreaker(failure_threshold=3, cooldown_seconds=30.0)

    async def rerank(
        self,
        query: str,
        chunks: list[RetrievedChunk],
        top_n: int | None = None,
    ) -> tuple[list[RetrievedChunk], bool]:
        """Return `(reranked_chunks, reranker_used)`."""
        limit = top_n or self.settings.rerank_top_n
        if not chunks:
            return [], False
        if len(chunks) <= 1:
            return chunks[:limit], False

        if self.breaker.is_open:
            logger.warning("Reranker circuit breaker open; gracefully degrading to RRF order.")
            return chunks[:limit], False

        try:
            texts = [c.parent_text for c in chunks]
            ranked_pairs = await self.gateway.rerank(
                query=query,
                documents=texts,
                top_n=limit,
                timeout=self.settings.rerank_timeout_seconds,
            )
            self.breaker.record_success()
            reranked: list[RetrievedChunk] = []
            for idx, score in ranked_pairs:
                if 0 <= idx < len(chunks):
                    item = chunks[idx].model_copy(update={"rerank_score": round(score, 4)})
                    reranked.append(item)
            return reranked or chunks[:limit], True
        except Exception as exc:
            self.breaker.record_failure()
            logger.warning(
                "Reranker failed or timed out; falling back to RRF ranking",
                extra={"extra_fields": {"error": str(exc)}},
            )
            return chunks[:limit], False
