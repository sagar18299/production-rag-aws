"""Unified LLM Gateway client talking to LiteLLM Proxy (AWS Bedrock + Groq fallback).

Supports two modes:
- `gateway`: Calls the OpenAI-compatible LiteLLM Proxy (`/v1/chat/completions`, `/v1/embeddings`, `/v1/rerank`).
- `offline`: Deterministic local implementation for zero-key development, unit tests, and CI.
"""

from __future__ import annotations

import asyncio
import hashlib
import math
import random
import re
import time
from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import Any

import httpx
from openai import AsyncOpenAI, RateLimitError

from prod_rag.config import Settings
from prod_rag.exceptions import UpstreamGatewayError
from prod_rag.logging_config import get_logger

logger = get_logger(__name__)

_TOKEN_RE = re.compile(r"[a-zA-Z0-9_]+")


@dataclass
class LLMResult:
    content: str
    model: str
    prompt_tokens: int = 0
    completion_tokens: int = 0


class CircuitBreaker:
    """Simple failure-count circuit breaker for protecting external gateway/reranker calls."""

    def __init__(self, failure_threshold: int = 3, cooldown_seconds: float = 30.0) -> None:
        self.failure_threshold = failure_threshold
        self.cooldown_seconds = cooldown_seconds
        self._failures = 0
        self._opened_at: float | None = None

    @property
    def is_open(self) -> bool:
        if self._opened_at is None:
            return False
        if (time.monotonic() - self._opened_at) >= self.cooldown_seconds:
            self._opened_at = None
            self._failures = 0
            return False
        return True

    def record_success(self) -> None:
        self._failures = 0
        self._opened_at = None

    def record_failure(self) -> None:
        self._failures += 1
        if self._failures >= self.failure_threshold:
            self._opened_at = time.monotonic()


def deterministic_dense_embedding(text: str, dim: int = 384) -> list[float]:
    """Generate a normalized hashed bag-of-n-grams embedding for offline dev & CI tests."""
    vec = [0.0] * dim
    tokens = [t.lower() for t in _TOKEN_RE.findall(text)]
    if not tokens:
        return vec
    features = list(tokens) + [f"{tokens[i]}_{tokens[i + 1]}" for i in range(len(tokens) - 1)]
    for feat in features:
        digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
        val = int.from_bytes(digest, "big")
        idx = val % dim
        sign = 1.0 if (val & 1) == 0 else -1.0
        vec[idx] += sign
    norm = math.sqrt(sum(v * v for v in vec)) or 1.0
    return [v / norm for v in vec]


class LLMGatewayClient:
    """Async client for LiteLLM Proxy with retries, circuit breaker, and offline fallback."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.mode = settings.llm_gateway_mode
        self.circuit_breaker = CircuitBreaker()
        self._client: AsyncOpenAI | None = None
        self._http_client: httpx.AsyncClient | None = None
        if self.mode == "gateway":
            self._client = AsyncOpenAI(
                base_url=settings.llm_gateway_base_url,
                api_key=settings.llm_gateway_api_key,
                timeout=settings.llm_timeout_seconds,
                max_retries=settings.llm_max_retries,
            )
            self._http_client = httpx.AsyncClient(timeout=settings.llm_timeout_seconds)

    async def aclose(self) -> None:
        """Close underlying async HTTP clients."""
        if self._http_client is not None:
            await self._http_client.aclose()
        if self._client is not None:
            await self._client.close()

    async def chat_completion(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        model: str | None = None,
        temperature: float = 0.1,
        max_tokens: int = 1024,
    ) -> LLMResult:
        target_model = model or self.settings.llm_answer_model

        if self.mode == "offline" or self._client is None:
            return self._offline_completion(system_prompt, user_prompt, target_model)

        if self.circuit_breaker.is_open:
            raise UpstreamGatewayError("LLM Gateway circuit breaker is open; try again shortly.")

        try:
            response = await self._client.chat.completions.create(
                model=target_model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=temperature,
                max_tokens=max_tokens,
            )
            self.circuit_breaker.record_success()
            content = response.choices[0].message.content or ""
            usage = response.usage
            return LLMResult(
                content=content.strip(),
                model=response.model or target_model,
                prompt_tokens=usage.prompt_tokens if usage else 0,
                completion_tokens=usage.completion_tokens if usage else 0,
            )
        except Exception as exc:
            self.circuit_breaker.record_failure()
            logger.error(
                "LLM gateway chat call failed", extra={"extra_fields": {"error": str(exc)}}
            )
            raise UpstreamGatewayError(f"LLM Gateway call failed: {exc}") from exc

    async def stream_chat_completion(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        model: str | None = None,
        temperature: float = 0.1,
        max_tokens: int = 1024,
    ) -> AsyncIterator[str]:
        target_model = model or self.settings.llm_answer_model

        if self.mode == "offline" or self._client is None:
            result = self._offline_completion(system_prompt, user_prompt, target_model)
            for token in result.content.split(" "):
                yield token + " "
            return

        if self.circuit_breaker.is_open:
            raise UpstreamGatewayError("LLM Gateway circuit breaker is open; try again shortly.")

        try:
            stream = await self._client.chat.completions.create(
                model=target_model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=temperature,
                max_tokens=max_tokens,
                stream=True,
            )
            async for event in stream:
                delta = event.choices[0].delta.content if event.choices else None
                if delta:
                    yield delta
            self.circuit_breaker.record_success()
        except Exception as exc:
            self.circuit_breaker.record_failure()
            logger.error(
                "LLM gateway streaming call failed",
                extra={"extra_fields": {"error": str(exc)}},
            )
            raise UpstreamGatewayError(f"LLM Gateway streaming call failed: {exc}") from exc

    async def embed_texts(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        if self.mode == "offline" or self._client is None:
            return [deterministic_dense_embedding(t, self.settings.embedding_dim) for t in texts]

        if self.circuit_breaker.is_open:
            raise UpstreamGatewayError("LLM Gateway circuit breaker is open; try again shortly.")

        client = self._client
        batch_size = max(self.settings.embedding_batch_size, 1)
        batches = [texts[i : i + batch_size] for i in range(0, len(texts), batch_size)]
        semaphore = asyncio.Semaphore(max(self.settings.embedding_max_concurrency, 1))
        max_rate_limit_retries = max(self.settings.embedding_rate_limit_max_retries, 0)
        base_delay = max(self.settings.embedding_rate_limit_base_delay, 0.0)
        batch_delay = max(self.settings.embedding_batch_delay_seconds, 0.0)

        async def _embed_batch(batch: list[str]) -> list[list[float]]:
            async with semaphore:
                for attempt in range(max_rate_limit_retries + 1):
                    try:
                        response = await client.embeddings.create(
                            model=self.settings.llm_embed_model,
                            input=batch,
                        )
                        if batch_delay > 0 and len(batches) > 1:
                            await asyncio.sleep(batch_delay)
                        return [item.embedding for item in response.data]
                    except Exception as exc:
                        if not self._is_rate_limit_error(exc) or attempt >= max_rate_limit_retries:
                            raise
                        sleep_seconds = self._compute_rate_limit_backoff(exc, attempt, base_delay)
                        logger.warning(
                            "LLM gateway embedding batch rate-limited (429); retrying after backoff",
                            extra={
                                "extra_fields": {
                                    "attempt": attempt + 1,
                                    "max_retries": max_rate_limit_retries,
                                    "sleep_seconds": round(sleep_seconds, 3),
                                    "batch_size": len(batch),
                                }
                            },
                        )
                        await asyncio.sleep(sleep_seconds)
                raise RuntimeError("Unreachable embedding retry loop exit")

        try:
            if len(batches) == 1:
                embeddings = await _embed_batch(batches[0])
            else:
                batch_results = await asyncio.gather(*(_embed_batch(b) for b in batches))
                embeddings = [vec for group in batch_results for vec in group]
            self.circuit_breaker.record_success()
            return embeddings
        except Exception as exc:
            self.circuit_breaker.record_failure()
            logger.error(
                "LLM gateway embedding call failed",
                extra={"extra_fields": {"error": str(exc)}},
            )
            raise UpstreamGatewayError(f"LLM Gateway embedding call failed: {exc}") from exc

    @staticmethod
    def _is_rate_limit_error(exc: Exception) -> bool:
        return isinstance(exc, RateLimitError) or getattr(exc, "status_code", None) == 429

    @staticmethod
    def _compute_rate_limit_backoff(exc: Exception, attempt: int, base_delay: float) -> float:
        retry_after: float | None = None
        response = getattr(exc, "response", None)
        if response is not None:
            raw_header = response.headers.get("retry-after")
            if raw_header is not None:
                try:
                    retry_after = max(float(raw_header), 0.0)
                except ValueError:
                    retry_after = None
        exp_delay = float(min(base_delay * (2**attempt), 30.0))
        jitter = random.uniform(0.0, exp_delay * 0.25) if exp_delay > 0 else 0.0
        computed = float(exp_delay + jitter)
        return float(max(retry_after, computed)) if retry_after is not None else computed

    async def rerank(
        self,
        query: str,
        documents: list[str],
        top_n: int,
        timeout: float,
    ) -> list[tuple[int, float]]:
        """Call LiteLLM `/rerank` (Bedrock Cohere Rerank 3.5) and return `(index, score)` pairs."""
        if self.mode == "offline":
            return self._offline_rerank(query, documents, top_n)

        base = self.settings.llm_gateway_base_url.rstrip("/")
        if base.endswith("/v1"):
            base = base[:-3]
        url = f"{base}/rerank"
        headers = {
            "Authorization": f"Bearer {self.settings.llm_gateway_api_key}",
            "Content-Type": "application/json",
        }
        payload = {
            "model": self.settings.llm_rerank_model,
            "query": query,
            "documents": documents,
            "top_n": min(top_n, len(documents)),
        }
        if self._http_client is not None:
            resp = await self._http_client.post(url, json=payload, headers=headers, timeout=timeout)
        else:
            async with httpx.AsyncClient(timeout=timeout) as client:
                resp = await client.post(url, json=payload, headers=headers)
        resp.raise_for_status()
        data: dict[str, Any] = resp.json()
        results = data.get("results", [])
        return [(int(item["index"]), float(item["relevance_score"])) for item in results]

    async def health_check(self) -> bool:
        if self.mode == "offline":
            return True
        base = self.settings.llm_gateway_base_url.rstrip("/")
        if base.endswith("/v1"):
            base = base[:-3]
        try:
            if self._http_client is not None:
                resp = await self._http_client.get(f"{base}/health/liveliness", timeout=2.0)
            else:
                async with httpx.AsyncClient(timeout=2.0) as client:
                    resp = await client.get(f"{base}/health/liveliness")
            return resp.status_code < 500
        except Exception:
            return False

    # --- Deterministic offline helpers for CI & zero-key local learning ---

    @staticmethod
    def _offline_rerank(query: str, documents: list[str], top_n: int) -> list[tuple[int, float]]:
        q_terms = set(t.lower() for t in _TOKEN_RE.findall(query) if len(t) > 2)
        scored: list[tuple[int, float]] = []
        for idx, doc in enumerate(documents):
            d_terms = set(t.lower() for t in _TOKEN_RE.findall(doc) if len(t) > 2)
            overlap = len(q_terms & d_terms)
            score = overlap / max(len(q_terms), 1)
            scored.append((idx, round(score, 4)))
        scored.sort(key=lambda x: x[1], reverse=True)
        return scored[:top_n]

    @staticmethod
    def _offline_completion(system_prompt: str, user_prompt: str, model: str) -> LLMResult:
        sys_lower = system_prompt.lower()
        if "relevance grader" in sys_lower:
            # Extract question and context for overlap check
            parts = user_prompt.split("Retrieved Context:")
            q_part = parts[0] if parts else user_prompt
            c_part = parts[1] if len(parts) > 1 else ""
            q_terms = {t.lower() for t in _TOKEN_RE.findall(q_part) if len(t) > 3}
            c_terms = {t.lower() for t in _TOKEN_RE.findall(c_part) if len(t) > 3}
            relevant = len(q_terms & c_terms) >= 1 and bool(c_part.strip())
            body = (
                '{"relevant": true, "reason": "Retrieved excerpts match query terms."}'
                if relevant
                else '{"relevant": false, "reason": "No matching terms found in excerpts."}'
            )
            return LLMResult(
                content=body, model=f"offline/{model}", prompt_tokens=40, completion_tokens=15
            )

        if "search query optimizer" in sys_lower:
            marker = "Latest user question:"
            if marker in user_prompt:
                tail = user_prompt.split(marker, 1)[1]
                question = tail.split("Standalone search query:", 1)[0].strip()
            else:
                question = user_prompt.strip()
            return LLMResult(
                content=question, model=f"offline/{model}", prompt_tokens=30, completion_tokens=12
            )

        # Grounded extractive answer synthesis with citations
        sources_match = re.findall(
            r"\[(\d+)\]\s*\([^)]+\):\s*(.+?)(?=\n\[\d+\]|\n\nQuestion:|\Z)", user_prompt, re.S
        )
        q_match = re.search(r"Question:\s*(.+?)\n\nGrounded Answer", user_prompt, re.S)
        question = q_match.group(1).strip() if q_match else ""
        q_terms = {t.lower() for t in _TOKEN_RE.findall(question) if len(t) > 2}

        if not sources_match:
            return LLMResult(
                content="I do not have enough information in the provided documents to answer that.",
                model=f"offline/{model}",
                prompt_tokens=50,
                completion_tokens=16,
            )

        best_sentences: list[tuple[float, str, str]] = []
        for idx_str, text in sources_match:
            for sent in re.split(r"(?<=[.!?])\s+", text.strip()):
                s_clean = sent.strip()
                if not s_clean:
                    continue
                s_terms = {t.lower() for t in _TOKEN_RE.findall(s_clean) if len(t) > 2}
                overlap = len(q_terms & s_terms)
                if overlap > 0:
                    best_sentences.append((overlap / max(len(q_terms), 1), idx_str, s_clean))

        if not best_sentences:
            return LLMResult(
                content="I do not have enough information in the provided documents to answer that.",
                model=f"offline/{model}",
                prompt_tokens=60,
                completion_tokens=16,
            )

        best_sentences.sort(key=lambda x: x[0], reverse=True)
        chosen = best_sentences[:3]
        answer = " ".join(f"{sent} [{idx}]" for _, idx, sent in chosen)
        return LLMResult(
            content=answer,
            model=f"offline/{model}",
            prompt_tokens=len(user_prompt.split()),
            completion_tokens=len(answer.split()),
        )
