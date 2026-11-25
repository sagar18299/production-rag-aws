"""Tenant-scoped Redis / AWS ElastiCache store for query caching, chat history, and rate limiting.

Automatically falls back to an in-memory implementation when `REDIS_URL` is not configured.
"""

from __future__ import annotations

import hashlib
import json
import random
import re
import time
from collections import defaultdict, deque
from typing import Any

import redis

from prod_rag.config import Settings
from prod_rag.logging_config import get_logger
from prod_rag.models.schemas import TenantContext

logger = get_logger(__name__)

_TRAILING_PUNCT_RE = re.compile(r"[\s?!.,;:]+$")


def normalize_cache_query(question: str) -> str:
    """Normalize case, whitespace, and trailing punctuation for consistent cache keys."""
    collapsed = " ".join(question.lower().split())
    return _TRAILING_PUNCT_RE.sub("", collapsed).strip()


def build_tenant_cache_key(
    tenant: TenantContext,
    question: str,
    source_filter: str | None = None,
    namespace_version: int = 0,
    *,
    top_k: int | None = None,
    collection: str = "",
    prompt_version: str = "",
) -> str:
    """Scope cache key by tenant_id, version, user_id, canonical roles, and retrieval parameters."""
    canonical_roles = ["*"] if "admin" in tenant.roles else sorted(set(tenant.roles))
    role_sig = hashlib.sha256(",".join(canonical_roles).encode("utf-8")).hexdigest()[:12]
    q_norm = normalize_cache_query(question)
    sig_input = f"{q_norm}|{source_filter or ''}|{top_k or ''}|{collection}|{prompt_version}"
    q_hash = hashlib.sha256(sig_input.encode("utf-8")).hexdigest()[:24]
    return f"rag:cache:{tenant.tenant_id}:v{namespace_version}:{tenant.user_id}:{role_sig}:{q_hash}"


class RedisStateStore:
    """Handles user/tenant-isolated caching, multi-turn chat memory, and sliding-window rate limits."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.ttl = settings.cache_ttl_seconds
        self.rate_limit = settings.rate_limit_requests_per_minute
        self._client: redis.Redis | None = None

        # In-memory fallbacks for zero-dependency local dev & unit tests
        self._mem_cache: dict[str, tuple[float, str]] = {}
        self._mem_tenant_ver: dict[str, int] = defaultdict(int)
        self._mem_history: dict[str, list[dict[str, str]]] = defaultdict(list)
        self._mem_rate: dict[str, deque[float]] = defaultdict(deque)

        if settings.redis_url:
            try:
                client = redis.Redis.from_url(
                    settings.redis_url, decode_responses=True, socket_timeout=2.0
                )
                client.ping()
                self._client = client
                logger.info("Connected to Redis / ElastiCache")
            except Exception as exc:
                logger.warning(
                    "Redis unavailable; falling back to in-memory cache/rate-limiter",
                    extra={"extra_fields": {"error": str(exc)}},
                )

    # --- Tenant-Scoped Query Cache ---

    def get_tenant_version(self, tenant_id: str) -> int:
        """Return the active cache namespace version for `tenant_id` (fails open on Redis errors)."""
        if self._client is not None:
            try:
                raw = self._client.get(f"rag:cache_ver:{tenant_id}")
                return int(str(raw)) if raw is not None else 0
            except redis.RedisError as exc:
                logger.warning(
                    "Redis version read failed; failing open",
                    extra={"extra_fields": {"error": str(exc)}},
                )
        return self._mem_tenant_ver[tenant_id]

    def get_cached_response(
        self,
        tenant: TenantContext,
        question: str,
        source_filter: str | None = None,
        *,
        namespace_version: int | None = None,
        top_k: int | None = None,
        collection: str = "",
        prompt_version: str = "",
    ) -> dict[str, Any] | None:
        version = (
            self.get_tenant_version(tenant.tenant_id)
            if namespace_version is None
            else namespace_version
        )
        key = build_tenant_cache_key(
            tenant,
            question,
            source_filter,
            namespace_version=version,
            top_k=top_k,
            collection=collection,
            prompt_version=prompt_version,
        )
        if self._client is not None:
            try:
                raw = self._client.get(key)
                if not raw:
                    return None
                parsed: dict[str, Any] = json.loads(str(raw))
                return parsed
            except redis.RedisError as exc:
                logger.warning(
                    "Redis cache get failed; failing open",
                    extra={"extra_fields": {"error": str(exc)}},
                )
                return None

        entry = self._mem_cache.get(key)
        if not entry:
            return None
        expires_at, raw = entry
        if time.monotonic() > expires_at:
            self._mem_cache.pop(key, None)
            return None
        loaded: dict[str, Any] = json.loads(raw)
        return loaded

    def set_cached_response(
        self,
        tenant: TenantContext,
        question: str,
        payload: dict[str, Any],
        source_filter: str | None = None,
        *,
        namespace_version: int | None = None,
        top_k: int | None = None,
        collection: str = "",
        prompt_version: str = "",
        ttl_override: int | None = None,
    ) -> None:
        version = (
            self.get_tenant_version(tenant.tenant_id)
            if namespace_version is None
            else namespace_version
        )
        key = build_tenant_cache_key(
            tenant,
            question,
            source_filter,
            namespace_version=version,
            top_k=top_k,
            collection=collection,
            prompt_version=prompt_version,
        )
        base_ttl = max(ttl_override if ttl_override is not None else self.ttl, 1)
        effective_ttl = max(int(round(base_ttl * random.uniform(0.9, 1.1))), 1)
        serialized = json.dumps(payload)
        if self._client is not None:
            try:
                self._client.setex(key, effective_ttl, serialized)
                return
            except redis.RedisError as exc:
                logger.warning(
                    "Redis cache write failed; failing open",
                    extra={"extra_fields": {"error": str(exc)}},
                )
                return
        self._mem_cache[key] = (time.monotonic() + effective_ttl, serialized)

    def invalidate_tenant_cache(self, tenant_id: str) -> None:
        """O(1) tenant cache invalidation by bumping the tenant's cache namespace version."""
        if self._client is not None:
            try:
                self._client.incr(f"rag:cache_ver:{tenant_id}")
                return
            except redis.RedisError as exc:
                logger.warning(
                    "Redis cache invalidation failed; bumping local version fallback",
                    extra={"extra_fields": {"error": str(exc)}},
                )
        self._mem_tenant_ver[tenant_id] += 1
        prefix = f"rag:cache:{tenant_id}:"
        for k in [k for k in self._mem_cache if k.startswith(prefix)]:
            self._mem_cache.pop(k, None)

    # --- Multi-Turn Chat Memory ---

    def get_history(self, tenant_id: str, session_id: str | None) -> list[dict[str, str]]:
        if not session_id:
            return []
        key = f"rag:history:{tenant_id}:{session_id}"
        if self._client is not None:
            try:
                raw_items = self._client.lrange(key, -10, -1)
                return [json.loads(i) for i in raw_items]
            except redis.RedisError as exc:
                logger.warning(
                    "Redis history read failed; failing open",
                    extra={"extra_fields": {"error": str(exc)}},
                )
                return []
        return list(self._mem_history[key][-10:])

    def append_history(
        self, tenant_id: str, session_id: str | None, user_msg: str, assistant_msg: str
    ) -> None:
        if not session_id:
            return
        key = f"rag:history:{tenant_id}:{session_id}"
        turns = [
            {"role": "user", "content": user_msg},
            {"role": "assistant", "content": assistant_msg},
        ]
        if self._client is not None:
            try:
                pipe = self._client.pipeline()
                for t in turns:
                    pipe.rpush(key, json.dumps(t))
                pipe.ltrim(key, -20, -1)
                pipe.expire(key, 3600)
                pipe.execute()
                return
            except redis.RedisError as exc:
                logger.warning(
                    "Redis history append failed; falling back to in-memory history",
                    extra={"extra_fields": {"error": str(exc)}},
                )
        self._mem_history[key].extend(turns)
        self._mem_history[key] = self._mem_history[key][-20:]

    # --- Sliding-Window Rate Limiter ---

    def check_rate_limit(self, tenant_id: str, user_id: str) -> bool:
        """Return True if within rate limit, False if exceeded (fails open to memory on Redis error)."""
        now = time.time()
        window_start = now - 60.0
        key = f"rag:rl:{tenant_id}:{user_id}"

        if self._client is not None:
            try:
                pipe = self._client.pipeline()
                pipe.zremrangebyscore(key, 0, window_start)
                pipe.zadd(key, {f"{now}": now})
                pipe.zcard(key)
                pipe.expire(key, 65)
                _, _, count, _ = pipe.execute()
                return int(count) <= self.rate_limit
            except redis.RedisError as exc:
                logger.warning(
                    "Redis rate limit failed; failing open to in-memory limiter",
                    extra={"extra_fields": {"error": str(exc)}},
                )

        dq = self._mem_rate[key]
        while dq and dq[0] < window_start:
            dq.popleft()
        if len(dq) >= self.rate_limit:
            return False
        dq.append(now)
        return True

    def health_check(self) -> bool:
        if self._client is None:
            return True
        try:
            return bool(self._client.ping())
        except Exception:
            return False
