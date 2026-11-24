"""Tenant-scoped Redis / AWS ElastiCache store for query caching, chat history, and rate limiting.

Automatically falls back to an in-memory implementation when `REDIS_URL` is not configured.
"""

from __future__ import annotations

import hashlib
import json
import time
from collections import defaultdict, deque
from typing import Any

import redis

from prod_rag.config import Settings
from prod_rag.logging_config import get_logger
from prod_rag.models.schemas import TenantContext

logger = get_logger(__name__)


def build_tenant_cache_key(
    tenant: TenantContext, question: str, source_filter: str | None = None
) -> str:
    """Prefix cache key with tenant_id + sorted roles hash so cached answers NEVER leak across ACLs."""
    role_sig = hashlib.sha256(",".join(sorted(tenant.roles)).encode("utf-8")).hexdigest()[:12]
    q_norm = " ".join(question.lower().split())
    q_hash = hashlib.sha256(f"{q_norm}|{source_filter or ''}".encode()).hexdigest()[:24]
    return f"rag:cache:{tenant.tenant_id}:{role_sig}:{q_hash}"


class RedisStateStore:
    """Handles tenant-isolated caching, multi-turn chat memory, and sliding-window rate limits."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.ttl = settings.cache_ttl_seconds
        self.rate_limit = settings.rate_limit_requests_per_minute
        self._client: redis.Redis | None = None

        # In-memory fallbacks for zero-dependency local dev & unit tests
        self._mem_cache: dict[str, tuple[float, str]] = {}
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

    def get_cached_response(
        self, tenant: TenantContext, question: str, source_filter: str | None = None
    ) -> dict[str, Any] | None:
        key = build_tenant_cache_key(tenant, question, source_filter)
        if self._client is not None:
            raw = self._client.get(key)
            if not raw:
                return None
            parsed: dict[str, Any] = json.loads(str(raw))
            return parsed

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
    ) -> None:
        key = build_tenant_cache_key(tenant, question, source_filter)
        serialized = json.dumps(payload)
        if self._client is not None:
            self._client.setex(key, self.ttl, serialized)
            return
        self._mem_cache[key] = (time.monotonic() + self.ttl, serialized)

    def invalidate_tenant_cache(self, tenant_id: str) -> None:
        prefix = f"rag:cache:{tenant_id}:"
        if self._client is not None:
            keys = list(self._client.scan_iter(match=f"{prefix}*"))
            if keys:
                self._client.delete(*keys)
            return
        for k in [k for k in self._mem_cache if k.startswith(prefix)]:
            self._mem_cache.pop(k, None)

    # --- Multi-Turn Chat Memory ---

    def get_history(self, tenant_id: str, session_id: str | None) -> list[dict[str, str]]:
        if not session_id:
            return []
        key = f"rag:history:{tenant_id}:{session_id}"
        if self._client is not None:
            raw_items = self._client.lrange(key, -10, -1)
            return [json.loads(i) for i in raw_items]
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
            pipe = self._client.pipeline()
            for t in turns:
                pipe.rpush(key, json.dumps(t))
            pipe.ltrim(key, -20, -1)
            pipe.expire(key, 3600)
            pipe.execute()
            return
        self._mem_history[key].extend(turns)
        self._mem_history[key] = self._mem_history[key][-20:]

    # --- Sliding-Window Rate Limiter ---

    def check_rate_limit(self, tenant_id: str, user_id: str) -> bool:
        """Return True if within rate limit, False if exceeded."""
        now = time.time()
        window_start = now - 60.0
        key = f"rag:rl:{tenant_id}:{user_id}"

        if self._client is not None:
            pipe = self._client.pipeline()
            pipe.zremrangebyscore(key, 0, window_start)
            pipe.zadd(key, {f"{now}": now})
            pipe.zcard(key)
            pipe.expire(key, 65)
            _, _, count, _ = pipe.execute()
            return int(count) <= self.rate_limit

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
