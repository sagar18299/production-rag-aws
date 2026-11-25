"""FastAPI application container, Cognito JWT / API-Key auth, and rate-limiting dependencies."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from typing import Any

import jwt
from fastapi import Depends, Header, Request

from prod_rag.cache.redis_cache import RedisStateStore
from prod_rag.config import Settings
from prod_rag.exceptions import AuthenticationError, AuthorizationError, RateLimitExceededError
from prod_rag.gateway.llm_client import LLMGatewayClient
from prod_rag.ingestion.indexer import IngestionService
from prod_rag.logging_config import tenant_id_ctx
from prod_rag.models.schemas import TenantContext
from prod_rag.prompts.registry import PromptRegistry
from prod_rag.retrieval.embeddings import HybridEmbedder
from prod_rag.retrieval.qdrant_store import QdrantHybridStore
from prod_rag.retrieval.reranker import CrossEncoderReranker
from prod_rag.storage.dynamodb_store import DynamoDBStore
from prod_rag.workflow.graph import CorrectiveRAGPipeline


@dataclass
class AppContainer:
    """Wired service graph attached to `app.state.container` during FastAPI lifespan."""

    settings: Settings
    gateway: LLMGatewayClient
    store: QdrantHybridStore
    embedder: HybridEmbedder
    reranker: CrossEncoderReranker
    cache: RedisStateStore
    db: DynamoDBStore
    prompts: PromptRegistry
    ingestion: IngestionService
    pipeline: CorrectiveRAGPipeline
    jwks_client: jwt.PyJWKClient | None = None

    @classmethod
    def build(cls, settings: Settings) -> AppContainer:
        prompts = PromptRegistry(settings.prompts_dir)
        gateway = LLMGatewayClient(settings)
        store = QdrantHybridStore(settings)
        embedder = HybridEmbedder(gateway)
        reranker = CrossEncoderReranker(settings, gateway)
        cache = RedisStateStore(settings)
        db = DynamoDBStore(settings)
        ingestion = IngestionService(settings=settings, store=store, embedder=embedder, db=db)
        pipeline = CorrectiveRAGPipeline(
            settings=settings,
            gateway=gateway,
            store=store,
            embedder=embedder,
            reranker=reranker,
            cache=cache,
            db=db,
            prompts=prompts,
        )
        jwks_client: jwt.PyJWKClient | None = None
        if settings.cognito_user_pool_id:
            jwks_url = (
                f"https://cognito-idp.{settings.cognito_region}.amazonaws.com/"
                f"{settings.cognito_user_pool_id}/.well-known/jwks.json"
            )
            jwks_client = jwt.PyJWKClient(
                jwks_url,
                cache_keys=True,
                max_cached_keys=16,
                lifespan=3600,
            )
        return cls(
            settings=settings,
            gateway=gateway,
            store=store,
            embedder=embedder,
            reranker=reranker,
            cache=cache,
            db=db,
            prompts=prompts,
            ingestion=ingestion,
            pipeline=pipeline,
            jwks_client=jwks_client,
        )

    async def aclose(self) -> None:
        """Close underlying async HTTP/SDK clients cleanly on shutdown."""
        await self.gateway.aclose()


def get_container(request: Request) -> AppContainer:
    container: AppContainer = request.app.state.container
    return container


def _decode_cognito_jwt(
    token: str,
    settings: Settings,
    jwks_client: jwt.PyJWKClient | None = None,
) -> TenantContext:
    """Verify Cognito JWT using cached JWKS (RS256) and extract tenant_id + cognito:groups roles."""
    client = jwks_client
    if client is None:
        jwks_url = (
            f"https://cognito-idp.{settings.cognito_region}.amazonaws.com/"
            f"{settings.cognito_user_pool_id}/.well-known/jwks.json"
        )
        client = jwt.PyJWKClient(jwks_url, cache_keys=True, max_cached_keys=16, lifespan=3600)
    signing_key = client.get_signing_key_from_jwt(token)
    claims: dict[str, Any] = jwt.decode(
        token,
        signing_key.key,
        algorithms=["RS256"],
        audience=settings.cognito_app_client_id or None,
        options={"verify_aud": bool(settings.cognito_app_client_id)},
    )
    tenant_id = str(claims.get("custom:tenant_id") or claims.get("tenant_id") or "default")
    user_id = str(claims.get("sub") or claims.get("username") or "unknown")
    roles = list(claims.get("cognito:groups") or ["general"])
    return TenantContext(tenant_id=tenant_id, user_id=user_id, roles=roles)


async def get_current_tenant(
    container: AppContainer = Depends(get_container),
    x_api_key: str | None = Header(default=None, alias="X-API-Key"),
    authorization: str | None = Header(default=None, alias="Authorization"),
) -> TenantContext:
    """Authenticate caller via Cognito Bearer JWT (prod) or X-API-Key (dev/service-to-service)."""
    tenant: TenantContext | None = None

    if authorization and authorization.lower().startswith("bearer "):
        token = authorization.split(" ", 1)[1].strip()
        if container.settings.cognito_user_pool_id:
            try:
                tenant = await asyncio.to_thread(
                    _decode_cognito_jwt,
                    token,
                    container.settings,
                    container.jwks_client,
                )
            except Exception as exc:
                raise AuthenticationError(f"Invalid Cognito JWT: {exc}") from exc

    if tenant is None and x_api_key:
        key_map = container.settings.parsed_api_keys()
        entry = key_map.get(x_api_key)
        if entry:
            tenant = TenantContext(
                tenant_id=str(entry["tenant_id"]),
                user_id=str(entry["user_id"]),
                roles=list(entry.get("roles", ["general"])),
            )

    if tenant is None:
        raise AuthenticationError(
            "Missing or invalid authentication credentials (X-API-Key or Bearer JWT)."
        )

    tenant_id_ctx.set(tenant.tenant_id)

    allowed = await asyncio.to_thread(
        container.cache.check_rate_limit, tenant.tenant_id, tenant.user_id
    )
    if not allowed:
        raise RateLimitExceededError("Rate limit exceeded. Please retry after 60 seconds.")

    return tenant


def require_admin(tenant: TenantContext = Depends(get_current_tenant)) -> TenantContext:
    if "admin" not in tenant.roles:
        raise AuthorizationError("Admin role required for this operation.")
    return tenant
