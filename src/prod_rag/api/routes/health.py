"""Liveness and readiness probes for AWS ALB / ECS health checks."""

from __future__ import annotations

from fastapi import APIRouter, Depends, Response, status

from prod_rag.api.deps import AppContainer, get_container

router = APIRouter(prefix="/health", tags=["Health"])


@router.get("/live")
async def liveness() -> dict[str, str]:
    return {"status": "alive"}


@router.get("/ready")
async def readiness(
    response: Response,
    container: AppContainer = Depends(get_container),
) -> dict[str, object]:
    checks = {
        "qdrant": container.store.health_check(),
        "redis": container.cache.health_check(),
        "dynamodb": container.db.health_check(),
        "llm_gateway": await container.gateway.health_check(),
    }
    all_ok = all(checks.values())
    if not all_ok:
        response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE
    return {
        "status": "ready" if all_ok else "degraded",
        "checks": checks,
        "index_alias": container.store.alias_name,
        "prompts": container.prompts.list_versions(),
    }
