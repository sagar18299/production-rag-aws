"""Query, SSE streaming, and user feedback routes."""

from __future__ import annotations

import asyncio
import uuid

from fastapi import APIRouter, Depends
from fastapi.responses import StreamingResponse

from prod_rag.api.deps import AppContainer, get_container, get_current_tenant
from prod_rag.models.schemas import (
    FeedbackRecord,
    FeedbackRequest,
    QueryRequest,
    QueryResponse,
    TenantContext,
)

router = APIRouter(prefix="/v1", tags=["Query & Feedback"])


@router.post("/query", response_model=QueryResponse)
async def query_rag(
    req: QueryRequest,
    tenant: TenantContext = Depends(get_current_tenant),
    container: AppContainer = Depends(get_container),
) -> QueryResponse:
    return await container.pipeline.run(req, tenant)


@router.post("/query/stream")
async def query_rag_stream(
    req: QueryRequest,
    tenant: TenantContext = Depends(get_current_tenant),
    container: AppContainer = Depends(get_container),
) -> StreamingResponse:
    return StreamingResponse(
        container.pipeline.stream(req, tenant),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@router.post("/feedback", response_model=FeedbackRecord)
async def submit_feedback(
    req: FeedbackRequest,
    tenant: TenantContext = Depends(get_current_tenant),
    container: AppContainer = Depends(get_container),
) -> FeedbackRecord:
    record = FeedbackRecord(
        feedback_id=f"fb-{uuid.uuid4().hex[:12]}",
        tenant_id=tenant.tenant_id,
        user_id=tenant.user_id,
        **req.model_dump(),
    )
    await asyncio.to_thread(container.db.put_feedback, record)
    return record


@router.get("/feedback", response_model=list[FeedbackRecord])
async def list_feedback(
    rating: str | None = None,
    tenant: TenantContext = Depends(get_current_tenant),
    container: AppContainer = Depends(get_container),
) -> list[FeedbackRecord]:
    return await asyncio.to_thread(container.db.list_feedback, tenant.tenant_id, rating=rating)
