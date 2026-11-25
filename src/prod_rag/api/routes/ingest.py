"""Document ingestion, file upload, status lookup, GDPR deletion, and zero-downtime alias switch routes."""

from __future__ import annotations

import asyncio
import uuid

from fastapi import APIRouter, Depends, File, Form, UploadFile

from prod_rag.api.deps import AppContainer, get_container, get_current_tenant, require_admin
from prod_rag.exceptions import DocumentNotFoundError, EmptyDocumentError
from prod_rag.ingestion.loaders import extract_text_from_bytes
from prod_rag.models.schemas import (
    AliasSwitchRequest,
    DocumentRecord,
    IngestResponse,
    IngestTextRequest,
    RawDocument,
    TenantContext,
)

router = APIRouter(prefix="/v1", tags=["Ingestion & Index Lifecycle"])


@router.post("/ingest", response_model=IngestResponse)
async def ingest_text(
    req: IngestTextRequest,
    tenant: TenantContext = Depends(get_current_tenant),
    container: AppContainer = Depends(get_container),
) -> IngestResponse:
    doc = RawDocument(
        doc_id=req.doc_id or f"doc-{uuid.uuid4().hex[:12]}",
        source=req.source,
        content=req.content,
        tenant_id=tenant.tenant_id,
        access_roles=req.access_roles,
        metadata=req.metadata,
    )
    res = await container.ingestion.ingest_document(doc, async_mode=req.async_mode)
    await asyncio.to_thread(container.cache.invalidate_tenant_cache, tenant.tenant_id)
    return res


@router.post("/ingest/file", response_model=IngestResponse)
async def ingest_file(
    file: UploadFile = File(...),
    doc_id: str | None = Form(default=None),
    access_roles: str = Form(default="engineering"),
    async_mode: bool = Form(default=False),
    tenant: TenantContext = Depends(get_current_tenant),
    container: AppContainer = Depends(get_container),
) -> IngestResponse:
    raw_bytes = await file.read()
    filename = file.filename or "upload.txt"
    text = await asyncio.to_thread(extract_text_from_bytes, filename, raw_bytes)
    if not text.strip():
        raise EmptyDocumentError(
            f"No extractable text found in '{filename}'. If this is a scanned or image-only PDF, run OCR or upload a text-selectable document."
        )
    roles = [r.strip() for r in access_roles.split(",") if r.strip()] or ["engineering"]
    doc = RawDocument(
        doc_id=doc_id or f"doc-{uuid.uuid4().hex[:12]}",
        source=filename,
        content=text,
        tenant_id=tenant.tenant_id,
        access_roles=roles,
        metadata={"uploaded_by": tenant.user_id},
    )
    res = await container.ingestion.ingest_document(doc, async_mode=async_mode)
    await asyncio.to_thread(container.cache.invalidate_tenant_cache, tenant.tenant_id)
    return res


@router.get("/documents", response_model=list[DocumentRecord])
async def list_documents(
    tenant: TenantContext = Depends(get_current_tenant),
    container: AppContainer = Depends(get_container),
) -> list[DocumentRecord]:
    return await asyncio.to_thread(container.db.list_documents, tenant.tenant_id)


@router.get("/documents/{doc_id}", response_model=DocumentRecord)
async def get_document_status(
    doc_id: str,
    tenant: TenantContext = Depends(get_current_tenant),
    container: AppContainer = Depends(get_container),
) -> DocumentRecord:
    rec = await asyncio.to_thread(container.db.get_document, tenant.tenant_id, doc_id)
    if not rec:
        raise DocumentNotFoundError(
            f"Document '{doc_id}' not found for tenant '{tenant.tenant_id}'."
        )
    return rec


@router.delete("/documents/{doc_id}")
async def delete_document(
    doc_id: str,
    tenant: TenantContext = Depends(get_current_tenant),
    container: AppContainer = Depends(get_container),
) -> dict[str, str]:
    await asyncio.to_thread(container.ingestion.delete_document, tenant, doc_id)
    await asyncio.to_thread(container.cache.invalidate_tenant_cache, tenant.tenant_id)
    return {"status": "deleted", "doc_id": doc_id}


@router.post("/index/alias")
async def switch_index_alias(
    req: AliasSwitchRequest,
    _admin: TenantContext = Depends(require_admin),
    container: AppContainer = Depends(get_container),
) -> dict[str, str]:
    """Atomically swap Qdrant collection alias for zero-downtime re-indexing (admin only)."""
    return await asyncio.to_thread(
        container.store.switch_alias, req.alias_name, req.target_collection
    )
