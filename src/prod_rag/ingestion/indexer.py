"""Incremental document indexing service with SHA-256 deduplication, SQS enqueue, and GDPR delete."""

from __future__ import annotations

import asyncio
import json
import uuid
from datetime import UTC, datetime

import boto3

from prod_rag.config import Settings
from prod_rag.ingestion.chunker import ParentChildChunker
from prod_rag.ingestion.loaders import compute_sha256
from prod_rag.logging_config import get_logger
from prod_rag.models.schemas import DocumentRecord, IngestResponse, RawDocument, TenantContext
from prod_rag.retrieval.embeddings import HybridEmbedder
from prod_rag.retrieval.qdrant_store import QdrantHybridStore
from prod_rag.storage.dynamodb_store import DynamoDBStore

logger = get_logger(__name__)


class IngestionService:
    """Orchestrates incremental ingestion, deduplication, async SQS queuing, and GDPR deletion."""

    def __init__(
        self,
        *,
        settings: Settings,
        store: QdrantHybridStore,
        embedder: HybridEmbedder,
        db: DynamoDBStore,
    ) -> None:
        self.settings = settings
        self.store = store
        self.embedder = embedder
        self.db = db
        self.chunker = ParentChildChunker(
            child_size=settings.child_chunk_size,
            child_overlap=settings.child_chunk_overlap,
            parent_size=settings.parent_chunk_size,
            parent_overlap=settings.parent_chunk_overlap,
        )

    async def ingest_document(
        self,
        doc: RawDocument,
        *,
        async_mode: bool = False,
        collection_name: str | None = None,
    ) -> IngestResponse:
        content_hash = compute_sha256(doc.content)
        existing = await asyncio.to_thread(self.db.get_document, doc.tenant_id, doc.doc_id)

        if existing and existing.status == "INDEXED" and existing.content_sha256 == content_hash:
            return IngestResponse(
                doc_id=doc.doc_id,
                status="SKIPPED_UNCHANGED",
                chunks_indexed=existing.chunk_count,
                content_sha256=content_hash,
                collection=existing.collection or self.store.active_collection_name,
                message="Document content unchanged (SHA-256 match); skipped re-indexing.",
            )

        # Async S3 -> SQS queue mode for large production uploads
        if async_mode and self.settings.sqs_ingestion_queue_url:
            return await asyncio.to_thread(self._enqueue_async_job, doc, content_hash, existing)

        # Replace stale chunks if document content changed
        if existing and existing.status == "INDEXED":
            await asyncio.to_thread(
                self.store.delete_document,
                doc.tenant_id,
                doc.doc_id,
                collection_name=collection_name,
            )

        chunks = self.chunker.chunk_document(doc)
        dense_vecs, sparse_vecs = await self.embedder.embed_documents(
            [c.child_text for c in chunks]
        )
        count = await asyncio.to_thread(
            self.store.upsert_chunks,
            chunks,
            dense_vecs,
            sparse_vecs,
            collection_name=collection_name,
        )

        next_version = (existing.version + 1) if existing else 1
        target_collection = collection_name or self.store.active_collection_name
        await asyncio.to_thread(
            self.db.put_document,
            DocumentRecord(
                doc_id=doc.doc_id,
                tenant_id=doc.tenant_id,
                source=doc.source,
                content_sha256=content_hash,
                access_roles=doc.access_roles,
                status="INDEXED",
                chunk_count=count,
                version=next_version,
                collection=target_collection,
                updated_at=datetime.now(UTC).isoformat(),
            ),
        )
        logger.info(
            "Indexed document incrementally",
            extra={
                "extra_fields": {
                    "doc_id": doc.doc_id,
                    "chunks": count,
                    "version": next_version,
                    "collection": target_collection,
                }
            },
        )
        return IngestResponse(
            doc_id=doc.doc_id,
            status="INDEXED",
            chunks_indexed=count,
            content_sha256=content_hash,
            collection=target_collection,
            message=f"Indexed {count} child chunks (version {next_version}).",
        )

    def _enqueue_async_job(
        self,
        doc: RawDocument,
        content_hash: str,
        existing: DocumentRecord | None,
    ) -> IngestResponse:
        s3_key = f"tenants/{doc.tenant_id}/docs/{doc.doc_id}/{uuid.uuid4().hex}_{doc.source}"
        if self.settings.s3_documents_bucket:
            s3 = boto3.client("s3", region_name=self.settings.aws_region)
            s3.put_object(
                Bucket=self.settings.s3_documents_bucket,
                Key=s3_key,
                Body=doc.content.encode("utf-8"),
            )

        sqs = boto3.client("sqs", region_name=self.settings.aws_region)
        sqs.send_message(
            QueueUrl=self.settings.sqs_ingestion_queue_url,
            MessageBody=json.dumps(
                {
                    "doc_id": doc.doc_id,
                    "tenant_id": doc.tenant_id,
                    "source": doc.source,
                    "access_roles": doc.access_roles,
                    "s3_bucket": self.settings.s3_documents_bucket,
                    "s3_key": s3_key,
                    "metadata": doc.metadata,
                }
            ),
        )
        self.db.put_document(
            DocumentRecord(
                doc_id=doc.doc_id,
                tenant_id=doc.tenant_id,
                source=doc.source,
                content_sha256=content_hash,
                access_roles=doc.access_roles,
                status="QUEUED",
                chunk_count=0,
                version=(existing.version + 1) if existing else 1,
                collection=self.store.active_collection_name,
            )
        )
        return IngestResponse(
            doc_id=doc.doc_id,
            status="QUEUED",
            chunks_indexed=0,
            content_sha256=content_hash,
            collection=self.store.active_collection_name,
            message="Queued for asynchronous SQS worker ingestion.",
        )

    def delete_document(self, tenant: TenantContext, doc_id: str) -> None:
        """GDPR hard-delete from Qdrant and mark DELETED in DynamoDB."""
        self.store.delete_document(tenant.tenant_id, doc_id)
        self.db.mark_document_deleted(tenant.tenant_id, doc_id)
        logger.info("GDPR hard-deleted document", extra={"extra_fields": {"doc_id": doc_id}})
