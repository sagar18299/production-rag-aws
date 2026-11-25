"""Asynchronous AWS SQS Ingestion Worker (runs as a separate ECS Fargate service)."""

from __future__ import annotations

import asyncio
import json
import signal
from typing import Any

import boto3

from prod_rag.cache.redis_cache import RedisStateStore
from prod_rag.config import Settings, get_settings
from prod_rag.gateway.llm_client import LLMGatewayClient
from prod_rag.ingestion.indexer import IngestionService
from prod_rag.ingestion.loaders import extract_text_from_bytes
from prod_rag.logging_config import configure_logging, get_logger
from prod_rag.models.schemas import DocumentRecord, RawDocument
from prod_rag.retrieval.embeddings import HybridEmbedder
from prod_rag.retrieval.qdrant_store import QdrantHybridStore
from prod_rag.storage.dynamodb_store import DynamoDBStore

logger = get_logger(__name__)


async def process_sqs_message(
    body: dict[str, Any],
    *,
    settings: Settings,
    ingestion: IngestionService,
    db: DynamoDBStore,
    cache: RedisStateStore | None = None,
) -> None:
    """Download document from S3 (or inline content), ingest into Qdrant, and update DynamoDB."""
    doc_id = str(body["doc_id"])
    tenant_id = str(body["tenant_id"])
    source = str(body.get("source", doc_id))
    access_roles = list(body.get("access_roles", ["engineering"]))

    try:
        if "content" in body:
            text = str(body["content"])
        else:

            def _fetch_and_extract() -> str:
                s3 = boto3.client("s3", region_name=settings.aws_region)
                obj = s3.get_object(Bucket=body["s3_bucket"], Key=body["s3_key"])
                return extract_text_from_bytes(source, obj["Body"].read())

            text = await asyncio.to_thread(_fetch_and_extract)

        raw_doc = RawDocument(
            doc_id=doc_id,
            source=source,
            content=text,
            tenant_id=tenant_id,
            access_roles=access_roles,
            metadata=dict(body.get("metadata") or {}),
        )
        await ingestion.ingest_document(raw_doc, async_mode=False)
        if cache is not None:
            await asyncio.to_thread(cache.invalidate_tenant_cache, tenant_id)
    except Exception as exc:
        logger.error(
            "Worker failed to ingest document; message will retry or move to DLQ",
            extra={"extra_fields": {"doc_id": doc_id, "error": str(exc)}},
        )
        await asyncio.to_thread(
            db.put_document,
            DocumentRecord(
                doc_id=doc_id,
                tenant_id=tenant_id,
                source=source,
                content_sha256="",
                access_roles=access_roles,
                status="FAILED",
                error_message=str(exc),
            ),
        )
        raise


async def run_worker_loop(settings: Settings) -> None:
    """Long-poll AWS SQS queue until SIGTERM/SIGINT."""
    if not settings.sqs_ingestion_queue_url:
        logger.warning("SQS_INGESTION_QUEUE_URL is not configured; worker idle.")
        return

    gateway = LLMGatewayClient(settings)
    store = QdrantHybridStore(settings)
    embedder = HybridEmbedder(gateway)
    db = DynamoDBStore(settings)
    cache = RedisStateStore(settings)
    ingestion = IngestionService(settings=settings, store=store, embedder=embedder, db=db)

    sqs = boto3.client("sqs", region_name=settings.aws_region)
    stop_event = asyncio.Event()

    def _handle_stop(*_: Any) -> None:
        stop_event.set()

    signal.signal(signal.SIGTERM, _handle_stop)
    signal.signal(signal.SIGINT, _handle_stop)

    logger.info(
        "SQS Ingestion Worker started",
        extra={"extra_fields": {"queue": settings.sqs_ingestion_queue_url}},
    )
    try:
        while not stop_event.is_set():
            resp = await asyncio.to_thread(
                sqs.receive_message,
                QueueUrl=settings.sqs_ingestion_queue_url,
                MaxNumberOfMessages=5,
                WaitTimeSeconds=10,
            )
            for msg in resp.get("Messages", []):
                try:
                    payload = json.loads(msg["Body"])
                    await process_sqs_message(
                        payload, settings=settings, ingestion=ingestion, db=db, cache=cache
                    )
                    await asyncio.to_thread(
                        sqs.delete_message,
                        QueueUrl=settings.sqs_ingestion_queue_url,
                        ReceiptHandle=msg["ReceiptHandle"],
                    )
                except Exception:
                    # Leave message un-deleted so SQS retries and routes to DLQ after maxReceiveCount
                    continue
    finally:
        await gateway.aclose()


def main() -> None:
    settings = get_settings()
    configure_logging(settings.log_level)
    asyncio.run(run_worker_loop(settings))


if __name__ == "__main__":
    main()
