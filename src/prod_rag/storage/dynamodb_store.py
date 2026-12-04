"""AWS DynamoDB operational store (replaces RDS Postgres) with in-memory fallback.

Stores three operational tables:
1. `rag-documents`: Document Registry & async SQS ingestion status (PK: tenant_id, SK: doc_id).
2. `rag-feedback`: User thumbs-up/down feedback for golden dataset export (PK: tenant_id, SK: feedback_id).
3. `rag-usage`: Per-request token & latency logs for cost tracking (PK: tenant_id, SK: request_id).
"""

from __future__ import annotations

from decimal import Decimal
from typing import Any

import boto3
from boto3.dynamodb.conditions import Key

from prod_rag.config import Settings
from prod_rag.logging_config import get_logger
from prod_rag.models.schemas import DocumentRecord, FeedbackRecord, UsageRecord

logger = get_logger(__name__)


def _to_dynamo(obj: Any) -> Any:
    """Convert floats to Decimal as required by DynamoDB."""
    if isinstance(obj, float):
        return Decimal(str(round(obj, 6)))
    if isinstance(obj, dict):
        return {k: _to_dynamo(v) for k, v in obj.items() if v is not None}
    if isinstance(obj, list):
        return [_to_dynamo(v) for v in obj]
    return obj


def _from_dynamo(obj: Any) -> Any:
    if isinstance(obj, Decimal):
        return int(obj) if obj % 1 == 0 else float(obj)
    if isinstance(obj, dict):
        return {k: _from_dynamo(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_from_dynamo(v) for v in obj]
    return obj


class DynamoDBStore:
    """Operational persistence backed by AWS DynamoDB (or in-memory dict in local/test mode)."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.mode = settings.dynamodb_mode
        self._mem_docs: dict[tuple[str, str], DocumentRecord] = {}
        self._mem_feedback: dict[tuple[str, str], FeedbackRecord] = {}
        self._mem_usage: list[UsageRecord] = []

        self._resource = None
        if self.mode in ("aws", "local"):
            kwargs: dict[str, Any] = {"region_name": settings.aws_region}
            if self.mode == "local" and settings.dynamodb_endpoint_url:
                kwargs["endpoint_url"] = settings.dynamodb_endpoint_url
                kwargs["aws_access_key_id"] = "local"
                kwargs["aws_secret_access_key"] = "local"
            self._resource = boto3.resource("dynamodb", **kwargs)
            if self.mode == "local":
                self._ensure_local_tables()

    def _ensure_local_tables(self) -> None:
        """Auto-create DynamoDB tables in dynamodb-local if they do not exist."""
        if self._resource is None:
            return
        table_specs = (
            (self.settings.dynamodb_documents_table, "doc_id"),
            (self.settings.dynamodb_feedback_table, "feedback_id"),
            (self.settings.dynamodb_usage_table, "request_id"),
        )
        try:
            existing = {t.name for t in self._resource.tables.all()}
            for table_name, sort_key in table_specs:
                if table_name in existing:
                    continue
                self._resource.create_table(
                    TableName=table_name,
                    KeySchema=[
                        {"AttributeName": "tenant_id", "KeyType": "HASH"},
                        {"AttributeName": sort_key, "KeyType": "RANGE"},
                    ],
                    AttributeDefinitions=[
                        {"AttributeName": "tenant_id", "AttributeType": "S"},
                        {"AttributeName": sort_key, "AttributeType": "S"},
                    ],
                    BillingMode="PAY_PER_REQUEST",
                )
        except Exception as exc:
            logger.warning(
                "Could not auto-create local DynamoDB tables",
                extra={"extra_fields": {"error": str(exc)}},
            )

    # --- Document Registry ---

    def put_document(self, record: DocumentRecord) -> None:
        if self._resource is None:
            self._mem_docs[(record.tenant_id, record.doc_id)] = record
            return
        table = self._resource.Table(self.settings.dynamodb_documents_table)
        table.put_item(Item=_to_dynamo(record.model_dump()))

    def get_document(self, tenant_id: str, doc_id: str) -> DocumentRecord | None:
        if self._resource is None:
            return self._mem_docs.get((tenant_id, doc_id))
        table = self._resource.Table(self.settings.dynamodb_documents_table)
        resp = table.get_item(Key={"tenant_id": tenant_id, "doc_id": doc_id})
        item = resp.get("Item")
        return DocumentRecord(**_from_dynamo(item)) if item else None

    def list_documents(self, tenant_id: str) -> list[DocumentRecord]:
        if self._resource is None:
            return [r for (t, _), r in self._mem_docs.items() if t == tenant_id]
        table = self._resource.Table(self.settings.dynamodb_documents_table)
        resp = table.query(KeyConditionExpression=Key("tenant_id").eq(tenant_id))
        return [DocumentRecord(**_from_dynamo(item)) for item in resp.get("Items", [])]

    def mark_document_deleted(self, tenant_id: str, doc_id: str) -> None:
        existing = self.get_document(tenant_id, doc_id)
        if existing:
            existing.status = "DELETED"
            existing.chunk_count = 0
            self.put_document(existing)

    # --- User Feedback ---

    def put_feedback(self, record: FeedbackRecord) -> None:
        if self._resource is None:
            self._mem_feedback[(record.tenant_id, record.feedback_id)] = record
            return
        table = self._resource.Table(self.settings.dynamodb_feedback_table)
        table.put_item(Item=_to_dynamo(record.model_dump()))

    def list_feedback(self, tenant_id: str, rating: str | None = None) -> list[FeedbackRecord]:
        if self._resource is None:
            items = [r for (t, _), r in self._mem_feedback.items() if t == tenant_id]
        else:
            table = self._resource.Table(self.settings.dynamodb_feedback_table)
            resp = table.query(KeyConditionExpression=Key("tenant_id").eq(tenant_id))
            items = [FeedbackRecord(**_from_dynamo(item)) for item in resp.get("Items", [])]
        if rating:
            items = [i for i in items if i.rating == rating]
        return items

    # --- Token Usage & Latency Audit ---

    def put_usage(self, record: UsageRecord) -> None:
        if self._resource is None:
            self._mem_usage.append(record)
            return
        table = self._resource.Table(self.settings.dynamodb_usage_table)
        table.put_item(Item=_to_dynamo(record.model_dump()))

    def list_usage(self, tenant_id: str) -> list[UsageRecord]:
        if self._resource is None:
            return [r for r in self._mem_usage if r.tenant_id == tenant_id]
        table = self._resource.Table(self.settings.dynamodb_usage_table)
        resp = table.query(KeyConditionExpression=Key("tenant_id").eq(tenant_id))
        return [UsageRecord(**_from_dynamo(item)) for item in resp.get("Items", [])]

    def list_abstentions(self, tenant_id: str) -> list[UsageRecord]:
        """Return abstained query records for corpus-gap analysis and golden-dataset export."""
        return [r for r in self.list_usage(tenant_id) if r.abstained]

    def health_check(self) -> bool:
        if self._resource is None:
            return True
        try:
            table = self._resource.Table(self.settings.dynamodb_documents_table)
            table.load()
            return True
        except Exception as exc:
            logger.warning(
                "DynamoDB health check failed", extra={"extra_fields": {"error": str(exc)}}
            )
            return False
