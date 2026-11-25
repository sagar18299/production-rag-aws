"""Qdrant hybrid vector store with Dense + Sparse RRF search, ACL filtering, and zero-downtime aliases."""

from __future__ import annotations

from typing import Any

from qdrant_client import QdrantClient, models
from qdrant_client.http.exceptions import UnexpectedResponse

from prod_rag.config import Settings
from prod_rag.logging_config import get_logger
from prod_rag.models.schemas import DocumentChunk, RetrievedChunk, TenantContext
from prod_rag.retrieval.embeddings import SparseVectorData

logger = get_logger(__name__)


def reciprocal_rank_fusion(
    ranked_lists: list[list[tuple[str, float, dict[str, Any]]]],
    k: int = 60,
    limit: int = 15,
) -> list[tuple[str, float, dict[str, Any]]]:
    """Fuse multiple ranked result lists using Reciprocal Rank Fusion (1 / (k + rank))."""
    scores: dict[str, float] = {}
    payloads: dict[str, dict[str, Any]] = {}

    for rlist in ranked_lists:
        for rank, (point_id, _raw_score, payload) in enumerate(rlist, start=1):
            scores[point_id] = scores.get(point_id, 0.0) + (1.0 / (k + rank))
            payloads[point_id] = payload

    fused = sorted(scores.items(), key=lambda x: x[1], reverse=True)[:limit]
    return [(pid, score, payloads[pid]) for pid, score in fused]


class QdrantHybridStore:
    """Production Qdrant wrapper supporting hybrid search, mandatory tenant ACLs, and alias swaps."""

    DENSE_VECTOR_NAME = "dense"
    SPARSE_VECTOR_NAME = "sparse"

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.alias_name = settings.qdrant_collection_alias
        self.default_collection = settings.qdrant_collection_name
        self.embedding_dim = settings.embedding_dim

        if settings.qdrant_url == ":memory:":
            self.client = QdrantClient(location=":memory:")
            self._in_memory = True
        else:
            self.client = QdrantClient(
                url=settings.qdrant_url,
                api_key=settings.qdrant_api_key or None,
                timeout=10,
            )
            self._in_memory = False

        # Track logical alias -> physical collection (native aliases used on remote Qdrant)
        self._active_collection = self.default_collection
        self.ensure_collection(self.default_collection)
        if not self._in_memory:
            self.ensure_alias(self.alias_name, self.default_collection)

    @property
    def active_collection_name(self) -> str:
        return self._active_collection if self._in_memory else self.alias_name

    @property
    def target_collection_name(self) -> str:
        """Physical collection backing the active alias (used for cache isolation on alias swaps)."""
        return self._active_collection

    def ensure_collection(self, collection_name: str) -> None:
        if self.client.collection_exists(collection_name):
            return
        try:
            self.client.create_collection(
                collection_name=collection_name,
                vectors_config={
                    self.DENSE_VECTOR_NAME: models.VectorParams(
                        size=self.embedding_dim,
                        distance=models.Distance.COSINE,
                    )
                },
                sparse_vectors_config={self.SPARSE_VECTOR_NAME: models.SparseVectorParams()},
            )
        except UnexpectedResponse as exc:
            # Safe when concurrent Uvicorn workers or ECS replicas race on startup
            if exc.status_code != 409 and "already exists" not in str(exc).lower():
                raise
            return

        # Create payload indexes for fast ACL & metadata pre-filtering on remote Qdrant
        if not self._in_memory:
            for field in ("tenant_id", "access_roles", "doc_id", "source"):
                self.client.create_payload_index(
                    collection_name=collection_name,
                    field_name=field,
                    field_schema=models.PayloadSchemaType.KEYWORD,
                )
        logger.info(
            "Created Qdrant hybrid collection",
            extra={"extra_fields": {"collection": collection_name}},
        )

    def ensure_alias(self, alias_name: str, target_collection: str) -> None:
        self.ensure_collection(target_collection)
        if self._in_memory:
            self.alias_name = alias_name
            self._active_collection = target_collection
            return
        try:
            self.client.update_collection_aliases(
                change_aliases_operations=[
                    models.CreateAliasOperation(
                        create_alias=models.CreateAlias(
                            collection_name=target_collection,
                            alias_name=alias_name,
                        )
                    )
                ]
            )
        except UnexpectedResponse as exc:
            if exc.status_code != 409 and "already exists" not in str(exc).lower():
                raise
        self.alias_name = alias_name
        self._active_collection = target_collection

    def switch_alias(self, alias_name: str, new_target_collection: str) -> dict[str, str]:
        """Atomically repoint collection alias for zero-downtime re-indexing."""
        self.ensure_collection(new_target_collection)
        if self._in_memory:
            self.alias_name = alias_name
            self._active_collection = new_target_collection
            return {"alias": alias_name, "target_collection": new_target_collection}

        self.client.update_collection_aliases(
            change_aliases_operations=[
                models.DeleteAliasOperation(delete_alias=models.DeleteAlias(alias_name=alias_name)),
                models.CreateAliasOperation(
                    create_alias=models.CreateAlias(
                        collection_name=new_target_collection,
                        alias_name=alias_name,
                    )
                ),
            ]
        )
        self.alias_name = alias_name
        self._active_collection = new_target_collection
        return {"alias": alias_name, "target_collection": new_target_collection}

    def upsert_chunks(
        self,
        chunks: list[DocumentChunk],
        dense_vectors: list[list[float]],
        sparse_vectors: list[SparseVectorData],
        collection_name: str | None = None,
    ) -> int:
        if not chunks:
            return 0
        target = collection_name or self.active_collection_name
        points = [
            models.PointStruct(
                id=chunk.chunk_id,
                vector={
                    self.DENSE_VECTOR_NAME: dense,
                    self.SPARSE_VECTOR_NAME: models.SparseVector(
                        indices=sparse.indices,
                        values=sparse.values,
                    ),
                },
                payload={
                    "chunk_id": chunk.chunk_id,
                    "doc_id": chunk.doc_id,
                    "parent_id": chunk.parent_id,
                    "child_text": chunk.child_text,
                    "parent_text": chunk.parent_text,
                    "source": chunk.source,
                    "chunk_index": chunk.chunk_index,
                    "content_sha256": chunk.content_sha256,
                    "tenant_id": chunk.tenant_id,
                    "access_roles": chunk.access_roles,
                    "metadata": chunk.metadata,
                },
            )
            for chunk, dense, sparse in zip(chunks, dense_vectors, sparse_vectors, strict=True)
        ]
        self.client.upsert(collection_name=target, points=points, wait=True)
        return len(points)

    def delete_document(
        self, tenant_id: str, doc_id: str, collection_name: str | None = None
    ) -> None:
        """Hard-delete all chunks for a document (GDPR right to erasure)."""
        target = collection_name or self.active_collection_name
        self.client.delete(
            collection_name=target,
            points_selector=models.FilterSelector(
                filter=models.Filter(
                    must=[
                        models.FieldCondition(
                            key="tenant_id", match=models.MatchValue(value=tenant_id)
                        ),
                        models.FieldCondition(key="doc_id", match=models.MatchValue(value=doc_id)),
                    ]
                )
            ),
            wait=True,
        )

    def _build_acl_filter(
        self, tenant: TenantContext, source_filter: str | None = None
    ) -> models.Filter:
        """Enforce mandatory tenant_id AND role-based access control on every vector query."""
        must_conditions: list[models.Condition] = [
            models.FieldCondition(key="tenant_id", match=models.MatchValue(value=tenant.tenant_id)),
        ]
        # Admins within a tenant can see all tenant roles; otherwise intersect with caller roles
        if "admin" not in tenant.roles:
            must_conditions.append(
                models.FieldCondition(
                    key="access_roles",
                    match=models.MatchAny(any=tenant.roles),
                )
            )
        if source_filter:
            must_conditions.append(
                models.FieldCondition(key="source", match=models.MatchValue(value=source_filter))
            )
        return models.Filter(must=must_conditions)

    def hybrid_search(
        self,
        *,
        dense_vector: list[float],
        sparse_vector: SparseVectorData,
        tenant: TenantContext,
        top_k: int = 15,
        source_filter: str | None = None,
    ) -> list[RetrievedChunk]:
        """Run Dense + Sparse search with mandatory ACL filtering and Reciprocal Rank Fusion."""
        target = self.active_collection_name
        acl_filter = self._build_acl_filter(tenant, source_filter=source_filter)
        candidate_limit = max(top_k * 2, 20)

        dense_resp = self.client.query_points(
            collection_name=target,
            query=dense_vector,
            using=self.DENSE_VECTOR_NAME,
            query_filter=acl_filter,
            limit=candidate_limit,
            with_payload=True,
        )
        sparse_resp = self.client.query_points(
            collection_name=target,
            query=models.SparseVector(indices=sparse_vector.indices, values=sparse_vector.values),
            using=self.SPARSE_VECTOR_NAME,
            query_filter=acl_filter,
            limit=candidate_limit,
            with_payload=True,
        )

        dense_list = [(str(p.id), float(p.score), p.payload or {}) for p in dense_resp.points]
        sparse_list = [(str(p.id), float(p.score), p.payload or {}) for p in sparse_resp.points]

        fused = reciprocal_rank_fusion([dense_list, sparse_list], k=60, limit=top_k)

        # Deduplicate by parent_id while preserving highest-scoring child chunk
        results: list[RetrievedChunk] = []
        seen_parents: set[str] = set()
        for point_id, rrf_score, payload in fused:
            parent_id = str(payload.get("parent_id", point_id))
            if parent_id in seen_parents:
                continue
            seen_parents.add(parent_id)
            results.append(
                RetrievedChunk(
                    chunk_id=str(payload.get("chunk_id", point_id)),
                    doc_id=str(payload.get("doc_id", "")),
                    parent_id=parent_id,
                    source=str(payload.get("source", "")),
                    child_text=str(payload.get("child_text", "")),
                    parent_text=str(payload.get("parent_text", "")),
                    score=round(rrf_score, 6),
                    metadata=dict(payload.get("metadata") or {}),
                )
            )
        return results

    def health_check(self) -> bool:
        try:
            self.client.get_collections()
            return True
        except Exception as exc:
            logger.warning(
                "Qdrant health check failed", extra={"extra_fields": {"error": str(exc)}}
            )
            return False
