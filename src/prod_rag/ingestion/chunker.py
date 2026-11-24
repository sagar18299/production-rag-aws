"""Parent-Child (Small-to-Big) chunker with deterministic SHA-256 chunk IDs."""

from __future__ import annotations

import hashlib
import uuid

from prod_rag.models.schemas import DocumentChunk, RawDocument


def _split_text(text: str, chunk_size: int, overlap: int) -> list[str]:
    """Split text along paragraph/sentence boundaries with overlap."""
    cleaned = text.strip()
    if not cleaned:
        return []
    if len(cleaned) <= chunk_size:
        return [cleaned]

    chunks: list[str] = []
    start = 0
    step = max(chunk_size - overlap, 1)
    while start < len(cleaned):
        end = min(start + chunk_size, len(cleaned))
        if end < len(cleaned):
            # Prefer breaking on paragraph, newline, or sentence boundary
            for sep in ("\n\n", "\n", ". ", " "):
                boundary = cleaned.rfind(sep, start + chunk_size // 2, end)
                if boundary != -1:
                    end = boundary + len(sep)
                    break
        piece = cleaned[start:end].strip()
        if piece:
            chunks.append(piece)
        if end >= len(cleaned):
            break
        start = max(end - overlap, start + step // 2)
    return chunks


def deterministic_uuid(namespace_str: str) -> str:
    """Create a deterministic UUIDv5-compatible ID from a string for idempotent Qdrant upserts."""
    digest = hashlib.sha256(namespace_str.encode("utf-8")).digest()[:16]
    return str(uuid.UUID(bytes=digest))


class ParentChildChunker:
    """Produces small child chunks for sharp retrieval linked to large parent chunks for LLM context."""

    def __init__(
        self,
        *,
        child_size: int = 350,
        child_overlap: int = 50,
        parent_size: int = 1200,
        parent_overlap: int = 120,
    ) -> None:
        self.child_size = child_size
        self.child_overlap = child_overlap
        self.parent_size = parent_size
        self.parent_overlap = parent_overlap

    def chunk_document(self, doc: RawDocument) -> list[DocumentChunk]:
        doc_sha = hashlib.sha256(doc.content.encode("utf-8")).hexdigest()
        parents = _split_text(doc.content, self.parent_size, self.parent_overlap)
        results: list[DocumentChunk] = []
        chunk_idx = 0

        for p_idx, parent_text in enumerate(parents):
            parent_id = deterministic_uuid(
                f"{doc.tenant_id}:{doc.doc_id}:parent:{p_idx}:{doc_sha[:12]}"
            )
            children = _split_text(parent_text, self.child_size, self.child_overlap)
            for c_idx, child_text in enumerate(children):
                chunk_id = deterministic_uuid(
                    f"{doc.tenant_id}:{doc.doc_id}:p{p_idx}:c{c_idx}:{doc_sha[:12]}"
                )
                results.append(
                    DocumentChunk(
                        chunk_id=chunk_id,
                        doc_id=doc.doc_id,
                        parent_id=parent_id,
                        child_text=child_text,
                        parent_text=parent_text,
                        source=doc.source,
                        chunk_index=chunk_idx,
                        content_sha256=doc_sha,
                        tenant_id=doc.tenant_id,
                        access_roles=doc.access_roles,
                        metadata=doc.metadata,
                    )
                )
                chunk_idx += 1
        return results
