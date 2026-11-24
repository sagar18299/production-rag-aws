"""Hybrid embedding generator: Dense (Bedrock Titan v2 via Gateway) + Sparse (BM25-style TF)."""

from __future__ import annotations

import hashlib
import math
import re
from collections import Counter
from dataclasses import dataclass

from prod_rag.gateway.llm_client import LLMGatewayClient

_WORD_RE = re.compile(r"[a-zA-Z0-9_]+")
_SPARSE_VOCAB_SIZE = 1_000_003
_STOPWORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "for",
        "from",
        "has",
        "he",
        "in",
        "is",
        "it",
        "its",
        "of",
        "on",
        "that",
        "the",
        "to",
        "was",
        "were",
        "will",
        "with",
        "this",
        "these",
        "those",
    }
)


@dataclass
class SparseVectorData:
    indices: list[int]
    values: list[float]


def compute_sparse_vector(text: str) -> SparseVectorData:
    """Compute a BM25-style term-frequency sparse vector for lexical/exact-term search."""
    tokens = [
        t.lower() for t in _WORD_RE.findall(text) if len(t) > 1 and t.lower() not in _STOPWORDS
    ]
    if not tokens:
        return SparseVectorData(indices=[0], values=[0.0])

    counts = Counter(tokens)
    k1 = 1.5
    index_weights: dict[int, float] = {}
    for term, tf in counts.items():
        # Sublinear BM25-like TF saturation
        weight = (tf * (k1 + 1.0)) / (tf + k1)
        idx = (
            int.from_bytes(hashlib.blake2b(term.encode("utf-8"), digest_size=4).digest(), "big")
            % _SPARSE_VOCAB_SIZE
        )
        index_weights[idx] = index_weights.get(idx, 0.0) + weight

    # L2 normalize sparse vector
    norm = math.sqrt(sum(v * v for v in index_weights.values())) or 1.0
    sorted_items = sorted(index_weights.items())
    return SparseVectorData(
        indices=[i for i, _ in sorted_items],
        values=[round(v / norm, 6) for _, v in sorted_items],
    )


class HybridEmbedder:
    """Produces both dense semantic embeddings (via LiteLLM/Bedrock) and sparse lexical vectors."""

    def __init__(self, gateway: LLMGatewayClient) -> None:
        self.gateway = gateway

    async def embed_documents(
        self, texts: list[str]
    ) -> tuple[list[list[float]], list[SparseVectorData]]:
        dense = await self.gateway.embed_texts(texts)
        sparse = [compute_sparse_vector(t) for t in texts]
        return dense, sparse

    async def embed_query(self, query: str) -> tuple[list[float], SparseVectorData]:
        dense_list = await self.gateway.embed_texts([query])
        return dense_list[0], compute_sparse_vector(query)
