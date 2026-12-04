"""Retrieval metrics (HitRate@K, Recall@K, MRR, nDCG) and Generation metrics (Faithfulness, Relevancy)."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass

_WORD_RE = re.compile(r"[a-zA-Z0-9_]{3,}")


def hit_rate_at_k(retrieved_doc_ids: list[str], expected_doc_ids: set[str], k: int = 5) -> float:
    top_k = retrieved_doc_ids[:k]
    return 1.0 if any(doc_id in expected_doc_ids for doc_id in top_k) else 0.0


def recall_at_k(retrieved_doc_ids: list[str], expected_doc_ids: set[str], k: int = 5) -> float:
    if not expected_doc_ids:
        return 1.0
    found = set(retrieved_doc_ids[:k]) & expected_doc_ids
    return len(found) / len(expected_doc_ids)


def mean_reciprocal_rank(
    retrieved_doc_ids: list[str], expected_doc_ids: set[str], k: int = 5
) -> float:
    for rank, doc_id in enumerate(retrieved_doc_ids[:k], start=1):
        if doc_id in expected_doc_ids:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(retrieved_doc_ids: list[str], expected_doc_ids: set[str], k: int = 5) -> float:
    if not expected_doc_ids:
        return 1.0
    dcg = 0.0
    seen: set[str] = set()
    for rank, doc_id in enumerate(retrieved_doc_ids[:k], start=1):
        if doc_id in expected_doc_ids and doc_id not in seen:
            dcg += 1.0 / math.log2(rank + 1)
            seen.add(doc_id)
    ideal_hits = min(len(expected_doc_ids), k)
    idcg = sum(1.0 / math.log2(r + 1) for r in range(1, ideal_hits + 1))
    return (dcg / idcg) if idcg > 0 else 0.0


def lexical_faithfulness(answer: str, context_texts: list[str]) -> float:
    """Measure fraction of answer content terms supported by retrieved context."""
    answer_terms = [t.lower() for t in _WORD_RE.findall(answer)]
    if not answer_terms:
        return 0.0
    ctx_terms = {t.lower() for text in context_texts for t in _WORD_RE.findall(text)}
    supported = sum(1 for t in answer_terms if t in ctx_terms)
    return round(supported / len(answer_terms), 4)


def answer_relevancy(answer: str, reference_answer: str) -> float:
    """Token F1 overlap between generated answer and golden reference answer."""
    a_terms = {t.lower() for t in _WORD_RE.findall(answer)}
    r_terms = {t.lower() for t in _WORD_RE.findall(reference_answer)}
    if not a_terms or not r_terms:
        return 0.0
    overlap = len(a_terms & r_terms)
    if overlap == 0:
        return 0.0
    precision = overlap / len(a_terms)
    recall = overlap / len(r_terms)
    return round(2 * precision * recall / (precision + recall), 4)


@dataclass
class EvalSummary:
    total_cases: int
    hit_rate_at_5: float
    recall_at_5: float
    mrr_at_5: float
    ndcg_at_5: float
    faithfulness: float
    relevancy: float
    abstention_rate: float = 0.0
