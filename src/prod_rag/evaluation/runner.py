"""CLI & CI Evaluation Gate runner against a Golden Dataset + DynamoDB feedback exporter."""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path
from typing import Any

from prod_rag.api.deps import AppContainer
from prod_rag.config import Settings
from prod_rag.evaluation.metrics import (
    EvalSummary,
    answer_relevancy,
    hit_rate_at_k,
    lexical_faithfulness,
    mean_reciprocal_rank,
    ndcg_at_k,
    recall_at_k,
)
from prod_rag.ingestion.loaders import load_directory
from prod_rag.models.schemas import QueryRequest, TenantContext
from prod_rag.storage.dynamodb_store import DynamoDBStore


async def run_evaluation(
    dataset_path: Path,
    docs_dir: Path,
    settings: Settings | None = None,
) -> EvalSummary:
    cfg = settings or Settings(
        app_env="test",
        llm_gateway_mode="offline",
        qdrant_url=":memory:",
        dynamodb_mode="memory",
        redis_url="",
    )
    container = AppContainer.build(cfg)
    tenant = TenantContext(
        tenant_id="eval-tenant", user_id="eval-bot", roles=["admin", "engineering"]
    )

    docs = load_directory(docs_dir, tenant_id=tenant.tenant_id, access_roles=["engineering"])
    for doc in docs:
        await container.ingestion.ingest_document(doc, async_mode=False)

    dataset: list[dict[str, Any]] = json.loads(dataset_path.read_text(encoding="utf-8"))
    hit_scores: list[float] = []
    recall_scores: list[float] = []
    mrr_scores: list[float] = []
    ndcg_scores: list[float] = []
    faith_scores: list[float] = []
    rel_scores: list[float] = []
    abstained_count = 0

    for case in dataset:
        question = str(case["question"])
        expected_docs = set(case["expected_doc_ids"])
        reference = str(case.get("reference_answer", ""))

        resp = await container.pipeline.run(
            QueryRequest(question=question, use_cache=False),
            tenant=tenant,
        )
        if resp.abstained:
            abstained_count += 1
        retrieved_ids = [c.doc_id for c in resp.citations]
        ctx_texts = [c.excerpt for c in resp.citations]

        hit_scores.append(hit_rate_at_k(retrieved_ids, expected_docs, k=5))
        recall_scores.append(recall_at_k(retrieved_ids, expected_docs, k=5))
        mrr_scores.append(mean_reciprocal_rank(retrieved_ids, expected_docs, k=5))
        ndcg_scores.append(ndcg_at_k(retrieved_ids, expected_docs, k=5))
        faith_scores.append(
            resp.grounding_score if resp.citations else lexical_faithfulness(resp.answer, ctx_texts)
        )
        rel_scores.append(answer_relevancy(resp.answer, reference))

    n = max(len(dataset), 1)
    return EvalSummary(
        total_cases=len(dataset),
        hit_rate_at_5=round(sum(hit_scores) / n, 4),
        recall_at_5=round(sum(recall_scores) / n, 4),
        mrr_at_5=round(sum(mrr_scores) / n, 4),
        ndcg_at_5=round(sum(ndcg_scores) / n, 4),
        faithfulness=round(sum(faith_scores) / n, 4),
        relevancy=round(sum(rel_scores) / n, 4),
        abstention_rate=round(abstained_count / n, 4),
    )


def export_negative_feedback_to_golden(db: DynamoDBStore, tenant_id: str, output_path: Path) -> int:
    """Export thumbs-down feedback records from DynamoDB into golden-dataset JSON format."""
    records = db.list_feedback(tenant_id, rating="down")
    exported = [
        {
            "question": r.question,
            "expected_doc_ids": r.expected_doc_ids,
            "reference_answer": f"TODO_REVIEW (user comment: {r.comment})",
            "source_feedback_id": r.feedback_id,
        }
        for r in records
    ]
    output_path.write_text(json.dumps(exported, indent=2), encoding="utf-8")
    return len(exported)


def export_abstentions_to_golden(db: DynamoDBStore, tenant_id: str, output_path: Path) -> int:
    """Export deduplicated abstained queries from DynamoDB into golden-dataset JSON for corpus-gap review."""
    records = db.list_abstentions(tenant_id)
    seen: set[tuple[str, str]] = set()
    exported: list[dict[str, Any]] = []
    for r in records:
        question = (r.abstained_question or "").strip()
        rewritten = (r.rewritten_query or "").strip()
        if not question:
            continue
        key = (question.lower(), rewritten.lower())
        if key in seen:
            continue
        seen.add(key)
        exported.append(
            {
                "question": question,
                "rewritten_query": rewritten,
                "expected_doc_ids": [],
                "reference_answer": f"TODO_CORPUS_GAP (reason: {r.abstention_reason or 'unknown'}, retries: {r.crag_retries})",
                "source_request_id": r.request_id,
            }
        )
    output_path.write_text(json.dumps(exported, indent=2), encoding="utf-8")
    return len(exported)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Production RAG Evaluation & CI Quality Gate.")
    parser.add_argument("--dataset", type=Path, default=Path("evals/golden_dataset.json"))
    parser.add_argument("--docs", type=Path, default=Path("evals/sample_docs"))
    parser.add_argument("--min-hit-rate", type=float, default=0.80)
    parser.add_argument("--min-mrr", type=float, default=0.70)
    parser.add_argument("--min-faithfulness", type=float, default=0.75)
    args = parser.parse_args()

    summary = asyncio.run(run_evaluation(args.dataset, args.docs))
    print(json.dumps(summary.__dict__, indent=2))

    failures: list[str] = []
    if summary.hit_rate_at_5 < args.min_hit_rate:
        failures.append(f"HitRate@5 {summary.hit_rate_at_5} < {args.min_hit_rate}")
    if summary.mrr_at_5 < args.min_mrr:
        failures.append(f"MRR@5 {summary.mrr_at_5} < {args.min_mrr}")
    if summary.faithfulness < args.min_faithfulness:
        failures.append(f"Faithfulness {summary.faithfulness} < {args.min_faithfulness}")

    if failures:
        print("CI EVALUATION GATE FAILED:", "; ".join(failures), file=sys.stderr)
        sys.exit(1)
    print("CI EVALUATION GATE PASSED.")


if __name__ == "__main__":
    main()
