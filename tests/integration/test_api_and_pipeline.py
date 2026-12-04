"""End-to-end integration tests for FastAPI endpoints, ACL isolation, GDPR delete, and eval gate."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from prod_rag.api.main import create_app
from prod_rag.config import Settings
from prod_rag.evaluation.runner import run_evaluation

ADMIN_HEADERS = {"X-API-Key": "dev-admin-key"}
ENG_HEADERS = {"X-API-Key": "dev-eng-key"}
BETA_HEADERS = {"X-API-Key": "dev-beta-key"}


def test_health_endpoints(client: TestClient) -> None:
    live = client.get("/health/live")
    assert live.status_code == 200
    assert live.json()["status"] == "alive"

    ready = client.get("/health/ready")
    assert ready.status_code == 200
    body = ready.json()
    assert body["status"] == "ready"
    assert all(body["checks"].values())


def test_auth_rejects_missing_key(client: TestClient) -> None:
    resp = client.post("/v1/query", json={"question": "Hello"})
    assert resp.status_code == 401


def test_ingest_dedup_acl_isolation_cache_and_gdpr_delete(client: TestClient) -> None:
    # 1. Ingest HR-only document under tenant 'acme'
    hr_payload = {
        "doc_id": "hr-comp-2026",
        "source": "hr_compensation.md",
        "content": "Executive bonus pool for 2026 is capped at 25 percent of base salary.",
        "access_roles": ["hr"],
    }
    r1 = client.post("/v1/ingest", headers=ADMIN_HEADERS, json=hr_payload)
    assert r1.status_code == 200
    assert r1.json()["status"] == "INDEXED"

    # 2. Re-ingesting identical content is skipped via SHA-256 deduplication
    r2 = client.post("/v1/ingest", headers=ADMIN_HEADERS, json=hr_payload)
    assert r2.status_code == 200
    assert r2.json()["status"] == "SKIPPED_UNCHANGED"

    # 3. Acme Admin (has 'hr' role) CAN retrieve the answer
    q_admin = client.post(
        "/v1/query",
        headers=ADMIN_HEADERS,
        json={"question": "What is the 2026 executive bonus pool cap?"},
    )
    assert q_admin.status_code == 200
    data_admin = q_admin.json()
    assert data_admin["abstained"] is False
    assert "25 percent" in data_admin["answer"]
    assert data_admin["metadata"]["cache_hit"] is False

    # 4. Repeat query hits tenant-scoped cache
    q_cached = client.post(
        "/v1/query",
        headers=ADMIN_HEADERS,
        json={"question": "What is the 2026 executive bonus pool cap?"},
    )
    assert q_cached.status_code == 200
    assert q_cached.json()["metadata"]["cache_hit"] is True

    # 5. Acme Engineer (only 'engineering' role, NOT 'hr') MUST NOT retrieve HR doc
    q_eng = client.post(
        "/v1/query",
        headers=ENG_HEADERS,
        json={"question": "What is the 2026 executive bonus pool cap?"},
    )
    assert q_eng.status_code == 200
    assert q_eng.json()["abstained"] is True

    # 6. Beta Corp tenant MUST NOT retrieve Acme doc
    q_beta = client.post(
        "/v1/query",
        headers=BETA_HEADERS,
        json={"question": "What is the 2026 executive bonus pool cap?"},
    )
    assert q_beta.status_code == 200
    assert q_beta.json()["abstained"] is True

    # 7. Streaming SSE endpoint works
    stream_resp = client.post(
        "/v1/query/stream",
        headers=ADMIN_HEADERS,
        json={"question": "What is the 2026 executive bonus pool cap?"},
    )
    assert stream_resp.status_code == 200
    assert "text/event-stream" in stream_resp.headers["content-type"]
    import json as _json

    stream_events = [
        _json.loads(line.removeprefix("data: "))
        for line in stream_resp.text.splitlines()
        if line.startswith("data: ")
    ]
    streamed_text = "".join(e["content"] for e in stream_events if e.get("type") == "token")
    assert "25 percent" in streamed_text
    done_events = [e for e in stream_events if e.get("type") == "done"]
    assert len(done_events) == 1
    assert "grounding_score" in done_events[0]
    assert done_events[0]["abstained"] is False

    # Usage logs are persisted in DynamoDB store for both query and stream
    assert len(client.app.state.container.db.list_usage("acme")) >= 2  # type: ignore[attr-defined]

    # 8. Feedback persists to DynamoDB store
    fb = client.post(
        "/v1/feedback",
        headers=ADMIN_HEADERS,
        json={
            "request_id": data_admin["metadata"]["request_id"],
            "question": "What is the 2026 executive bonus pool cap?",
            "answer": data_admin["answer"],
            "rating": "up",
            "comment": "Accurate citation",
        },
    )
    assert fb.status_code == 200
    assert len(client.get("/v1/feedback", headers=ADMIN_HEADERS).json()) == 1

    # 9. GDPR hard delete removes document from Qdrant and invalidates cache
    del_resp = client.delete("/v1/documents/hr-comp-2026", headers=ADMIN_HEADERS)
    assert del_resp.status_code == 200
    doc_status = client.get("/v1/documents/hr-comp-2026", headers=ADMIN_HEADERS).json()
    assert doc_status["status"] == "DELETED"

    q_after_delete = client.post(
        "/v1/query",
        headers=ADMIN_HEADERS,
        json={"question": "What is the 2026 executive bonus pool cap?"},
    )
    assert q_after_delete.json()["abstained"] is True


def test_zero_downtime_alias_switch_requires_admin(client: TestClient) -> None:
    forbidden = client.post(
        "/v1/index/alias",
        headers=ENG_HEADERS,
        json={"alias_name": "docs_active", "target_collection": "docs_v2"},
    )
    assert forbidden.status_code == 403

    ok = client.post(
        "/v1/index/alias",
        headers=ADMIN_HEADERS,
        json={"alias_name": "docs_active", "target_collection": "docs_v2"},
    )
    assert ok.status_code == 200
    assert ok.json()["target_collection"] == "docs_v2"


@pytest.mark.asyncio
async def test_golden_dataset_evaluation_gate() -> None:
    repo_root = Path(__file__).resolve().parents[2]
    summary = await run_evaluation(
        dataset_path=repo_root / "evals" / "golden_dataset.json",
        docs_dir=repo_root / "evals" / "sample_docs",
    )
    assert summary.total_cases == 6
    assert summary.hit_rate_at_5 >= 0.80
    assert summary.mrr_at_5 >= 0.70
    assert summary.faithfulness >= 0.75


def test_prod_mode_rejects_default_dev_api_key() -> None:
    prod_settings = Settings(
        app_env="prod",
        llm_gateway_mode="offline",
        qdrant_url=":memory:",
        dynamodb_mode="memory",
        redis_url="",
    )
    app = create_app(prod_settings)
    with TestClient(app) as prod_client:
        resp = prod_client.post(
            "/v1/query",
            headers=ADMIN_HEADERS,
            json={"question": "What is our disaster recovery RTO?"},
        )
        assert resp.status_code == 401


def test_ingest_empty_file_returns_400(client: TestClient) -> None:
    resp = client.post(
        "/v1/ingest/file",
        headers=ADMIN_HEADERS,
        files={"file": ("empty_scan.txt", b"   \n\t  ", "text/plain")},
        data={"access_roles": "engineering"},
    )
    assert resp.status_code == 400
    assert resp.json()["title"] == "EMPTY_DOCUMENT"


def test_two_phase_session_caching_shared_with_stream_and_user_isolation(
    client: TestClient,
) -> None:
    import json as _json

    r_in = client.post(
        "/v1/ingest",
        headers=ADMIN_HEADERS,
        json={
            "doc_id": "dr-rto-1",
            "source": "dr.md",
            "content": "Disaster recovery RTO is 30 minutes and RPO is 24 hours.",
            "access_roles": ["engineering"],
        },
    )
    assert r_in.status_code == 200

    # Turn 1 in session s-1 -> populates both Phase 1 & Phase 2 cache
    q1 = client.post(
        "/v1/query",
        headers=ADMIN_HEADERS,
        json={"question": "What is our disaster recovery RTO?", "session_id": "s-1"},
    )
    assert q1.status_code == 200
    assert q1.json()["abstained"] is False
    assert q1.json()["metadata"]["cache_hit"] is False

    # Turn 1 in a new session s-2 with different casing/punctuation -> Phase 1 hit!
    q2 = client.post(
        "/v1/query",
        headers=ADMIN_HEADERS,
        json={"question": "what is our disaster recovery rto", "session_id": "s-2"},
    )
    assert q2.status_code == 200
    assert q2.json()["metadata"]["cache_hit"] is True
    # History is still appended on cache hits so follow-ups have context
    s2_history = client.app.state.container.cache.get_history("acme", "s-2")  # type: ignore[attr-defined]
    assert len(s2_history) == 2

    # Turn 2 in s-1 (non-empty history) -> Phase 2 post-rewrite cache hit!
    q3 = client.post(
        "/v1/query",
        headers=ADMIN_HEADERS,
        json={"question": "What is our disaster recovery RTO?", "session_id": "s-1"},
    )
    assert q3.status_code == 200
    assert q3.json()["metadata"]["cache_hit"] is True

    # /v1/query/stream shares the exact same Two-Phase cache
    stream_resp = client.post(
        "/v1/query/stream",
        headers=ADMIN_HEADERS,
        json={"question": "What is our disaster recovery RTO?", "session_id": "s-1"},
    )
    assert stream_resp.status_code == 200
    done_events = [
        _json.loads(line.removeprefix("data: "))
        for line in stream_resp.text.splitlines()
        if line.startswith("data: ")
        and _json.loads(line.removeprefix("data: ")).get("type") == "done"
    ]
    assert len(done_events) == 1
    assert done_events[0]["cache_hit"] is True

    # Different user_id in same tenant (eng-1 vs admin-1) does NOT share user-isolated cache
    q_other_user = client.post(
        "/v1/query",
        headers=ENG_HEADERS,
        json={"question": "What is our disaster recovery RTO?", "session_id": "s-eng"},
    )
    assert q_other_user.status_code == 200
    assert q_other_user.json()["metadata"]["cache_hit"] is False


def test_negative_cache_and_alias_swap_invalidation(client: TestClient) -> None:
    # Off-topic question abstains and is negative-cached
    q_miss = client.post(
        "/v1/query",
        headers=ADMIN_HEADERS,
        json={"question": "What is our Mars colony launch window?", "session_id": "neg-1"},
    )
    assert q_miss.status_code == 200
    assert q_miss.json()["abstained"] is True
    assert q_miss.json()["metadata"]["cache_hit"] is False

    q_neg_hit = client.post(
        "/v1/query",
        headers=ADMIN_HEADERS,
        json={"question": "What is our Mars colony launch window?", "session_id": "neg-2"},
    )
    assert q_neg_hit.status_code == 200
    assert q_neg_hit.json()["abstained"] is True
    assert q_neg_hit.json()["metadata"]["cache_hit"] is True

    # Uploading a document covering that topic invalidates the negative cache immediately
    r_in = client.post(
        "/v1/ingest",
        headers=ADMIN_HEADERS,
        json={
            "doc_id": "mars-1",
            "source": "mars.md",
            "content": "The Mars colony launch window opens in November 2028.",
            "access_roles": ["engineering"],
        },
    )
    assert r_in.status_code == 200

    q_after_ingest = client.post(
        "/v1/query",
        headers=ADMIN_HEADERS,
        json={"question": "What is our Mars colony launch window?", "session_id": "neg-3"},
    )
    assert q_after_ingest.status_code == 200
    assert q_after_ingest.json()["abstained"] is False
    assert q_after_ingest.json()["metadata"]["cache_hit"] is False
    assert "2028" in q_after_ingest.json()["answer"]

    # Zero-downtime alias swap changes collection namespace and misses old collection cache
    swap = client.post(
        "/v1/index/alias",
        headers=ADMIN_HEADERS,
        json={"alias_name": "docs_active", "target_collection": "docs_v2"},
    )
    assert swap.status_code == 200
    q_after_swap = client.post(
        "/v1/query",
        headers=ADMIN_HEADERS,
        json={"question": "What is our Mars colony launch window?", "session_id": "neg-4"},
    )
    assert q_after_swap.status_code == 200
    assert q_after_swap.json()["metadata"]["cache_hit"] is False


def test_stage_timings_ttft_and_abstention_export(client: TestClient, tmp_path: Path) -> None:
    import json as _json

    from prod_rag.evaluation.runner import export_abstentions_to_golden

    # Ingest a document and run a streaming query to verify stage_timings & ttft_ms
    r_in = client.post(
        "/v1/ingest",
        headers=ADMIN_HEADERS,
        json={
            "doc_id": "obs-doc-1",
            "source": "observability.md",
            "content": "CloudWatch tracks abstention rates and SSE time-to-first-token latency.",
            "access_roles": ["engineering"],
        },
    )
    assert r_in.status_code == 200

    q_ok = client.post(
        "/v1/query",
        headers=ADMIN_HEADERS,
        json={"question": "What does CloudWatch track?", "use_cache": False},
    )
    assert q_ok.status_code == 200
    meta = q_ok.json()["metadata"]
    assert "stage_timings" in meta
    assert meta["stage_timings"]["retrieve_ms"] >= 0.0
    assert meta["grader_skipped"] is False

    stream_resp = client.post(
        "/v1/query/stream",
        headers=ADMIN_HEADERS,
        json={"question": "What does CloudWatch track?", "use_cache": False},
    )
    assert stream_resp.status_code == 200
    done_events = [
        _json.loads(line.removeprefix("data: "))
        for line in stream_resp.text.splitlines()
        if line.startswith("data: ")
        and _json.loads(line.removeprefix("data: ")).get("type") == "done"
    ]
    assert len(done_events) == 1
    assert isinstance(done_events[0]["ttft_ms"], float)
    assert done_events[0]["ttft_ms"] >= 0.0

    # Trigger two identical abstentions and verify DynamoDB logging + deduplicated golden export
    for _ in range(2):
        q_abs = client.post(
            "/v1/query",
            headers=ADMIN_HEADERS,
            json={"question": "What is the Jupiter orbital fuel budget?", "use_cache": False},
        )
        assert q_abs.status_code == 200
        assert q_abs.json()["abstained"] is True

    db = client.app.state.container.db  # type: ignore[union-attr]
    abstentions = db.list_abstentions("acme")
    assert len(abstentions) >= 2
    assert all(rec.abstained is True for rec in abstentions)
    assert any(
        rec.abstained_question == "What is the Jupiter orbital fuel budget?"
        and rec.rewritten_query
        and rec.abstention_reason in ("no_chunks", "grade_failed", "output_guard")
        for rec in abstentions
    )

    export_file = tmp_path / "abstentions_golden.json"
    count = export_abstentions_to_golden(db, "acme", export_file)
    assert count >= 1
    exported = _json.loads(export_file.read_text(encoding="utf-8"))
    jupiter_rows = [
        row for row in exported if row["question"] == "What is the Jupiter orbital fuel budget?"
    ]
    assert len(jupiter_rows) == 1
    assert "TODO_CORPUS_GAP" in jupiter_rows[0]["reference_answer"]


@pytest.mark.asyncio
async def test_rerank_short_circuit_skips_llm_grader() -> None:
    from prod_rag.api.deps import AppContainer
    from prod_rag.config import Settings
    from prod_rag.models.schemas import RetrievedChunk, TenantContext

    cfg = Settings(
        app_env="test",
        llm_gateway_mode="offline",
        qdrant_url=":memory:",
        dynamodb_mode="memory",
        redis_url="",
        rerank_skip_grade_threshold=0.80,
    )
    container = AppContainer.build(cfg)
    chunk = RetrievedChunk(
        chunk_id="c1",
        doc_id="d1",
        parent_id="p1",
        source="doc.md",
        child_text="RTO is 30 minutes.",
        parent_text="RTO is 30 minutes.",
        score=0.9,
        rerank_score=0.92,
    )
    grade_out = await container.pipeline._node_grade(
        {
            "rewritten_query": "What is RTO?",
            "retrieved_chunks": [chunk],
            "reranker_used": True,
            "attempt": 0,
            "tenant": TenantContext(tenant_id="acme", user_id="u1", roles=["engineering"]),
        }
    )
    assert grade_out["docs_relevant"] is True
    assert grade_out["grader_skipped"] is True
