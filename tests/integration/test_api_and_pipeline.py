"""End-to-end integration tests for FastAPI endpoints, ACL isolation, GDPR delete, and eval gate."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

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

    streamed_text = "".join(
        _json.loads(line.removeprefix("data: "))["content"]
        for line in stream_resp.text.splitlines()
        if line.startswith("data: ")
        and _json.loads(line.removeprefix("data: ")).get("type") == "token"
    )
    assert "25 percent" in streamed_text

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
