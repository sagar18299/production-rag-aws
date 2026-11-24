"""Shared pytest fixtures for unit and integration tests."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from prod_rag.api.main import create_app
from prod_rag.config import Settings


@pytest.fixture
def test_settings() -> Settings:
    return Settings(
        app_env="test",
        llm_gateway_mode="offline",
        qdrant_url=":memory:",
        dynamodb_mode="memory",
        redis_url="",
        rate_limit_requests_per_minute=100,
    )


@pytest.fixture
def client(test_settings: Settings) -> TestClient:
    app = create_app(test_settings)
    with TestClient(app) as c:
        yield c
