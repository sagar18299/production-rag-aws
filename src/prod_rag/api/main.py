"""FastAPI entrypoint with lifespan wiring, correlation ID middleware, and RFC-7807 error handling."""

from __future__ import annotations

import time
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

import uvicorn
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from prod_rag.api.deps import AppContainer
from prod_rag.api.routes import health, ingest, query
from prod_rag.config import Settings, get_settings
from prod_rag.exceptions import RAGError
from prod_rag.logging_config import configure_logging, get_logger, request_id_ctx

logger = get_logger(__name__)


def create_app(settings: Settings | None = None) -> FastAPI:
    cfg = settings or get_settings()
    configure_logging(cfg.log_level)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        app.state.container = AppContainer.build(cfg)
        logger.info(
            "RAG API started",
            extra={
                "extra_fields": {
                    "env": cfg.app_env,
                    "gateway_mode": cfg.llm_gateway_mode,
                    "qdrant_url": cfg.qdrant_url,
                    "dynamodb_mode": cfg.dynamodb_mode,
                }
            },
        )
        yield
        await app.state.container.aclose()
        logger.info("RAG API shutting down")

    app = FastAPI(
        title="Production-Grade RAG API (AWS Bedrock + LiteLLM + Qdrant + DynamoDB)",
        version="0.1.0",
        lifespan=lifespan,
    )

    origins = cfg.parsed_cors_origins()
    app.add_middleware(
        CORSMiddleware,
        allow_origins=origins,
        allow_credentials="*" not in origins,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.middleware("http")
    async def correlation_and_timing_middleware(request: Request, call_next):
        req_id = request.headers.get("X-Request-ID") or f"req-{uuid.uuid4().hex[:12]}"
        request_id_ctx.set(req_id)
        start = time.perf_counter()
        response = await call_next(request)
        elapsed_ms = round((time.perf_counter() - start) * 1000, 2)
        response.headers["X-Request-ID"] = req_id
        response.headers["X-Response-Time-Ms"] = str(elapsed_ms)
        logger.info(
            "HTTP request completed",
            extra={
                "extra_fields": {
                    "method": request.method,
                    "path": request.url.path,
                    "status_code": response.status_code,
                    "latency_ms": elapsed_ms,
                }
            },
        )
        return response

    @app.exception_handler(RAGError)
    async def rag_error_handler(_request: Request, exc: RAGError) -> JSONResponse:
        return JSONResponse(
            status_code=exc.status_code,
            content={
                "type": f"https://errors.prod-rag.internal/{exc.error_code.lower()}",
                "title": exc.error_code,
                "status": exc.status_code,
                "detail": exc.message,
                "request_id": request_id_ctx.get(),
                "details": exc.details,
            },
        )

    app.include_router(health.router)
    app.include_router(ingest.router)
    app.include_router(query.router)
    return app


app = create_app()


def run() -> None:
    cfg = get_settings()
    uvicorn.run(
        "prod_rag.api.main:app", host=cfg.api_host, port=cfg.api_port, reload=cfg.app_env == "dev"
    )
