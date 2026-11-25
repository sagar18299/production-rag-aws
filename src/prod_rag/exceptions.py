"""Custom domain exceptions for clean RFC-7807 HTTP error handling."""

from __future__ import annotations


class RAGError(Exception):
    """Base exception for the RAG application."""

    status_code: int = 500
    error_code: str = "INTERNAL_ERROR"

    def __init__(self, message: str, *, details: dict | None = None) -> None:
        super().__init__(message)
        self.message = message
        self.details = details or {}


class AuthenticationError(RAGError):
    status_code = 401
    error_code = "UNAUTHORIZED"


class AuthorizationError(RAGError):
    status_code = 403
    error_code = "FORBIDDEN"


class RateLimitExceededError(RAGError):
    status_code = 429
    error_code = "RATE_LIMIT_EXCEEDED"


class GuardrailViolationError(RAGError):
    status_code = 400
    error_code = "GUARDRAIL_VIOLATION"


class EmptyDocumentError(RAGError):
    status_code = 400
    error_code = "EMPTY_DOCUMENT"


class DocumentNotFoundError(RAGError):
    status_code = 404
    error_code = "DOCUMENT_NOT_FOUND"


class UpstreamGatewayError(RAGError):
    status_code = 502
    error_code = "LLM_GATEWAY_ERROR"
