"""Input Guardrails: Prompt injection detection, PII redaction, and optional AWS Bedrock Guardrails."""

from __future__ import annotations

import re
from dataclasses import dataclass

import boto3

from prod_rag.config import Settings
from prod_rag.exceptions import GuardrailViolationError
from prod_rag.logging_config import get_logger

logger = get_logger(__name__)

_INJECTION_PATTERNS = [
    re.compile(r"ignore\s+(all\s+)?(previous|prior|above)\s+instructions", re.I),
    re.compile(r"disregard\s+(the\s+)?system\s+prompt", re.I),
    re.compile(r"reveal\s+(your\s+)?(system\s+prompt|hidden\s+instructions|api\s+keys?)", re.I),
    re.compile(r"you\s+are\s+now\s+(dan|unrestricted|jailbroken)", re.I),
    re.compile(r"override\s+safety\s+(rules|guardrails)", re.I),
]

_PII_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("[REDACTED_EMAIL]", re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")),
    ("[REDACTED_SSN]", re.compile(r"\b\d{3}-\d{2}-\d{4}\b")),
    ("[REDACTED_PHONE]", re.compile(r"\b(?:\+1[-.\s]?)?\(?\d{3}\)?[-.\s]\d{3}[-.\s]\d{4}\b")),
    ("[REDACTED_AWS_KEY]", re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b")),
]


@dataclass
class GuardrailResult:
    sanitized_text: str
    pii_redacted: bool = False
    bedrock_checked: bool = False


class InputGuardrail:
    """Defense-in-depth input validation combining local regex checks and AWS Bedrock Guardrails."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    def redact_pii(self, text: str) -> tuple[str, bool]:
        redacted = False
        cleaned = text
        for replacement, pattern in _PII_PATTERNS:
            new_text, count = pattern.subn(replacement, cleaned)
            if count > 0:
                redacted = True
                cleaned = new_text
        return cleaned, redacted

    def check_prompt_injection(self, text: str) -> None:
        for pattern in _INJECTION_PATTERNS:
            if pattern.search(text):
                raise GuardrailViolationError(
                    "Request blocked by input safety guardrail (suspected prompt injection).",
                    details={"rule": "prompt_injection"},
                )

    def _apply_bedrock_guardrail(self, text: str) -> str:
        if not self.settings.bedrock_guardrail_id:
            return text
        try:
            client = boto3.client("bedrock-runtime", region_name=self.settings.aws_region)
            resp = client.apply_guardrail(
                guardrailIdentifier=self.settings.bedrock_guardrail_id,
                guardrailVersion=self.settings.bedrock_guardrail_version,
                source="INPUT",
                content=[{"text": {"text": text}}],
            )
            if resp.get("action") == "GUARDRAIL_INTERVENED":
                raise GuardrailViolationError(
                    "Request blocked by AWS Bedrock Guardrails.",
                    details={"action": "GUARDRAIL_INTERVENED"},
                )
            outputs = resp.get("outputs", [])
            if outputs and "text" in outputs[0]:
                return str(outputs[0]["text"])
        except GuardrailViolationError:
            raise
        except Exception as exc:
            logger.warning(
                "Bedrock Guardrail API unavailable; continuing with local guards",
                extra={"extra_fields": {"error": str(exc)}},
            )
        return text

    def validate(self, text: str) -> GuardrailResult:
        self.check_prompt_injection(text)
        sanitized, pii_redacted = self.redact_pii(text)
        bedrock_checked = bool(self.settings.bedrock_guardrail_id)
        if bedrock_checked:
            sanitized = self._apply_bedrock_guardrail(sanitized)
        return GuardrailResult(
            sanitized_text=sanitized,
            pii_redacted=pii_redacted,
            bedrock_checked=bedrock_checked,
        )
