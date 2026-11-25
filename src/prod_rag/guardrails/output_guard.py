"""Output Guardrails: Citation verification & lexical/contextual grounding score."""

from __future__ import annotations

import re
from dataclasses import dataclass

from prod_rag.models.schemas import RetrievedChunk

_WORD_RE = re.compile(r"[a-zA-Z0-9_]{3,}")
_CITATION_RE = re.compile(r"\[(\d+)\]")
_ABSTENTION_PHRASES = (
    "i do not have enough information",
    "not enough information in the provided documents",
    "cannot answer based on the provided",
)


@dataclass
class OutputCheckResult:
    answer: str
    abstained: bool
    grounding_score: float
    valid_citation_indices: list[int]


class OutputGuardrail:
    """Verifies inline citations and estimates grounding overlap against retrieved parent chunks."""

    @staticmethod
    def _strip_invalid_citations(answer: str, max_idx: int) -> str:
        def _replace(match: re.Match[str]) -> str:
            idx = int(match.group(1))
            return match.group(0) if 1 <= idx <= max_idx else ""

        cleaned = _CITATION_RE.sub(_replace, answer)
        cleaned = re.sub(r"[ \t]{2,}", " ", cleaned)
        cleaned = re.sub(r"[ \t]+([.,;:!?])", r"\1", cleaned)
        return cleaned.strip()

    def verify(self, answer: str, chunks: list[RetrievedChunk]) -> OutputCheckResult:
        lower = answer.lower()
        abstained = any(phrase in lower for phrase in _ABSTENTION_PHRASES) or not chunks
        if abstained:
            return OutputCheckResult(
                answer=answer,
                abstained=True,
                grounding_score=1.0,
                valid_citation_indices=[],
            )

        max_idx = len(chunks)
        cleaned_answer = self._strip_invalid_citations(answer, max_idx)
        found_indices = sorted(
            {int(m) for m in _CITATION_RE.findall(cleaned_answer) if 1 <= int(m) <= max_idx}
        )

        # Compute lexical grounding ratio (answer content words supported by retrieved chunks)
        context_tokens = {
            t.lower() for chunk in chunks for t in _WORD_RE.findall(chunk.parent_text)
        }
        answer_tokens = [t.lower() for t in _WORD_RE.findall(cleaned_answer)]
        if not answer_tokens:
            grounding_score = 0.0
        else:
            supported = sum(1 for t in answer_tokens if t in context_tokens)
            grounding_score = round(min(supported / len(answer_tokens), 1.0), 4)

        return OutputCheckResult(
            answer=cleaned_answer,
            abstained=False,
            grounding_score=grounding_score,
            valid_citation_indices=found_indices,
        )
