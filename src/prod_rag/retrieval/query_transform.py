"""History-aware query rewriting using the cheap/fast model tier (`rag-fast`)."""

from __future__ import annotations

from prod_rag.config import Settings
from prod_rag.gateway.llm_client import LLMGatewayClient
from prod_rag.prompts.registry import PromptRegistry


class QueryTransformer:
    """Rewrites conversational follow-up queries into self-contained hybrid search queries."""

    def __init__(
        self,
        settings: Settings,
        gateway: LLMGatewayClient,
        prompts: PromptRegistry,
    ) -> None:
        self.settings = settings
        self.gateway = gateway
        self.prompts = prompts

    async def rewrite(
        self,
        question: str,
        history: list[dict[str, str]],
        *,
        attempt: int = 0,
    ) -> str:
        # Skip LLM call on first turn when no history exists (saves latency & cost)
        if not history and attempt == 0:
            return question.strip()

        tpl = self.prompts.get("query_rewrite")
        history_text = (
            "\n".join(f"{m['role']}: {m['content']}" for m in history[-6:])
            if history
            else "(no prior conversation)"
        )
        suffix = (
            "\nNote: The previous search returned weak results; broaden keywords slightly."
            if attempt > 0
            else ""
        )
        result = await self.gateway.chat_completion(
            system_prompt=tpl.system,
            user_prompt=tpl.render_user(history=history_text, question=question + suffix),
            model=self.settings.llm_fast_model,
            temperature=0.0,
            max_tokens=200,
        )
        rewritten = result.content.strip().strip('"').strip("'")
        return rewritten or question.strip()
