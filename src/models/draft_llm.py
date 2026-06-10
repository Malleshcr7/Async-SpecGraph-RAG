"""Lightweight draft model wrapper for speculative token drafting."""

from __future__ import annotations

from dataclasses import dataclass

from src.models.base import GeminiClient, tokens_from_text


@dataclass
class DraftBlock:
    tokens: list[str]
    logprobs: list[float]
    block_id: int
    raw_text: str


class DraftLLM:
    """Draft model M_d proposing K candidate tokens."""

    def __init__(self, model: str = "gemini-2.5-flash", temperature: float = 0.9) -> None:
        self.client = GeminiClient(model=model, temperature=temperature)
        self._block_counter = 0

    async def propose_block(
        self,
        query: str,
        accepted_prefix: str,
        k: int,
        history: str = "",
    ) -> DraftBlock:
        """Propose K draft tokens from query and accepted prefix."""
        prompt_parts = [
            "You are a draft assistant. Continue the answer concisely.",
            f"Question: {query}",
        ]
        if history:
            prompt_parts.append(f"History: {history}")
        if accepted_prefix:
            prompt_parts.append(f"Answer so far: {accepted_prefix}")
        prompt_parts.append(f"Continue with exactly {k} words:")

        prompt = "\n".join(prompt_parts)
        text, _ = await self.client.generate_text(
            prompt,
            max_output_tokens=k * 4,
        )

        tokens, probs = tokens_from_text(text, k)

        self._block_counter += 1
        return DraftBlock(
            tokens=tokens,
            logprobs=probs,
            block_id=self._block_counter,
            raw_text=text,
        )
