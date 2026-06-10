"""Target model wrapper for grounded verification."""

from __future__ import annotations

from src.models.base import GeminiClient


class TargetLLM:
    """Target model M_t verifying drafts with dynamic graph context."""

    def __init__(self, model: str = "gemini-2.5-flash", temperature: float = 0.2) -> None:
        self.client = GeminiClient(model=model, temperature=temperature)

    def _system_instruction(self, graph_context: str) -> str:
        base = (
            "You are a grounded assistant. Answer using the provided knowledge graph facts. "
            "If facts are incomplete, use general knowledge but prefer graph facts."
        )
        if graph_context:
            return f"{base}\n\n{graph_context}"
        return base

    async def score_single_token(
        self,
        query: str,
        accepted_prefix: str,
        token: str,
        graph_context: str = "",
    ) -> float:
        """Score P_t(token | prefix, C_graph) for one draft token."""
        prompt = f"Question: {query}\nAnswer:"
        if accepted_prefix:
            prompt += f" {accepted_prefix}"
        return await self.client.score_token_at_position(
            prompt,
            token,
            system_instruction=self._system_instruction(graph_context),
        )

    async def get_token_probs(
        self,
        query: str,
        accepted_prefix: str,
        draft_tokens: list[str],
        graph_context: str = "",
    ) -> list[float]:
        """Compute P_t(x_j | prefix, C_graph) for each draft token."""
        prompt = f"Question: {query}\nAnswer:"
        if accepted_prefix:
            prompt += f" {accepted_prefix}"

        full_prefix = prompt
        probs: list[float] = []

        for token in draft_tokens:
            prob = await self.client.score_token_at_position(
                full_prefix,
                token,
                system_instruction=self._system_instruction(graph_context),
            )
            probs.append(prob)
            full_prefix = full_prefix + (" " if not full_prefix.endswith(" ") else "") + token

        return probs

    async def generate(
        self,
        query: str,
        graph_context: str = "",
        max_tokens: int = 256,
    ) -> str:
        """Standard sequential generation with full graph context."""
        prompt = f"Question: {query}\nAnswer:"
        text, _ = await self.client.generate_text(
            prompt,
            system_instruction=self._system_instruction(graph_context),
            max_output_tokens=max_tokens,
        )
        return text.strip()

    async def sample_token(
        self,
        query: str,
        accepted_prefix: str,
        graph_context: str = "",
    ) -> str:
        """Sample a single token from target model."""
        prompt = f"Question: {query}\nAnswer:"
        if accepted_prefix:
            prompt += f" {accepted_prefix}"
        prompt += " "

        return await self.client.generate_next_token(
            prompt,
            system_instruction=self._system_instruction(graph_context),
        )
