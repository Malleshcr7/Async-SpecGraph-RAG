"""Shared Gemini client and logprob helpers."""

from __future__ import annotations

import os
import re
from typing import Any

from google import genai
from google.genai import types


class GeminiClient:
    """Thin wrapper around google-genai Client."""

    def __init__(
        self,
        model: str,
        temperature: float = 0.7,
        api_key: str | None = None,
    ) -> None:
        key = api_key or os.environ.get("GOOGLE_API_KEY") or os.environ.get("GEMINI_API_KEY")
        if not key:
            raise EnvironmentError(
                "GOOGLE_API_KEY or GEMINI_API_KEY environment variable is required"
            )
        self.client = genai.Client(api_key=key)
        self.model = model
        self.temperature = temperature

    def _build_config(
        self,
        max_output_tokens: int = 256,
        response_logprobs: bool = False,
        logprobs: int | None = None,
    ) -> types.GenerateContentConfig:
        kwargs: dict[str, Any] = {
            "temperature": self.temperature,
            "max_output_tokens": max_output_tokens,
        }
        if response_logprobs:
            kwargs["response_logprobs"] = True
        if logprobs is not None:
            kwargs["logprobs"] = logprobs
        return types.GenerateContentConfig(**kwargs)

    async def generate_text(
        self,
        prompt: str,
        system_instruction: str | None = None,
        max_output_tokens: int = 256,
        response_logprobs: bool = False,
        logprobs: int | None = None,
        temperature: float | None = None,
    ) -> tuple[str, list[dict[str, Any]]]:
        """Generate text and optionally return per-token logprob info."""
        config = self._build_config(max_output_tokens, response_logprobs, logprobs)
        if temperature is not None:
            config.temperature = temperature
        contents = prompt
        if system_instruction:
            config.system_instruction = system_instruction

        response = await self.client.aio.models.generate_content(
            model=self.model,
            contents=contents,
            config=config,
        )

        text = response.text or ""
        token_logprobs = self._extract_logprobs(response)
        return text, token_logprobs

    def _extract_logprobs(self, response: Any) -> list[dict[str, Any]]:
        """Extract token logprob entries from response."""
        entries: list[dict[str, Any]] = []
        if not response.candidates:
            return entries

        candidate = response.candidates[0]
        logprobs_result = getattr(candidate, "logprobs_result", None)
        if not logprobs_result:
            return entries

        chosen = getattr(logprobs_result, "chosen_candidates", None) or []
        for item in chosen:
            token = getattr(item, "token", "") or ""
            logprob = getattr(item, "logprob", None)
            if logprob is not None:
                entries.append({"token": token, "logprob": float(logprob)})

        return entries

    async def generate_next_token(
        self,
        prompt: str,
        system_instruction: str | None = None,
    ) -> str:
        """Generate a single next word without logprobs (Flash-compatible)."""
        text, _ = await self.generate_text(
            prompt,
            system_instruction=system_instruction,
            max_output_tokens=8,
            temperature=0.0,
        )
        return text.strip().split()[0] if text.strip() else ""

    async def score_token_at_position(
        self,
        prefix: str,
        target_token: str,
        system_instruction: str | None = None,
    ) -> float:
        """
        Estimate P(token | prefix) via next-token match.
        gemini-2.5-flash does not support logprobs on the Gemini API.
        """
        generated = await self.generate_next_token(prefix, system_instruction)
        if _normalize_token(generated) == _normalize_token(target_token):
            return 0.95
        return 0.05

    async def score_tokens_batch(
        self,
        prefix: str,
        tokens: list[str],
        system_instruction: str | None = None,
    ) -> list[float]:
        """Score each token sequentially given growing prefix."""
        probs: list[float] = []
        current_prefix = prefix
        for token in tokens:
            prob = await self.score_token_at_position(
                current_prefix, token, system_instruction
            )
            probs.append(prob)
            current_prefix = current_prefix + token
        return probs


def _normalize_token(token: str) -> str:
    return re.sub(r"\s+", " ", token.strip().lower())


def tokens_from_text(text: str, k: int) -> tuple[list[str], list[float]]:
    """
    Split generated text into k pseudo-tokens (words) with uniform draft probs.
    Used when API returns text without granular logprobs during drafting.
    """
    words = text.split()
    if not words:
        return [], []
    selected = words[:k]
    uniform_prob = 1.0 / max(len(selected), 1)
    return selected, [uniform_prob] * len(selected)
