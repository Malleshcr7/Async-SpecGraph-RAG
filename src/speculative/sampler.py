"""Speculative sampling math (Leviathan et al.)."""

from __future__ import annotations

import random
from typing import Iterator


def acceptance_ratio(p_target: float, p_draft: float) -> float:
    """min(1, P_t / P_d) acceptance probability."""
    if p_draft <= 0:
        return 0.0
    return min(1.0, p_target / p_draft)


def sample_from_residual(
    target_probs: dict[str, float],
    draft_probs: dict[str, float],
    rng: random.Random,
) -> str:
    """Sample from Normalize(max(0, P_t - P_d))."""
    residual: dict[str, float] = {}
    all_tokens = set(target_probs) | set(draft_probs)
    for token in all_tokens:
        diff = max(0.0, target_probs.get(token, 0.0) - draft_probs.get(token, 0.0))
        if diff > 0:
            residual[token] = diff

    if not residual:
        return max(target_probs, key=target_probs.get) if target_probs else ""

    total = sum(residual.values())
    if total <= 0:
        return next(iter(residual))

    r = rng.random() * total
    cumulative = 0.0
    for token, prob in residual.items():
        cumulative += prob
        if r <= cumulative:
            return token
    return next(reversed(residual))


def verify_block_step(
    token: str,
    p_d: float,
    p_t: float,
    rng: random.Random,
) -> tuple[bool, str | None]:
    """Verify a single draft token. Returns (accepted, resampled_or_none)."""
    ratio = acceptance_ratio(p_t, p_d)
    if rng.random() < ratio:
        return True, None
    resampled = sample_from_residual({token: p_t}, {token: p_d}, rng)
    return False, resampled or token


def verify_block(
    draft_tokens: list[str],
    draft_probs: list[float],
    target_probs: list[float],
    rng: random.Random | None = None,
) -> tuple[list[str], str | None]:
    """
    Verify a block of K draft tokens using speculative sampling.

    Returns (accepted_tokens, resampled_token_or_none).
    """
    if rng is None:
        rng = random.Random()

    accepted: list[str] = []
    for token, p_d, p_t in zip(draft_tokens, draft_probs, target_probs):
        ok, resampled = verify_block_step(token, p_d, p_t, rng)
        if ok:
            accepted.append(token)
        else:
            return accepted, resampled

    return accepted, None
