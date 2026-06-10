"""Metrics collection and logging utilities."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field


@dataclass
class BlockMetrics:
    block_id: int
    k: int
    accepted: int
    context_version: int


@dataclass
class MetricsCollector:
    """Collects TPS, T_FT, alpha, context divergence, and speedup."""

    mode: str
    k: int = 5
    start_time: float = field(default_factory=time.perf_counter)
    first_token_time: float | None = None
    total_tokens: int = 0
    total_drafted: int = 0
    total_accepted: int = 0
    blocks: list[BlockMetrics] = field(default_factory=list)
    output_text: str = ""
    pre_context_draft: str = ""
    context_version_at_first_token: int = 0
    end_time: float | None = None

    def mark_first_token(self, context_version: int = 0) -> None:
        if self.first_token_time is None:
            self.first_token_time = time.perf_counter()
            self.context_version_at_first_token = context_version

    def record_block(self, block_id: int, accepted: int, context_version: int) -> None:
        self.blocks.append(
            BlockMetrics(
                block_id=block_id,
                k=self.k,
                accepted=accepted,
                context_version=context_version,
            )
        )
        self.total_drafted += self.k
        self.total_accepted += accepted

    def finalize(self, output_text: str) -> None:
        self.output_text = output_text
        self.end_time = time.perf_counter()
        self.total_tokens = len(output_text.split()) if output_text else 0

    @property
    def wall_clock_s(self) -> float:
        end = self.end_time or time.perf_counter()
        return end - self.start_time

    @property
    def t_first_token(self) -> float | None:
        if self.first_token_time is None:
            return None
        return self.first_token_time - self.start_time

    @property
    def tps(self) -> float:
        if self.wall_clock_s <= 0:
            return 0.0
        return self.total_tokens / self.wall_clock_s

    @property
    def acceptance_rate(self) -> float:
        if self.total_drafted <= 0:
            return 0.0
        return self.total_accepted / self.total_drafted

    def context_divergence(self, final_prefix: str) -> float:
        """Token overlap ratio between pre-context draft and final output prefix."""
        if not self.pre_context_draft or not final_prefix:
            return 0.0
        draft_tokens = set(self.pre_context_draft.lower().split())
        final_tokens = set(final_prefix.lower().split())
        if not draft_tokens:
            return 0.0
        return len(draft_tokens & final_tokens) / len(draft_tokens)

    def to_dict(self) -> dict:
        return {
            "mode": self.mode,
            "k": self.k,
            "wall_clock_s": round(self.wall_clock_s, 4),
            "t_first_token_s": round(self.t_first_token, 4) if self.t_first_token else None,
            "tps": round(self.tps, 4),
            "acceptance_rate_alpha": round(self.acceptance_rate, 4),
            "total_tokens": self.total_tokens,
            "total_accepted": self.total_accepted,
            "total_drafted": self.total_drafted,
            "context_version_at_first_token": self.context_version_at_first_token,
            "blocks": [
                {
                    "block_id": b.block_id,
                    "k": b.k,
                    "accepted": b.accepted,
                    "context_version": b.context_version,
                }
                for b in self.blocks
            ],
        }

    def log(self, log_file: str | None = None) -> None:
        payload = self.to_dict()
        line = json.dumps(payload)
        print(line)
        if log_file:
            with open(log_file, "a", encoding="utf-8") as f:
                f.write(line + "\n")


def live_metrics_dict(metrics: MetricsCollector) -> dict:
    """Live snapshot of metrics for SSE updates."""
    return {
        "t_first_token_s": round(metrics.t_first_token, 4) if metrics.t_first_token else None,
        "tps": round(metrics.tps, 4),
        "acceptance_rate_alpha": round(metrics.acceptance_rate, 4),
        "total_tokens": metrics.total_tokens or len(metrics.output_text.split()) if metrics.output_text else 0,
        "total_accepted": metrics.total_accepted,
        "total_drafted": metrics.total_drafted,
        "wall_clock_s": round(metrics.wall_clock_s, 4),
        "context_version_at_first_token": metrics.context_version_at_first_token,
    }


def compute_speedup(async_metrics: MetricsCollector, sequential_metrics: MetricsCollector) -> float:
    """S = Latency_sequential / Latency_async."""
    if async_metrics.wall_clock_s <= 0:
        return 0.0
    return sequential_metrics.wall_clock_s / async_metrics.wall_clock_s
