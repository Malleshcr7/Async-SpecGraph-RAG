"""CLI entrypoint for Async-SpecGraph-RAG evaluations."""

from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path

from src.pipeline_factory import build_coordinator, build_indexer, build_retriever, build_target_llm, load_config
from src.speculative.coordinator import run_sequential_baseline
from src.utils import MetricsCollector, compute_speedup


async def run_async_spec(query: str, config: dict, k: int | None = None) -> tuple[str, MetricsCollector]:
    coordinator = build_coordinator(config, k_override=k)
    return await coordinator.run(query)


async def run_sequential(query: str, config: dict) -> tuple[str, MetricsCollector]:
    spec_cfg = config.get("speculative", {})
    indexer = build_indexer(config)
    retriever = build_retriever(indexer, config)
    target_llm = build_target_llm(config)
    return await run_sequential_baseline(
        query,
        indexer,
        retriever,
        target_llm,
        max_tokens=spec_cfg.get("max_tokens", 256),
    )


async def run_compare(query: str, config: dict) -> None:
    print("=== Running Async-SpecGraph-RAG ===")
    async_text, async_metrics = await run_async_spec(query, config)
    print(f"\nOutput: {async_text}\n")
    async_metrics.log(config.get("metrics", {}).get("log_file"))

    print("\n=== Running Sequential Baseline ===")
    seq_text, seq_metrics = await run_sequential(query, config)
    print(f"\nOutput: {seq_text}\n")
    seq_metrics.log(config.get("metrics", {}).get("log_file"))

    speedup = compute_speedup(async_metrics, seq_metrics)
    divergence = async_metrics.context_divergence(async_text[: len(async_metrics.pre_context_draft)])

    print("\n=== Comparison ===")
    print(f"Speedup S: {speedup:.4f}")
    print(f"Context Divergence Match: {divergence:.4f}")
    print(f"Async T_FT: {async_metrics.t_first_token:.4f}s")
    print(f"Sequential T_FT: {seq_metrics.t_first_token:.4f}s")
    print(f"Async TPS: {async_metrics.tps:.4f}")
    print(f"Async alpha: {async_metrics.acceptance_rate:.4f}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Async-SpecGraph-RAG CLI")
    parser.add_argument("--query", required=True, help="User query")
    parser.add_argument(
        "--mode",
        choices=["async-spec", "sequential", "compare"],
        default="async-spec",
        help="Execution mode",
    )
    parser.add_argument("--config", default="config.yaml", help="Config file path")
    parser.add_argument("--k", type=int, default=None, help="Override speculative K")
    parser.add_argument("--max-hops", type=int, default=None, help="Override max hops")
    args = parser.parse_args()

    config_path = Path(args.config)
    if not config_path.exists():
        print(f"Config not found: {config_path}", file=sys.stderr)
        sys.exit(1)

    config = load_config(str(config_path))
    if args.k is not None:
        config.setdefault("speculative", {})["k"] = args.k
    if args.max_hops is not None:
        config.setdefault("graph", {})["max_hops"] = args.max_hops

    try:
        if args.mode == "compare":
            asyncio.run(run_compare(args.query, config))
        elif args.mode == "async-spec":
            text, metrics = asyncio.run(run_async_spec(args.query, config, k=args.k))
            print(f"\nOutput: {text}\n")
            metrics.log(config.get("metrics", {}).get("log_file"))
        else:
            text, metrics = asyncio.run(run_sequential(args.query, config))
            print(f"\nOutput: {text}\n")
            metrics.log(config.get("metrics", {}).get("log_file"))
    except EnvironmentError as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
