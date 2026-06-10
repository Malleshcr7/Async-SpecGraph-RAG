"""Shared pipeline construction for CLI and web UI."""

from __future__ import annotations

from typing import Any

import yaml

from src.graph.indexer import GraphIndexer
from src.graph.retriever import GraphRetriever
from src.models.draft_llm import DraftLLM
from src.models.target_llm import TargetLLM
from src.speculative.coordinator import AsyncSpecCoordinator


def load_config(config_path: str = "config.yaml") -> dict:
    with open(config_path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def build_indexer(config: dict) -> GraphIndexer:
    graph_cfg = config.get("graph", {})
    return GraphIndexer(graph_cfg.get("path", "data/knowledge_graph.json"))


def build_retriever(indexer: GraphIndexer, config: dict) -> GraphRetriever:
    graph_cfg = config.get("graph", {})
    return GraphRetriever(
        indexer,
        max_hops=graph_cfg.get("max_hops", 2),
        retrieval_delay_ms=graph_cfg.get("retrieval_delay_ms", 500),
    )


def build_draft_llm(config: dict) -> DraftLLM:
    model_cfg = config.get("models", {})
    return DraftLLM(
        model=model_cfg.get("draft", "gemini-2.5-flash"),
        temperature=model_cfg.get("draft_temperature", 0.9),
    )


def build_target_llm(config: dict) -> TargetLLM:
    model_cfg = config.get("models", {})
    return TargetLLM(
        model=model_cfg.get("target", "gemini-2.5-flash"),
        temperature=model_cfg.get("target_temperature", 0.2),
    )


def build_coordinator(
    config: dict,
    k_override: int | None = None,
    event_emitter: Any = None,
) -> AsyncSpecCoordinator:
    spec_cfg = config.get("speculative", {})
    k = k_override if k_override is not None else spec_cfg.get("k", 5)
    indexer = build_indexer(config)
    return AsyncSpecCoordinator(
        indexer=indexer,
        retriever=build_retriever(indexer, config),
        draft_llm=build_draft_llm(config),
        target_llm=build_target_llm(config),
        k=k,
        max_tokens=spec_cfg.get("max_tokens", 256),
        event_emitter=event_emitter,
    )
