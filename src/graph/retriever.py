"""Asynchronous multi-hop knowledge graph retriever."""

from __future__ import annotations

import asyncio
from collections import deque
from dataclasses import dataclass, field
from typing import AsyncIterator

from src.graph.indexer import GraphIndexer


@dataclass
class GraphContextSnapshot:
    """Incremental graph context available at time t."""

    version: int
    entity_ids: set[str] = field(default_factory=set)
    triples: list[str] = field(default_factory=list)
    community_summaries: list[str] = field(default_factory=list)
    is_complete: bool = False

    def to_context_string(self) -> str:
        parts: list[str] = []
        if self.triples:
            parts.append("Knowledge Graph Facts:")
            parts.extend(f"- {t}" for t in self.triples)
        if self.community_summaries:
            parts.append("Community Summaries:")
            parts.extend(f"- {s}" for s in self.community_summaries)
        return "\n".join(parts) if parts else ""


class GraphRetriever:
    """Async multi-hop subgraph fetcher with incremental snapshots."""

    def __init__(
        self,
        indexer: GraphIndexer,
        max_hops: int = 2,
        retrieval_delay_ms: int = 500,
    ) -> None:
        self.indexer = indexer
        self.max_hops = max_hops
        self.retrieval_delay_ms = retrieval_delay_ms

    async def fetch_context(
        self, seed_entities: list[str]
    ) -> AsyncIterator[GraphContextSnapshot]:
        """BFS multi-hop traversal yielding partial then complete snapshots."""
        if not seed_entities:
            yield GraphContextSnapshot(version=0, is_complete=True)
            return

        visited: set[str] = set(seed_entities)
        triples: list[str] = []
        frontier: deque[tuple[str, int]] = deque((e, 0) for e in seed_entities)
        seen_triples: set[str] = set()
        version = 0

        while frontier:
            entity_id, depth = frontier.popleft()

            if depth >= self.max_hops:
                continue

            for relation, neighbor, direction in self.indexer.get_neighbors(entity_id):
                triple_key = f"{entity_id}|{relation}|{neighbor}|{direction}"
                if triple_key not in seen_triples:
                    seen_triples.add(triple_key)
                    if direction == "out":
                        triples.append(
                            self.indexer.format_triple(entity_id, relation, neighbor)
                        )
                    else:
                        triples.append(
                            self.indexer.format_triple(neighbor, relation, entity_id)
                        )

                if neighbor not in visited and depth + 1 < self.max_hops:
                    visited.add(neighbor)
                    frontier.append((neighbor, depth + 1))

            version += 1
            communities = self.indexer.get_communities_for_entities(visited)
            snapshot = GraphContextSnapshot(
                version=version,
                entity_ids=set(visited),
                triples=list(triples),
                community_summaries=[c.summary for c in communities],
                is_complete=False,
            )
            yield snapshot

            if self.retrieval_delay_ms > 0:
                await asyncio.sleep(self.retrieval_delay_ms / 1000.0)

        final = GraphContextSnapshot(
            version=version + 1,
            entity_ids=set(visited),
            triples=list(triples),
            community_summaries=[
                c.summary for c in self.indexer.get_communities_for_entities(visited)
            ],
            is_complete=True,
        )
        yield final

    async def fetch_full_context(self, seed_entities: list[str]) -> GraphContextSnapshot:
        """Collect all snapshots and return the final complete context."""
        last: GraphContextSnapshot | None = None
        async for snapshot in self.fetch_context(seed_entities):
            last = snapshot
        return last or GraphContextSnapshot(version=0, is_complete=True)
