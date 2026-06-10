"""Async coordinator for Graph-RAG + speculative decoding."""

from __future__ import annotations

import asyncio
import random
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from src.graph.indexer import GraphIndexer
from src.graph.retriever import GraphContextSnapshot, GraphRetriever
from src.models.draft_llm import DraftBlock, DraftLLM
from src.models.target_llm import TargetLLM
from src.speculative.sampler import acceptance_ratio, verify_block_step
from src.utils import MetricsCollector, live_metrics_dict

if TYPE_CHECKING:
    from app.events import EventEmitter


@dataclass
class ContextStore:
    """Thread-safe holder for C_graph(t) with version counter."""

    snapshot: GraphContextSnapshot = field(
        default_factory=lambda: GraphContextSnapshot(version=0, is_complete=False)
    )
    _lock: asyncio.Lock = field(default_factory=asyncio.Lock)

    async def update(self, snapshot: GraphContextSnapshot) -> None:
        async with self._lock:
            self.snapshot = snapshot

    async def get(self) -> GraphContextSnapshot:
        async with self._lock:
            return self.snapshot


@dataclass
class PrefixStore:
    """Shared accepted token prefix between draft and verify workers."""

    prefix: str = ""
    word_count: int = 0
    done: bool = False
    _lock: asyncio.Lock = field(default_factory=asyncio.Lock)

    async def get(self) -> tuple[str, int, bool]:
        async with self._lock:
            return self.prefix, self.word_count, self.done

    async def append(self, token: str) -> int:
        async with self._lock:
            self.prefix = (self.prefix + " " + token).strip()
            self.word_count += 1
            return self.word_count

    async def set_done(self) -> None:
        async with self._lock:
            self.done = True


class AsyncSpecCoordinator:
    """Orchestrates async graph retrieval, drafting, and verification."""

    def __init__(
        self,
        indexer: GraphIndexer,
        retriever: GraphRetriever,
        draft_llm: DraftLLM,
        target_llm: TargetLLM,
        k: int = 5,
        max_tokens: int = 256,
        event_emitter: EventEmitter | None = None,
    ) -> None:
        self.indexer = indexer
        self.retriever = retriever
        self.draft_llm = draft_llm
        self.target_llm = target_llm
        self.k = k
        self.max_tokens = max_tokens
        self.rng = random.Random(42)
        self.events = event_emitter

        self.context_store = ContextStore()
        self.prefix_store = PrefixStore()
        self.draft_queue: asyncio.Queue[DraftBlock | None] = asyncio.Queue()
        self.output_queue: asyncio.Queue[str | None] = asyncio.Queue()
        self.block_consumed = asyncio.Event()
        self.block_consumed.set()
        self.metrics = MetricsCollector(mode="async-spec", k=k)

    def _emit(self, event_type: str, worker: str, **data: Any) -> None:
        if self.events:
            self.events.emit(event_type, worker, **data)

    def _emit_metrics(self) -> None:
        if self.events:
            self.events.emit_metrics(live_metrics_dict(self.metrics))

    async def run(self, query: str) -> tuple[str, MetricsCollector]:
        """Run the full async speculative pipeline."""
        seed_entities = self.indexer.extract_entities(query)

        entity_info = [
            {"id": eid, "name": self.indexer.format_entity(eid)}
            for eid in seed_entities
        ]
        self._emit(
            "pipeline_start",
            "system",
            query=query,
            mode="async-spec",
            k=self.k,
            max_tokens=self.max_tokens,
        )
        self._emit("entities_extracted", "graph", entities=entity_info)

        self.block_consumed.set()
        graph_task = asyncio.create_task(self._graph_worker(seed_entities))
        draft_task = asyncio.create_task(self._draft_worker(query))
        verify_task = asyncio.create_task(self._verify_worker(query))

        output_parts: list[str] = []
        pre_context_captured = False

        while True:
            token = await self.output_queue.get()
            if token is None:
                break
            output_parts.append(token)

            ctx = await self.context_store.get()
            if not pre_context_captured and ctx.version == 0:
                self.metrics.pre_context_draft = " ".join(output_parts)
                pre_context_captured = True

            self.metrics.mark_first_token(ctx.version)
            running = " ".join(output_parts)
            self.metrics.output_text = running
            self._emit(
                "token_emitted",
                "verify",
                token=token,
                running_answer=running,
                context_version=ctx.version,
            )
            self._emit_metrics()

            _, word_count, done = await self.prefix_store.get()
            if done or word_count >= self.max_tokens:
                break

        await self.prefix_store.set_done()
        await graph_task
        draft_task.cancel()
        verify_task.cancel()

        try:
            await draft_task
        except asyncio.CancelledError:
            pass
        try:
            await verify_task
        except asyncio.CancelledError:
            pass

        result = " ".join(output_parts)
        self.metrics.finalize(result)
        self._emit("pipeline_done", "system", answer=result, metrics=self.metrics.to_dict())
        return result, self.metrics

    async def _graph_worker(self, seed_entities: list[str]) -> None:
        self._emit("worker_status", "graph", status="running")
        async for snapshot in self.retriever.fetch_context(seed_entities):
            await self.context_store.update(snapshot)
            self._emit(
                "graph_snapshot",
                "graph",
                version=snapshot.version,
                triples=snapshot.triples,
                community_summaries=snapshot.community_summaries,
                entity_count=len(snapshot.entity_ids),
                is_complete=snapshot.is_complete,
                context_preview=snapshot.to_context_string()[:500],
            )
        self._emit("worker_status", "graph", status="done")

    async def _draft_worker(self, query: str) -> None:
        self._emit("worker_status", "draft", status="running")
        try:
            while True:
                await self.block_consumed.wait()
                prefix, word_count, done = await self.prefix_store.get()
                if done or word_count >= self.max_tokens:
                    break

                block = await self.draft_llm.propose_block(query, prefix, self.k)
                self.block_consumed.clear()
                await self.draft_queue.put(block)
                self._emit(
                    "draft_block",
                    "draft",
                    block_id=block.block_id,
                    tokens=block.tokens,
                    draft_probs=block.logprobs,
                    prefix=prefix,
                    raw_text=block.raw_text,
                )
        except asyncio.CancelledError:
            pass
        finally:
            self.block_consumed.set()
            await self.draft_queue.put(None)
            self._emit("worker_status", "draft", status="done")

    async def _verify_worker(self, query: str) -> None:
        self._emit("worker_status", "verify", status="running")
        try:
            while True:
                _, word_count, done = await self.prefix_store.get()
                if done or word_count >= self.max_tokens:
                    break

                block = await self.draft_queue.get()
                if block is None:
                    break

                prefix, _, _ = await self.prefix_store.get()
                ctx = await self.context_store.get()
                graph_context = ctx.to_context_string()

                self._emit(
                    "verify_start",
                    "verify",
                    block_id=block.block_id,
                    context_version=ctx.version,
                    graph_context_preview=graph_context[:400],
                    prefix=prefix,
                )

                if not block.tokens:
                    self.block_consumed.set()
                    continue

                accepted_tokens: list[str] = []
                resampled: str | None = None
                score_prefix = prefix

                for token, p_d in zip(block.tokens, block.logprobs):
                    p_t = await self.target_llm.score_single_token(
                        query, score_prefix, token, graph_context
                    )
                    ratio = acceptance_ratio(p_t, p_d)
                    ok, resampled = verify_block_step(token, p_d, p_t, self.rng)
                    decision = "accept" if ok else "reject"
                    self._emit(
                        "token_scored",
                        "verify",
                        block_id=block.block_id,
                        token=token,
                        p_d=round(p_d, 4),
                        p_t=round(p_t, 4),
                        ratio=round(ratio, 4),
                        decision=decision,
                    )
                    if ok:
                        accepted_tokens.append(token)
                        score_prefix = (score_prefix + " " + token).strip()
                    else:
                        break

                self.metrics.record_block(
                    block.block_id, len(accepted_tokens), ctx.version
                )
                self._emit(
                    "block_done",
                    "verify",
                    block_id=block.block_id,
                    accepted=len(accepted_tokens),
                    k=len(block.tokens),
                    alpha=round(self.metrics.acceptance_rate, 4),
                )

                for token in accepted_tokens:
                    await self.output_queue.put(token)
                    word_count = await self.prefix_store.append(token)
                    if word_count >= self.max_tokens:
                        break

                if resampled:
                    _, wc, _ = await self.prefix_store.get()
                    if wc < self.max_tokens:
                        current_prefix, _, _ = await self.prefix_store.get()
                        target_token = await self.target_llm.sample_token(
                            query, current_prefix, graph_context
                        )
                        token_out = target_token or resampled
                        self._emit(
                            "token_resampled",
                            "verify",
                            block_id=block.block_id,
                            token=token_out,
                            reason="draft_rejected",
                        )
                        await self.output_queue.put(token_out)
                        await self.prefix_store.append(token_out)

                self.block_consumed.set()
                self._emit_metrics()

                _, word_count, done = await self.prefix_store.get()
                if done or word_count >= self.max_tokens:
                    break

        finally:
            await self.output_queue.put(None)
            self.block_consumed.set()
            self._emit("worker_status", "verify", status="done")


async def run_sequential_baseline(
    query: str,
    indexer: GraphIndexer,
    retriever: GraphRetriever,
    target_llm: TargetLLM,
    max_tokens: int = 256,
    event_emitter: EventEmitter | None = None,
) -> tuple[str, MetricsCollector]:
    """Sequential Graph-RAG baseline: extract -> retrieve -> generate."""

    def emit(event_type: str, worker: str, **data: Any) -> None:
        if event_emitter:
            event_emitter.emit(event_type, worker, **data)

    metrics = MetricsCollector(mode="sequential", k=0)
    emit("pipeline_start", "system", query=query, mode="sequential", max_tokens=max_tokens)

    seed_entities = indexer.extract_entities(query)
    entity_info = [
        {"id": eid, "name": indexer.format_entity(eid)} for eid in seed_entities
    ]
    emit("entities_extracted", "graph", entities=entity_info)
    emit("worker_status", "graph", status="running")

    context = await retriever.fetch_full_context(seed_entities)
    graph_context = context.to_context_string()
    emit(
        "graph_complete",
        "graph",
        version=context.version,
        triples=context.triples,
        community_summaries=context.community_summaries,
        is_complete=True,
        context_preview=graph_context[:500],
    )
    emit("worker_status", "graph", status="done")

    emit("generating", "verify", message="Waiting for full graph before generation")
    text = await target_llm.generate(query, graph_context, max_tokens)
    metrics.mark_first_token(context.version)
    metrics.finalize(text)

    words = text.split()
    running: list[str] = []
    for word in words:
        running.append(word)
        emit(
            "token_emitted",
            "verify",
            token=word,
            running_answer=" ".join(running),
            context_version=context.version,
        )
        if event_emitter:
            event_emitter.emit_metrics(live_metrics_dict(metrics))

    emit("pipeline_done", "system", answer=text, metrics=metrics.to_dict())
    return text, metrics
