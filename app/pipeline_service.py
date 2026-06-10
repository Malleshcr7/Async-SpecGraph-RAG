"""Background pipeline runner for web UI."""

from __future__ import annotations

import asyncio
import threading
from typing import Any

from app.events import EventEmitter
from src.pipeline_factory import (
    build_coordinator,
    build_indexer,
    build_retriever,
    build_target_llm,
    load_config,
)
from src.speculative.coordinator import run_sequential_baseline


class PipelineService:
    """Manages one pipeline job at a time with SSE event streaming."""

    def __init__(self, config_path: str = "config.yaml") -> None:
        self.config_path = config_path
        self._lock = threading.Lock()
        self._running = False
        self._emitter: EventEmitter | None = None
        self._thread: threading.Thread | None = None
        self._status: dict[str, Any] = {"running": False, "query": "", "mode": ""}

    @property
    def emitter(self) -> EventEmitter | None:
        return self._emitter

    def status(self) -> dict[str, Any]:
        with self._lock:
            return dict(self._status)

    def is_running(self) -> bool:
        with self._lock:
            return self._running

    def start(self, query: str, mode: str = "async-spec", k: int | None = None) -> bool:
        with self._lock:
            if self._running:
                return False
            self._running = True
            self._status = {"running": True, "query": query, "mode": mode}
            self._emitter = EventEmitter()

        self._thread = threading.Thread(
            target=self._run_pipeline,
            args=(query, mode, k),
            daemon=True,
        )
        self._thread.start()
        return True

    def stop(self) -> None:
        with self._lock:
            self._running = False

    def _run_pipeline(self, query: str, mode: str, k: int | None) -> None:
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        emitter = self._emitter
        try:
            config = load_config(self.config_path)
            if mode == "sequential":
                indexer = build_indexer(config)
                retriever = build_retriever(indexer, config)
                target = build_target_llm(config)
                spec_cfg = config.get("speculative", {})
                loop.run_until_complete(
                    run_sequential_baseline(
                        query,
                        indexer,
                        retriever,
                        target,
                        max_tokens=spec_cfg.get("max_tokens", 256),
                        event_emitter=emitter,
                    )
                )
            else:
                coordinator = build_coordinator(
                    config, k_override=k, event_emitter=emitter
                )
                loop.run_until_complete(coordinator.run(query))
        except Exception as exc:
            if emitter:
                emitter.emit_error(str(exc))
        finally:
            if emitter:
                emitter.close()
            with self._lock:
                self._running = False
                self._status["running"] = False
            loop.close()


_service: PipelineService | None = None


def get_service(config_path: str = "config.yaml") -> PipelineService:
    global _service
    if _service is None:
        _service = PipelineService(config_path)
    return _service
