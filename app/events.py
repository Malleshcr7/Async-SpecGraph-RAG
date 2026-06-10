"""Event emitter and SSE formatting for live pipeline UI."""

from __future__ import annotations

import json
import queue
import time
from dataclasses import dataclass, field
from typing import Any


@dataclass
class PipelineEvent:
    type: str
    worker: str
    data: dict[str, Any] = field(default_factory=dict)
    ts: float = field(default_factory=time.time)

    def to_dict(self) -> dict[str, Any]:
        return {
            "type": self.type,
            "worker": self.worker,
            "ts": round(self.ts, 4),
            "elapsed_ms": round((self.ts - self._start) * 1000, 1) if self._start else 0,
            "data": self.data,
        }

    _start: float = field(default=0.0, repr=False)


class EventEmitter:
    """Thread-safe event bus for SSE streaming."""

    def __init__(self, sync_queue: queue.Queue | None = None) -> None:
        self._queue: queue.Queue = sync_queue or queue.Queue()
        self._start = time.time()

    def emit(self, event_type: str, worker: str, **data: Any) -> None:
        event = PipelineEvent(type=event_type, worker=worker, data=data)
        event._start = self._start
        self._queue.put(event.to_dict())

    def emit_error(self, message: str) -> None:
        self.emit("error", "system", message=message)

    def emit_metrics(self, metrics_dict: dict[str, Any]) -> None:
        self.emit("metrics_update", "system", **metrics_dict)

    def emit_done(self, answer: str, metrics_dict: dict[str, Any]) -> None:
        self.emit("pipeline_done", "system", answer=answer, metrics=metrics_dict)

    def iter_events(self, timeout: float = 0.5):
        """Yield events until None sentinel received."""
        while True:
            try:
                item = self._queue.get(timeout=timeout)
            except queue.Empty:
                yield None
                continue
            if item is None:
                break
            yield item

    def close(self) -> None:
        self._queue.put(None)


def format_sse(event_dict: dict[str, Any] | None) -> str:
    """Format a dict as an SSE data line."""
    if event_dict is None:
        return ": keepalive\n\n"
    payload = json.dumps(event_dict)
    return f"data: {payload}\n\n"
