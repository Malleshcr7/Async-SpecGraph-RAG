"""Flask routes for experiment dashboard."""

from __future__ import annotations

import time

from flask import Blueprint, Response, current_app, jsonify, render_template, request

from app.events import format_sse
from app.pipeline_service import get_service

bp = Blueprint("dashboard", __name__)


@bp.route("/")
def index():
    return render_template("index.html")


@bp.route("/api/status")
def api_status():
    svc = get_service(current_app.config.get("PIPELINE_CONFIG", "config.yaml"))
    return jsonify(svc.status())


@bp.route("/api/run", methods=["POST"])
def api_run():
    svc = get_service(current_app.config.get("PIPELINE_CONFIG", "config.yaml"))
    body = request.get_json(silent=True) or {}
    query = (body.get("query") or "").strip()
    mode = body.get("mode", "async-spec")
    k = body.get("k")

    if not query:
        return jsonify({"success": False, "error": "query is required"}), 400
    if svc.is_running():
        return jsonify({"success": False, "error": "pipeline already running"}), 409

    started = svc.start(query, mode=mode, k=int(k) if k is not None else None)
    if not started:
        return jsonify({"success": False, "error": "could not start pipeline"}), 409

    return jsonify({"success": True, "query": query, "mode": mode})


@bp.route("/api/stream")
def api_stream():
    svc = get_service(current_app.config.get("PIPELINE_CONFIG", "config.yaml"))
    emitter = svc.emitter

    def generate():
        if emitter is None:
            yield format_sse({"type": "error", "worker": "system", "data": {"message": "no active job"}})
            return
        while True:
            for event in emitter.iter_events(timeout=1.0):
                if event is None:
                    yield format_sse(None)
                    continue
                yield format_sse(event)
                if event.get("type") == "pipeline_done":
                    return
                if event.get("type") == "error":
                    return
            if not svc.is_running() and emitter._queue.empty():
                time.sleep(0.2)
                if emitter._queue.empty():
                    break

    return Response(
        generate(),
        mimetype="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
            "Connection": "keep-alive",
        },
    )
