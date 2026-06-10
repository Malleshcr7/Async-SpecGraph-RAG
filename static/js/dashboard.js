const EXPLAINERS = {
  pipeline_start: "Pipeline started. Three workers launch in parallel: graph retrieval, speculative drafting, and verification.",
  entities_extracted: "Entity hooks extracted from your query via keyword matching against the knowledge graph index.",
  graph_snapshot: "GraphWorker yields incremental C_graph(t): multi-hop triples and community summaries stream in over time.",
  graph_complete: "Sequential mode: full graph context loaded before any generation begins (baseline latency).",
  draft_block: "DraftWorker (M_d) proposes K tokens using only the query and accepted prefix — no graph context yet.",
  verify_start: "VerifyWorker (M_t) scores draft tokens against the latest graph context C_graph(t).",
  token_scored: "Leviathan speculative sampling: compare P_t/P_d. Accept if random < min(1, P_t/P_d), else reject and resample.",
  token_emitted: "An accepted or corrected token is emitted to the output stream — this sets T_first_token.",
  token_resampled: "Draft token rejected; target model provides a corrected token grounded in graph context.",
  block_done: "Draft block verification complete. Alpha = accepted / drafted tokens so far.",
  metrics_update: "Live experiment metrics updated: T_FT, TPS, acceptance rate alpha.",
  generating: "Sequential baseline: waiting for full graph retrieval before target LLM generates.",
  pipeline_done: "Pipeline finished. Compare metrics with sequential mode to compute speedup S.",
  error: "An error occurred during pipeline execution.",
  worker_status: "Worker state changed — watch which component is active.",
};

let eventSource = null;

const els = {
  query: document.getElementById("queryInput"),
  mode: document.getElementById("modeSelect"),
  k: document.getElementById("kInput"),
  runBtn: document.getElementById("runBtn"),
  statusBadge: document.getElementById("statusBadge"),
  mTft: document.getElementById("mTft"),
  mTps: document.getElementById("mTps"),
  mAlpha: document.getElementById("mAlpha"),
  mTokens: document.getElementById("mTokens"),
  mElapsed: document.getElementById("mElapsed"),
  graphVersion: document.getElementById("graphVersion"),
  graphTriples: document.getElementById("graphTriples"),
  graphCommunities: document.getElementById("graphCommunities"),
  draftBlocks: document.getElementById("draftBlocks"),
  verifyLog: document.getElementById("verifyLog"),
  outputStream: document.getElementById("outputStream"),
  timeline: document.getElementById("timeline"),
  explainerText: document.getElementById("explainerText"),
};

function setStatus(text, cls) {
  els.statusBadge.textContent = text;
  els.statusBadge.className = "badge " + cls;
}

function setWorkerState(worker, status) {
  const el = document.querySelector(`.step-state[data-worker="${worker}"]`);
  if (el) el.textContent = status;
  const step = el && el.closest(".step");
  if (step) {
    step.classList.toggle("active", status === "running");
  }
}

function addTimeline(event) {
  const row = document.createElement("div");
  row.className = "timeline-row " + (event.worker || "system");
  const ms = event.elapsed_ms != null ? event.elapsed_ms + "ms" : "";
  row.textContent = `[${ms}] ${event.type} (${event.worker}) ${JSON.stringify(event.data).slice(0, 120)}`;
  els.timeline.appendChild(row);
  els.timeline.scrollTop = els.timeline.scrollHeight;

  if (EXPLAINERS[event.type]) {
    els.explainerText.textContent = EXPLAINERS[event.type];
  }
}

function updateMetrics(data) {
  if (data.t_first_token_s != null) els.mTft.textContent = data.t_first_token_s;
  if (data.tps != null) els.mTps.textContent = data.tps;
  if (data.acceptance_rate_alpha != null) els.mAlpha.textContent = data.acceptance_rate_alpha;
  if (data.total_tokens != null) els.mTokens.textContent = data.total_tokens;
  if (data.wall_clock_s != null) els.mElapsed.textContent = data.wall_clock_s;
}

function handleEvent(event) {
  addTimeline(event);
  const d = event.data || {};

  switch (event.type) {
    case "worker_status":
      setWorkerState(event.worker, d.status);
      break;

    case "graph_snapshot":
    case "graph_complete":
      els.graphVersion.textContent = d.version;
      els.graphTriples.innerHTML = (d.triples || [])
        .map((t) => `<li>${escapeHtml(t)}</li>`)
        .join("");
      els.graphCommunities.innerHTML = (d.community_summaries || [])
        .map((s) => `<div>- ${escapeHtml(s)}</div>`)
        .join("");
      break;

    case "draft_block":
      const div = document.createElement("div");
      div.className = "draft-block";
      div.innerHTML = `<strong>#${d.block_id}</strong> [${(d.tokens || []).join(", ")}]<br><small>p_d: ${(d.draft_probs || []).map((p) => p.toFixed(2)).join(", ")}</small>`;
      els.draftBlocks.prepend(div);
      break;

    case "token_scored":
      const vr = document.createElement("div");
      vr.className = "verify-row " + d.decision;
      vr.textContent = `#${d.block_id} "${d.token}" p_d=${d.p_d} p_t=${d.p_t} ratio=${d.ratio} → ${d.decision}`;
      els.verifyLog.prepend(vr);
      break;

    case "token_emitted":
    case "token_resampled":
      els.outputStream.textContent = d.running_answer || d.token || "";
      break;

    case "metrics_update":
      updateMetrics(d);
      break;

    case "pipeline_done":
      setStatus("done", "done");
      els.runBtn.disabled = false;
      if (d.metrics) updateMetrics(d.metrics);
      if (d.answer) els.outputStream.textContent = d.answer;
      if (eventSource) eventSource.close();
      break;

    case "error":
      setStatus("error", "error");
      els.runBtn.disabled = false;
      if (eventSource) eventSource.close();
      break;
  }
}

function escapeHtml(s) {
  const d = document.createElement("div");
  d.textContent = s;
  return d.innerHTML;
}

function resetUI() {
  els.graphTriples.innerHTML = "";
  els.graphCommunities.innerHTML = "";
  els.draftBlocks.innerHTML = "";
  els.verifyLog.innerHTML = "";
  els.outputStream.textContent = "";
  els.timeline.innerHTML = "";
  els.graphVersion.textContent = "0";
  els.mTft.textContent = "-";
  els.mTps.textContent = "-";
  els.mAlpha.textContent = "-";
  els.mTokens.textContent = "0";
  els.mElapsed.textContent = "0";
  ["graph", "draft", "verify"].forEach((w) => setWorkerState(w, "idle"));
}

async function runPipeline() {
  resetUI();
  els.runBtn.disabled = true;
  setStatus("running", "running");

  const body = {
    query: els.query.value.trim(),
    mode: els.mode.value,
    k: parseInt(els.k.value, 10),
  };

  const res = await fetch("/api/run", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });

  const data = await res.json();
  if (!data.success) {
    setStatus("error", "error");
    els.runBtn.disabled = false;
    els.explainerText.textContent = data.error || "Failed to start";
    return;
  }

  if (eventSource) eventSource.close();
  eventSource = new EventSource("/api/stream");
  eventSource.onmessage = (e) => {
    try {
      const event = JSON.parse(e.data);
      handleEvent(event);
    } catch (_) {}
  };
  eventSource.onerror = () => {
    setStatus("done", "done");
    els.runBtn.disabled = false;
    eventSource.close();
  };
}

els.runBtn.addEventListener("click", runPipeline);

document.getElementById("explainerToggle").addEventListener("click", () => {
  document.getElementById("explainerBody").classList.toggle("open");
});
