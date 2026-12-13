"""Minimal FastAPI web application supporting LangGraph HITL pause/resume and Store preferences."""

from __future__ import annotations

import base64
import hashlib
import hmac
import logging
import os
import pickle
import sys
import uuid
import zlib
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import Command
from pydantic import BaseModel, Field

_SRC_DIR = Path(__file__).resolve().parent / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from talent_scout.config import get_runtime_health, get_settings  # noqa: E402
from talent_scout.graph import build_scout_graph, create_initial_state  # noqa: E402
from talent_scout.memory import (  # noqa: E402
    create_preference_store,
    load_user_preferences,
    save_user_preferences,
)

logger = logging.getLogger(__name__)

app = FastAPI(title="Talent Market Scout Agent", version="0.1.0")

# Single shared checkpointer + Store across HTTP requests so paused threads resume cleanly.
_CHECKPOINTER = MemorySaver()
_STORE = create_preference_store(get_settings().store_file_path)
_GRAPH = None


def get_graph():
    global _GRAPH
    if _GRAPH is None:
        _GRAPH = build_scout_graph(
            settings=get_settings(),
            checkpointer=_CHECKPOINTER,
            store=_STORE,
        )
    return _GRAPH


def _signing_key() -> bytes:
    cfg = get_settings()
    secret = (
        os.environ.get("VERCEL_CHECKPOINT_SECRET")
        or cfg.gemini_api_key
        or cfg.openai_api_key
        or cfg.anthropic_api_key
        or "local-dev-checkpoint-secret"
    )
    return hashlib.sha256(secret.encode("utf-8")).digest()


def _export_thread_checkpoint(
    checkpointer: MemorySaver,
    store: Any,
    thread_id: str,
    user_id: str,
) -> str | None:
    """Serialize & HMAC-sign a single thread's MemorySaver checkpoint for stateless serverless resume."""
    if thread_id not in checkpointer.storage:
        return None
    snapshot = {
        "thread_id": thread_id,
        "user_id": user_id,
        "storage": {ns: dict(cps) for ns, cps in checkpointer.storage[thread_id].items()},
        "writes": {
            k: dict(v) for k, v in checkpointer.writes.items() if k[0] == thread_id
        },
        "blobs": {
            k: v for k, v in checkpointer.blobs.items() if k[0] == thread_id
        },
        "prefs": load_user_preferences(store, user_id),
    }
    compressed = zlib.compress(pickle.dumps(snapshot), level=6)
    sig = hmac.new(_signing_key(), compressed, hashlib.sha256).digest()
    return base64.urlsafe_b64encode(sig + compressed).decode("ascii")


def _restore_thread_checkpoint(
    checkpointer: MemorySaver,
    store: Any,
    thread_id: str,
    token: str,
) -> None:
    """Verify HMAC signature and hydrate MemorySaver if running on a cold serverless instance."""
    try:
        raw = base64.urlsafe_b64decode(token.encode("ascii"))
        if len(raw) <= 32:
            raise ValueError("Invalid checkpoint token length.")
        sig, compressed = raw[:32], raw[32:]
        expected = hmac.new(_signing_key(), compressed, hashlib.sha256).digest()
        if not hmac.compare_digest(sig, expected):
            raise ValueError("Checkpoint token signature mismatch.")
        snapshot = pickle.loads(zlib.decompress(compressed))
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid checkpoint token: {exc}") from exc

    if snapshot.get("thread_id") != thread_id:
        raise HTTPException(status_code=400, detail="Checkpoint token thread_id mismatch.")

    for ns, cps in (snapshot.get("storage") or {}).items():
        checkpointer.storage[thread_id][ns].update(cps)
    for key, val in (snapshot.get("writes") or {}).items():
        checkpointer.writes[key] = val
    for key, val in (snapshot.get("blobs") or {}).items():
        checkpointer.blobs[key] = val

    prefs = snapshot.get("prefs") or {}
    uid = snapshot.get("user_id") or "default"
    if prefs:
        save_user_preferences(store, uid, prefs, store_file_path=get_settings().store_file_path)


class StartRunRequest(BaseModel):
    raw_query: str = Field(..., min_length=1)
    user_id: str = Field(default="default")
    seniority: str | None = None
    work_mode: str | None = None
    currency: str | None = None
    require_plan_approval: bool = False


class ResumeRunRequest(BaseModel):
    resume_payload: Any
    checkpoint_token: str | None = None
    user_id: str = Field(default="default")


def _format_graph_response(
    thread_id: str,
    result: dict[str, Any],
    *,
    user_id: str = "default",
) -> dict[str, Any]:
    interrupts = result.get("__interrupt__")
    if interrupts:
        payload = interrupts[0].value
        graph = get_graph()
        cp = getattr(graph, "checkpointer", _CHECKPOINTER)
        st = getattr(graph, "store", _STORE)
        token = (
            _export_thread_checkpoint(cp, st, thread_id, user_id)
            if isinstance(cp, MemorySaver)
            else None
        )
        return {
            "thread_id": thread_id,
            "status": "interrupted",
            "interrupt": payload,
            "checkpoint_token": token,
        }
    return {
        "thread_id": thread_id,
        "status": "completed",
        "brief_json": result.get("brief_json"),
        "brief_markdown": result.get("brief_markdown"),
    }


@app.get("/api/health")
def health() -> dict[str, Any]:
    return get_runtime_health(get_settings())


@app.get("/api/preferences/{user_id}")
def get_preferences(user_id: str) -> dict[str, Any]:
    return {"user_id": user_id, "preferences": load_user_preferences(_STORE, user_id)}


@app.post("/api/runs")
def start_run(body: StartRunRequest) -> dict[str, Any]:
    health_info = get_runtime_health(get_settings())
    if not health_info["llm_configured"]:
        raise HTTPException(
            status_code=400,
            detail="No LLM API key configured in .env. Set GEMINI_API_KEY, OPENAI_API_KEY, or ANTHROPIC_API_KEY.",
        )

    thread_id = f"web-{uuid.uuid4().hex[:10]}"
    initial = create_initial_state(
        raw_query=body.raw_query,
        user_id=body.user_id,
        seniority=body.seniority or None,
        work_mode=body.work_mode or None,
        currency=body.currency or None,
        require_plan_approval=body.require_plan_approval,
    )
    try:
        result = get_graph().invoke(initial, config={"configurable": {"thread_id": thread_id}})
        return _format_graph_response(thread_id, result, user_id=body.user_id)
    except Exception as exc:
        logger.exception("Error starting graph run")
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/api/runs/{thread_id}/resume")
def resume_run(thread_id: str, body: ResumeRunRequest) -> dict[str, Any]:
    graph = get_graph()
    cp = getattr(graph, "checkpointer", _CHECKPOINTER)
    st = getattr(graph, "store", _STORE)
    if (
        isinstance(cp, MemorySaver)
        and thread_id not in cp.storage
        and body.checkpoint_token
    ):
        _restore_thread_checkpoint(cp, st, thread_id, body.checkpoint_token)

    try:
        result = graph.invoke(
            Command(resume=body.resume_payload),
            config={"configurable": {"thread_id": thread_id}},
        )
        return _format_graph_response(thread_id, result, user_id=body.user_id)
    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("Error resuming graph run %s", thread_id)
        raise HTTPException(status_code=500, detail=str(exc)) from exc


_HTML_PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Talent Market Scout Agent</title>
  <style>
    :root {
      --bg: #0f172a;
      --panel: #1e293b;
      --border: #334155;
      --text: #f8fafc;
      --muted: #94a3b8;
      --accent: #38bdf8;
      --accent-dark: #0284c7;
      --green: #22c55e;
      --amber: #f59e0b;
      --red: #ef4444;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      background: var(--bg);
      color: var(--text);
      line-height: 1.5;
    }
    .container { max-width: 960px; margin: 0 auto; padding: 28px 20px 60px; }
    h1 { margin: 0 0 6px; font-size: 1.75rem; }
    .subtitle { color: var(--muted); margin: 0 0 20px; font-size: 0.95rem; }
    .card {
      background: var(--panel);
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: 20px;
      margin-bottom: 18px;
    }
    .row { display: grid; grid-template-columns: repeat(auto-fit, minmax(180px, 1fr)); gap: 12px; }
    label { display: block; font-size: 0.82rem; color: var(--muted); margin-bottom: 4px; }
    input, select, textarea {
      width: 100%;
      padding: 9px 11px;
      border-radius: 8px;
      border: 1px solid var(--border);
      background: #0f172a;
      color: var(--text);
      font-size: 0.92rem;
    }
    .checkbox-row { display: flex; align-items: center; gap: 8px; margin-top: 12px; font-size: 0.9rem; }
    .checkbox-row input { width: auto; }
    button {
      background: var(--accent);
      color: #0f172a;
      font-weight: 600;
      border: none;
      border-radius: 8px;
      padding: 10px 18px;
      cursor: pointer;
      font-size: 0.92rem;
      margin-top: 14px;
    }
    button:hover { background: #7dd3fc; }
    button.secondary { background: transparent; color: var(--accent); border: 1px solid var(--accent); margin-left: 8px; }
    button:disabled { opacity: 0.5; cursor: not-allowed; }
    .badge {
      display: inline-block;
      padding: 2px 9px;
      border-radius: 999px;
      font-size: 0.78rem;
      font-weight: 600;
    }
    .High, .Favourable { background: rgba(34,197,94,0.18); color: #86efac; border: 1px solid rgba(34,197,94,0.4); }
    .Medium, .Competitive { background: rgba(245,158,11,0.18); color: #fcd34d; border: 1px solid rgba(245,158,11,0.4); }
    .Low, .Hard { background: rgba(239,68,68,0.18); color: #fca5a5; border: 1px solid rgba(239,68,68,0.4); }
    .status-bar { display: flex; flex-wrap: wrap; gap: 10px; align-items: center; font-size: 0.85rem; margin-bottom: 16px; }
    .pill { background: #0f172a; border: 1px solid var(--border); border-radius: 999px; padding: 4px 12px; }
    .hidden { display: none; }
    .insight-item { border-left: 3px solid var(--accent); padding: 8px 12px; margin-bottom: 10px; background: rgba(15,23,42,0.5); border-radius: 0 8px 8px 0; }
    table { width: 100%; border-collapse: collapse; margin-top: 8px; font-size: 0.88rem; }
    th, td { text-align: left; padding: 7px 10px; border-bottom: 1px solid var(--border); }
    th { color: var(--muted); }
    pre { background: #0f172a; padding: 12px; border-radius: 8px; overflow-x: auto; font-size: 0.82rem; }
  </style>
</head>
<body>
  <div class="container">
    <h1>Talent Market Scout Agent</h1>
    <p class="subtitle">Human-in-the-loop LangGraph agent turning a hiring request into an evidence-backed market brief.</p>

    <div class="status-bar" id="healthBar">
      <span class="pill">Checking configuration...</span>
    </div>

    <div class="card">
      <div class="row">
        <div style="grid-column: span 2;">
          <label for="rawQuery">Hiring Request</label>
          <input id="rawQuery" placeholder='e.g. "Data Analyst, Bangalore" or "Engineer, Texas"' />
        </div>
        <div>
          <label for="userId">User ID (Long-Term Store)</label>
          <input id="userId" value="csm-demo" onchange="loadPrefs()" />
        </div>
      </div>
      <div class="row" style="margin-top: 12px;">
        <div>
          <label for="seniority">Seniority (optional)</label>
          <input id="seniority" placeholder="e.g. Senior, Mid" />
        </div>
        <div>
          <label for="workMode">Work Mode (optional)</label>
          <select id="workMode">
            <option value="">Auto / Saved preference</option>
            <option value="remote">Remote</option>
            <option value="hybrid">Hybrid</option>
            <option value="onsite">On-site</option>
            <option value="any">Any</option>
          </select>
        </div>
        <div>
          <label for="currency">Currency (optional)</label>
          <input id="currency" placeholder="e.g. INR, USD, GBP" />
        </div>
      </div>
      <div class="checkbox-row">
        <input type="checkbox" id="approvePlan" />
        <label for="approvePlan" style="margin:0; color: var(--text);">Pause for Search Plan approval before fetching postings (2nd HITL gate)</label>
      </div>
      <div id="prefHint" class="subtitle" style="margin:8px 0 0; font-size:0.82rem;"></div>
      <button id="startBtn" onclick="startScout()">Run Market Scout</button>
    </div>

    <div id="loadingCard" class="card hidden">
      <strong>Agent working...</strong> <span id="loadingText">Evaluating request and fetching postings.</span>
    </div>

    <div id="errorCard" class="card hidden" style="border-color: var(--red);">
      <strong style="color: #fca5a5;">Error</strong>
      <p id="errorText" style="margin: 6px 0 0;"></p>
    </div>

    <div id="clarifyCard" class="card hidden" style="border-color: var(--amber);">
      <span class="badge Medium">Paused at Step 2 — Clarification Needed</span>
      <p class="subtitle" id="clarifyReason" style="margin-top:8px;"></p>
      <div id="clarifyQuestions"></div>
      <button onclick="submitClarifications()">Resume with Answers</button>
    </div>

    <div id="planCard" class="card hidden" style="border-color: var(--accent);">
      <span class="badge" style="background: rgba(56,189,248,0.18); color: #7dd3fc;">Paused — Review / Edit Search Plan</span>
      <p class="subtitle" style="margin-top:8px;">Adjust title variants, location, or date window before calling the Jobs API.</p>
      <div class="row">
        <div>
          <label>Title Variants (comma-separated)</label>
          <input id="planTitles" />
        </div>
        <div>
          <label>Location</label>
          <input id="planLocation" />
        </div>
        <div>
          <label>Country Code</label>
          <input id="planCountry" />
        </div>
        <div>
          <label>Date Window (days)</label>
          <input id="planDays" type="number" min="7" max="180" />
        </div>
        <div>
          <label>Target Postings</label>
          <input id="planTarget" type="number" min="10" max="300" />
        </div>
      </div>
      <button onclick="submitPlanApproval()">Approve & Fetch Postings</button>
    </div>

    <div id="resultCard" class="card hidden"></div>
  </div>

  <script>
    let currentThreadId = null;
    let checkpointToken = null;
    let lastCompletedPayload = null;

    function esc(value) {
      return String(value ?? '')
        .replace(/&/g, '&amp;')
        .replace(/</g, '&lt;')
        .replace(/>/g, '&gt;')
        .replace(/"/g, '&quot;')
        .replace(/'/g, '&#39;');
    }

    async function loadHealth() {
      const res = await fetch('/api/health');
      const h = await res.json();
      const bar = document.getElementById('healthBar');
      bar.innerHTML = `
        <span class="pill">LLM: ${h.llm_configured ? '✅ ' + esc(h.active_llm_provider) : '❌ Missing .env key'}</span>
        <span class="pill">Adzuna Jobs API: ${h.adzuna_configured ? '✅ Configured' : (h.public_fallback_enabled ? '⚠️ Public fallback mode' : '❌ Missing')}</span>
      `;
    }

    async function loadPrefs() {
      const uid = document.getElementById('userId').value.trim() || 'default';
      const res = await fetch('/api/preferences/' + encodeURIComponent(uid));
      const data = await res.json();
      const prefs = data.preferences || {};
      const hint = document.getElementById('prefHint');
      if (Object.keys(prefs).length) {
        hint.textContent = `LangGraph Store memory for "${uid}": ${JSON.stringify(prefs)}`;
      } else {
        hint.textContent = `No saved preferences yet for "${uid}".`;
      }
    }

    function hideAllDynamic() {
      ['loadingCard','errorCard','clarifyCard','planCard','resultCard'].forEach(id => {
        document.getElementById(id).classList.add('hidden');
      });
    }

    function showError(msg) {
      hideAllDynamic();
      document.getElementById('errorText').textContent = msg;
      document.getElementById('errorCard').classList.remove('hidden');
    }

    function handleResponse(data) {
      hideAllDynamic();
      currentThreadId = data.thread_id;
      checkpointToken = data.checkpoint_token || null;

      if (data.status === 'interrupted') {
        const intr = data.interrupt || {};
        if (intr.type === 'clarification') {
          document.getElementById('clarifyReason').textContent =
            (intr.ambiguity_reasons || []).join(' • ');
          const qDiv = document.getElementById('clarifyQuestions');
          qDiv.innerHTML = '';
          (intr.questions || []).forEach((q, idx) => {
            qDiv.innerHTML += `
              <div style="margin-bottom:10px;">
                <label>${idx + 1}. ${esc(q)}</label>
                <input class="clarify-ans" placeholder="Type your answer..." />
              </div>`;
          });
          document.getElementById('clarifyCard').classList.remove('hidden');
          return;
        }
        if (intr.type === 'plan_approval') {
          const p = intr.search_plan || {};
          document.getElementById('planTitles').value = (p.title_variants || []).join(', ');
          document.getElementById('planLocation').value = p.location || '';
          document.getElementById('planCountry').value = p.country_code || 'us';
          document.getElementById('planDays').value = p.date_range_days || 30;
          document.getElementById('planTarget').value = p.target_postings || 60;
          document.getElementById('planCard').classList.remove('hidden');
          return;
        }
      }

      if (data.status === 'completed') {
        lastCompletedPayload = data;
        renderBrief(data.brief_json, data.brief_markdown);
        loadPrefs();
      }
    }

    async function startScout() {
      const rawQuery = document.getElementById('rawQuery').value.trim();
      if (!rawQuery) return showError('Please enter a hiring request.');

      hideAllDynamic();
      document.getElementById('loadingCard').classList.remove('hidden');
      document.getElementById('startBtn').disabled = true;

      try {
        const res = await fetch('/api/runs', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            raw_query: rawQuery,
            user_id: document.getElementById('userId').value.trim() || 'default',
            seniority: document.getElementById('seniority').value.trim() || null,
            work_mode: document.getElementById('workMode').value || null,
            currency: document.getElementById('currency').value.trim() || null,
            require_plan_approval: document.getElementById('approvePlan').checked
          })
        });
        const data = await res.json();
        if (!res.ok) throw new Error(data.detail || 'Run failed');
        handleResponse(data);
      } catch (err) {
        showError(err.message);
      } finally {
        document.getElementById('startBtn').disabled = false;
      }
    }

    async function submitClarifications() {
      const answers = Array.from(document.querySelectorAll('.clarify-ans')).map(el => el.value.trim() || 'No preference');
      await resumeWith({ answers });
    }

    async function submitPlanApproval() {
      const variants = document.getElementById('planTitles').value.split(',').map(s => s.trim()).filter(Boolean);
      await resumeWith({
        approved: true,
        search_plan: {
          title_variants: variants,
          location: document.getElementById('planLocation').value.trim(),
          country_code: document.getElementById('planCountry').value.trim() || 'us',
          date_range_days: Number(document.getElementById('planDays').value || 30),
          target_postings: Number(document.getElementById('planTarget').value || 60)
        }
      });
    }

    async function resumeWith(resumePayload) {
      hideAllDynamic();
      document.getElementById('loadingCard').classList.remove('hidden');
      document.getElementById('loadingText').textContent = 'Resuming LangGraph execution from checkpoint...';
      try {
        const res = await fetch(`/api/runs/${encodeURIComponent(currentThreadId)}/resume`, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            resume_payload: resumePayload,
            checkpoint_token: checkpointToken,
            user_id: document.getElementById('userId').value.trim() || 'default'
          })
        });
        const data = await res.json();
        if (!res.ok) throw new Error(data.detail || 'Resume failed');
        handleResponse(data);
      } catch (err) {
        showError(err.message);
      }
    }

    function renderBrief(b, md) {
      const m = b.metrics;
      const c = m.compensation;
      const outlookCls = b.hiring_outlook.rating.startsWith('Hard') ? 'Hard' : b.hiring_outlook.rating;
      const fmt = v => v === null || v === undefined ? 'N/A' : `${c.currency} ${Math.round(v).toLocaleString()}`;

      const insightsHtml = (b.insights || []).map(i => `
        <div class="insight-item">
          <span class="badge ${esc(i.confidence)}">${esc(i.confidence)} (${esc(i.evidence_postings)} postings)</span>
          <strong> [${esc(i.category)}]</strong> ${esc(i.finding)}
          <div style="color:var(--muted); font-size:0.82rem; margin-top:4px;">${esc(i.confidence_rationale)}</div>
        </div>`).join('');

      const skillsRows = (m.top_skills || []).slice(0, 10).map(s =>
        `<tr><td>${esc(s.skill)}</td><td>${esc(s.posting_count)}</td><td>${esc(s.share_pct)}%</td></tr>`
      ).join('');

      const card = document.getElementById('resultCard');
      card.innerHTML = `
        <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:10px;">
          <div>
            <h2 style="margin:0;">${esc(b.role)} — ${esc(b.location)}</h2>
            <span class="subtitle">Thread: ${esc(currentThreadId)} • Generated ${esc(b.generated_at)}</span>
          </div>
          <span class="badge ${esc(outlookCls)}">${esc(b.hiring_outlook.rating)}: ${esc(b.hiring_outlook.one_line_reason)}</span>
        </div>

        <p style="margin-top:14px;">${esc(b.summary)}</p>

        <h3>Key Insights</h3>
        ${insightsHtml}

        <h3>Recommendations</h3>
        <ul>
          <li><strong>Suggested Title:</strong> ${esc(b.recommendations.suggested_job_title)}</li>
          <li><strong>Salary Band:</strong> ${esc(b.recommendations.salary_band)}</li>
          <li><strong>Top Skills to Lead JD:</strong> ${(b.recommendations.top_skills_to_lead || []).map(esc).join(', ')}</li>
          <li><strong>Sourcing Notes:</strong> ${esc(b.recommendations.sourcing_notes)}</li>
        </ul>

        <h3>Verified Market Snapshot</h3>
        <table>
          <tr><th>Metric</th><th>Value</th></tr>
          <tr><td>Relevant Postings Analysed</td><td>${esc(m.relevant_postings_count)} (deduped: ${esc(m.deduped_postings_count)}, raw: ${esc(m.raw_postings_count)})</td></tr>
          <tr><td>Posted Last 7d / 30d</td><td>${esc(m.recent_7d_count)} / ${esc(m.recent_30d_count)}</td></tr>
          <tr><td>Pay Disclosure Rate</td><td>${esc(c.disclosure_share_pct)}% (${esc(c.disclosed_count)}/${esc(c.total_relevant_postings)})</td></tr>
          <tr><td>Middle 50% Annual Pay (P25–P75)</td><td>${esc(fmt(c.p25_pay))} – ${esc(fmt(c.p75_pay))}</td></tr>
          <tr><td>Median Annual Pay (P50)</td><td>${esc(fmt(c.median_pay))}</td></tr>
        </table>

        ${skillsRows ? `<h3>Top Requested Skills</h3><table><tr><th>Skill</th><th>Postings</th><th>Share</th></tr>${skillsRows}</table>` : ''}

        <h3>Run Notes</h3>
        <ul>
          <li><strong>Sources:</strong> ${(b.run_notes.data_sources || []).map(esc).join(', ') || 'None'}</li>
          <li><strong>Search Retries Used:</strong> ${esc(b.run_notes.search_retries_used)}</li>
          <li><strong>Batches Processed:</strong> ${esc(b.run_notes.batches_processed)}</li>
          <li><strong>Assumptions:</strong> ${(b.run_notes.assumptions || []).map(esc).join(' | ') || 'None'}</li>
          ${(b.run_notes.warnings || []).length ? `<li><strong>Warnings:</strong> ${b.run_notes.warnings.map(esc).join(' | ')}</li>` : ''}
        </ul>

        <div>
          <button onclick="downloadFile('brief.json', JSON.stringify(lastCompletedPayload.brief_json, null, 2), 'application/json')">Download JSON</button>
          <button class="secondary" onclick="downloadFile('brief.md', lastCompletedPayload.brief_markdown, 'text/markdown')">Download Markdown</button>
        </div>
      `;
      card.classList.remove('hidden');
    }

    function downloadFile(name, content, type) {
      const blob = new Blob([content], { type });
      const a = document.createElement('a');
      a.href = URL.createObjectURL(blob);
      a.download = name;
      a.click();
    }

    loadHealth();
    loadPrefs();
  </script>
</body>
</html>
"""


@app.get("/", response_class=HTMLResponse)
def index() -> HTMLResponse:
    return HTMLResponse(_HTML_PAGE)


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app:app", host="127.0.0.1", port=8000, reload=True)
