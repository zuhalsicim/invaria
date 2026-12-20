"""FastAPI verification service with W3C traceparent, Prometheus metrics, and RLS ledger."""

from __future__ import annotations

import os
import re
import secrets
import threading
from collections import Counter
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Annotated, Any

from fastapi import Body, Depends, FastAPI, Header, HTTPException, Request, Response
from fastapi.responses import HTMLResponse, PlainTextResponse

from invaria import __version__
from invaria.core.catalog import serialize_gate_catalog_item, suggest_gate_names
from invaria.core.config import SuiteManifest
from invaria.core.models import GateReport, SuiteReport, Verdict
from invaria.core.registry import get_gate, list_gates
from invaria.core.runner import run_manifest, run_single_gate
from invaria.demo import build_demo_manifest
from invaria.storage.ledger import (
    AuditLedger,
    PostgresRlsAuditLedger,
    SqliteAuditLedger,
    validate_tenant_id,
)

_TRACEPARENT_RE = re.compile(r"^00-(?!0{32})[0-9a-f]{32}-(?!0{16})[0-9a-f]{16}-[0-9a-f]{2}$")


class _MetricsRegistry:
    """Thread-safe in-memory Prometheus counter store scoped to an application instance."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._runs_by_verdict: Counter[str] = Counter({v.value: 0 for v in Verdict})
        self._gates_by_domain_verdict: Counter[tuple[str, str]] = Counter()

    def observe_gate(self, report: GateReport) -> None:
        with self._lock:
            self._gates_by_domain_verdict[(report.domain, report.verdict.value)] += 1

    def observe_suite(self, report: SuiteReport) -> None:
        with self._lock:
            self._runs_by_verdict[report.verdict.value] += 1
            for gate in report.gates:
                self._gates_by_domain_verdict[(gate.domain, gate.verdict.value)] += 1

    def render_prometheus(self) -> str:
        with self._lock:
            runs_snapshot = dict(sorted(self._runs_by_verdict.items()))
            gates_snapshot = dict(sorted(self._gates_by_domain_verdict.items()))

        lines = [
            "# HELP invaria_runs_total Total verification suite runs grouped by aggregate verdict.",
            "# TYPE invaria_runs_total counter",
        ]
        for verdict, count in runs_snapshot.items():
            lines.append(f'invaria_runs_total{{verdict="{verdict}"}} {count}')

        lines.extend(
            [
                "# HELP invaria_gate_executions_total Total gate executions by domain and verdict.",
                "# TYPE invaria_gate_executions_total counter",
            ]
        )
        for (domain, verdict), count in gates_snapshot.items():
            lines.append(
                f'invaria_gate_executions_total{{domain="{domain}",verdict="{verdict}"}} {count}'
            )
        return "\n".join(lines) + "\n"


def _resolve_traceparent(incoming: str | None) -> str:
    if incoming is not None:
        candidate = incoming.strip().lower()
        if _TRACEPARENT_RE.fullmatch(candidate) is not None:
            return candidate
    return f"00-{secrets.token_hex(16)}-{secrets.token_hex(8)}-01"


def _extract_tenant_id(
    x_tenant_id: Annotated[str, Header(alias="X-Tenant-ID")] = "default",
) -> str:
    try:
        return validate_tenant_id(x_tenant_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


def _build_default_ledger(ledger_path: Path | None) -> AuditLedger:
    if ledger_path is not None:
        return SqliteAuditLedger(ledger_path)
    pg_dsn = os.environ.get("INVARIA_POSTGRES_DSN", "").strip()
    if pg_dsn:
        return PostgresRlsAuditLedger(pg_dsn)
    default_sqlite = Path(
        os.environ.get("INVARIA_LEDGER_PATH", ".invaria-state/audit_ledger.sqlite3")
    )
    return SqliteAuditLedger(default_sqlite)


def _lookup_gate_or_404(gate_name: str) -> Any:
    try:
        return get_gate(gate_name)
    except KeyError as exc:
        all_names = [g.name for g in list_gates()]
        suggestions = suggest_gate_names(gate_name, all_names)
        hint = f" Did you mean: {', '.join(suggestions)}?" if suggestions else ""
        raise HTTPException(
            status_code=404,
            detail=f"Unknown gate '{gate_name}'.{hint}",
        ) from exc


_MISSION_CONTROL_HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Invaria Mission Control</title>
  <style>
    :root {
      --bg: #0b101b;
      --panel: #131b2e;
      --panel-alt: #182238;
      --border: #263453;
      --text: #e6edf7;
      --muted: #93a4c3;
      --pass: #10b981;
      --fail: #ef4444;
      --hold: #f59e0b;
      --power: #a78bfa;
      --accent: #38bdf8;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      font-family: ui-sans-serif, system-ui, -apple-system, Segoe UI, Roboto, sans-serif;
      background: var(--bg);
      color: var(--text);
      line-height: 1.5;
    }
    header {
      border-bottom: 1px solid var(--border);
      background: #0e1525;
      padding: 1.15rem 1.5rem;
      display: flex;
      flex-wrap: wrap;
      justify-content: space-between;
      align-items: center;
      gap: 1rem;
    }
    .brand { min-width: 0; }
    .brand h1 { margin: 0; font-size: 1.35rem; letter-spacing: 0.02em; }
    .brand p { margin: 0.2rem 0 0; color: var(--muted); font-size: 0.88rem; }
    .tenant-bar {
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      gap: 0.6rem;
      font-size: 0.85rem;
    }
    .tenant-bar input {
      background: var(--panel);
      border: 1px solid var(--border);
      color: var(--text);
      padding: 0.45rem 0.7rem;
      border-radius: 6px;
      font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
      width: 150px;
    }
    main { max-width: 1260px; margin: 0 auto; padding: 1.5rem 1.5rem 3rem; }
    .controls {
      display: flex;
      flex-wrap: wrap;
      gap: 0.75rem;
      margin-bottom: 1.25rem;
      align-items: center;
    }
    button {
      cursor: pointer;
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 0.6rem 1rem;
      font-weight: 600;
      font-size: 0.88rem;
      color: var(--text);
      background: var(--panel-alt);
      transition: filter 0.15s ease, border-color 0.15s ease;
    }
    button:hover:enabled { filter: brightness(1.15); }
    button:disabled { opacity: 0.5; cursor: not-allowed; }
    .btn-pass { background: #064e3b; border-color: #059669; }
    .btn-audit { background: #7f1d1d; border-color: #dc2626; }
    .btn-accent { background: #0c4a6e; border-color: #0284c7; }
    .legend-bar {
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(min(100%, 250px), 1fr));
      gap: 0.75rem;
      background: var(--panel);
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 0.85rem 1rem;
      margin-bottom: 1.25rem;
      font-size: 0.82rem;
    }
    .legend-item {
      display: flex;
      align-items: baseline;
      gap: 0.5rem;
      min-width: 0;
      color: var(--muted);
    }
    .status-strip {
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(min(100%, 210px), 1fr));
      gap: 1rem;
      margin-bottom: 1.5rem;
    }
    .stat-card {
      background: var(--panel);
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 0.95rem 1.1rem;
      min-width: 0;
    }
    .stat-label {
      color: var(--muted);
      font-size: 0.76rem;
      text-transform: uppercase;
      letter-spacing: 0.05em;
    }
    .stat-value {
      font-size: 1.2rem;
      font-weight: 700;
      margin-top: 0.3rem;
      font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
      overflow-wrap: anywhere;
    }
    .pill {
      display: inline-block;
      padding: 0.15rem 0.55rem;
      border-radius: 999px;
      font-size: 0.75rem;
      font-weight: 700;
      font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
      white-space: nowrap;
    }
    .pill-PASS { background: rgba(16, 185, 129, 0.18); color: #34d399; }
    .pill-FAIL { background: rgba(239, 68, 68, 0.2); color: #f87171; }
    .pill-HOLD { background: rgba(245, 158, 11, 0.2); color: #fbbf24; }
    .pill-INSUFFICIENT_POWER { background: rgba(167, 139, 250, 0.22); color: #c4b5fd; }
    .filter-pills {
      display: flex;
      flex-wrap: wrap;
      gap: 0.5rem;
      margin-bottom: 1rem;
    }
    .filter-pill {
      padding: 0.4rem 0.85rem;
      border-radius: 999px;
      font-size: 0.82rem;
      font-weight: 600;
      background: var(--panel);
      border: 1px solid var(--border);
      color: var(--muted);
    }
    .filter-pill.active {
      background: rgba(56, 189, 248, 0.16);
      border-color: var(--accent);
      color: var(--text);
    }
    .grid {
      display: grid;
      grid-template-columns: repeat(auto-fill, minmax(min(100%, 340px), 1fr));
      gap: 1rem;
      margin-bottom: 2rem;
    }
    .gate-card {
      background: var(--panel);
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 1rem 1.15rem;
      min-width: 0;
    }
    .gate-head {
      display: flex;
      justify-content: space-between;
      align-items: center;
      gap: 0.5rem;
      margin-bottom: 0.5rem;
      min-width: 0;
    }
    .gate-name {
      font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
      font-size: 0.88rem;
      font-weight: 600;
      color: var(--accent);
      overflow-wrap: anywhere;
    }
    .gate-summary { font-size: 0.88rem; color: var(--text); margin: 0.35rem 0 0.6rem; }
    .finding {
      margin-top: 0.5rem;
      padding: 0.55rem 0.7rem;
      background: rgba(239, 68, 68, 0.1);
      border-left: 3px solid var(--fail);
      border-radius: 4px;
      font-size: 0.82rem;
      overflow-wrap: anywhere;
    }
    .playground {
      background: var(--panel);
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: 1.2rem;
      margin-bottom: 2rem;
      display: grid;
      grid-template-columns: minmax(0, 1.05fr) minmax(0, 0.95fr);
      gap: 1.25rem;
    }
    @media (max-width: 860px) {
      .playground { grid-template-columns: minmax(0, 1fr); }
      header, main { padding-left: 1rem; padding-right: 1rem; }
    }
    .pg-col { min-width: 0; }
    .pg-select, .pg-textarea {
      width: 100%;
      background: #0d1424;
      border: 1px solid var(--border);
      border-radius: 8px;
      color: var(--text);
      padding: 0.6rem 0.75rem;
      font-size: 0.86rem;
    }
    .pg-textarea {
      font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
      min-height: 185px;
      resize: vertical;
      margin-top: 0.55rem;
      line-height: 1.45;
    }
    .pg-why-box {
      background: var(--panel-alt);
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 0.75rem 0.9rem;
      margin: 0.75rem 0;
      font-size: 0.84rem;
    }
    .pg-why-label {
      font-size: 0.75rem;
      font-weight: 700;
      text-transform: uppercase;
      letter-spacing: 0.04em;
      color: var(--accent);
      margin-bottom: 0.25rem;
    }
    .pg-param-list {
      margin: 0.5rem 0 0;
      padding-left: 1.1rem;
      color: var(--muted);
      font-size: 0.8rem;
    }
    .pg-actions {
      display: flex;
      flex-wrap: wrap;
      gap: 0.55rem;
      margin-top: 0.65rem;
    }
    .pg-result-box {
      background: #0d1424;
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 0.95rem;
      min-height: 260px;
      min-width: 0;
    }
    .table-wrap {
      width: 100%;
      overflow-x: auto;
      -webkit-overflow-scrolling: touch;
      border: 1px solid var(--border);
      border-radius: 10px;
      background: var(--panel);
    }
    table {
      width: 100%;
      border-collapse: collapse;
      font-size: 0.84rem;
    }
    th, td {
      padding: 0.65rem 0.85rem;
      text-align: left;
      border-bottom: 1px solid var(--border);
    }
    tr:last-child td { border-bottom: none; }
    th { background: var(--panel-alt); color: var(--muted); font-weight: 600; }
    code { font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 0.81rem; }
    .section-title { font-size: 1.05rem; margin: 1.5rem 0 0.75rem; }
    .empty-hint { color: var(--muted); font-size: 0.86rem; padding: 0.5rem 0; }
  </style>
</head>
<body>
  <header>
    <div class="brand">
      <h1>Invaria Mission Control</h1>
      <p>Scientific, Physical, Biomolecular, Statistical &amp; Safety Invariant Control Plane</p>
    </div>
    <div class="tenant-bar">
      <label for="tenantInput">Tenant (RLS):</label>
      <input id="tenantInput" type="text" value="default" maxlength="64" />
      <button id="refreshBtn" type="button">Refresh Ledger</button>
    </div>
  </header>
  <main>
    <div class="controls">
      <button id="btnPassing" class="btn-pass" type="button">
        Run Passing Baseline (5 Domains)
      </button>
      <button id="btnFailures" class="btn-audit" type="button">
        Run Silent-Bug Audit (Catch 5 Hidden Failures)
      </button>
      <button id="btnSarif" type="button" disabled>Download SARIF 2.1.0</button>
      <button id="btnMarkdown" type="button" disabled>Copy Markdown</button>
      <span id="toast" style="color: var(--muted); font-size: 0.85rem;"></span>
    </div>

    <div class="legend-bar" aria-label="Four-State Verdict Legend">
      <div class="legend-item">
        <span class="pill pill-PASS">PASS</span>
        <span>invariant holds</span>
      </div>
      <div class="legend-item">
        <span class="pill pill-HOLD">HOLD</span>
        <span>rescued by exact fallback or borderline</span>
      </div>
      <div class="legend-item">
        <span class="pill pill-INSUFFICIENT_POWER">INSUFFICIENT_POWER</span>
        <span>benchmark sample too small to prove non-regression</span>
      </div>
      <div class="legend-item">
        <span class="pill pill-FAIL">FAIL</span>
        <span>invariant violated</span>
      </div>
    </div>

    <div class="status-strip">
      <div class="stat-card">
        <div class="stat-label">Latest Suite Verdict</div>
        <div id="statVerdict" class="stat-value">-</div>
      </div>
      <div class="stat-card">
        <div class="stat-label">Latest Run ID</div>
        <div id="statRunId" class="stat-value">-</div>
      </div>
      <div class="stat-card">
        <div class="stat-label">Registered Gates</div>
        <div id="statGates" class="stat-value">15</div>
      </div>
      <div class="stat-card">
        <div class="stat-label">SHA-256 Hash-Chain Ledger</div>
        <div id="statChain" class="stat-value">VERIFIED</div>
      </div>
    </div>

    <h2 class="section-title">Interactive Single-Gate Playground</h2>
    <section class="playground" aria-label="Single-Gate Playground">
      <div class="pg-col">
        <label for="pgGateSelect" style="font-size:0.82rem;color:var(--muted);">
          Select Verification Gate (15 Registered):
        </label>
        <select id="pgGateSelect" class="pg-select"></select>
        <div class="pg-why-box">
          <div class="pg-why-label">Why standard tests miss this</div>
          <div id="pgWhyText">Select a gate to inspect its domain invariant and parameters.</div>
          <ul id="pgParamList" class="pg-param-list"></ul>
        </div>
        <div class="pg-actions">
          <button id="btnLoadPassing" type="button">Load Passing Preset</button>
          <button id="btnLoadBuggy" type="button">Load Buggy Preset</button>
          <button id="btnRunGate" class="btn-accent" type="button">Run Gate</button>
        </div>
        <textarea id="pgParams" class="pg-textarea" spellcheck="false">{}</textarea>
      </div>
      <div class="pg-col">
        <div style="font-size:0.82rem;color:var(--muted);margin-bottom:0.35rem;">
          Live Gate Verdict, Metrics &amp; Remediation:
        </div>
        <div id="pgResult" class="pg-result-box">
          <div class="empty-hint">
            Choose a preset or edit the JSON parameters, then click Run Gate.
          </div>
        </div>
      </div>
    </section>

    <h2 class="section-title">Gate Execution Telemetry</h2>
    <div id="domainFilters" class="filter-pills" role="tablist" aria-label="Domain Filters">
      <button type="button" class="filter-pill active" data-domain="all">All Domains</button>
      <button type="button" class="filter-pill" data-domain="precision">Precision</button>
      <button type="button" class="filter-pill" data-domain="physics_sim">Physics &amp; Sim</button>
      <button type="button" class="filter-pill" data-domain="bio_imaging">Bio &amp; Imaging</button>
      <button type="button" class="filter-pill" data-domain="stats_eval">Stats &amp; Eval</button>
      <button type="button" class="filter-pill" data-domain="agent_data_safety">
        Agent &amp; Data Safety
      </button>
    </div>
    <div id="gateGrid" class="grid">
      <div class="empty-hint">
        Run a suite above to populate domain telemetry cards.
      </div>
    </div>

    <h2 class="section-title">Tenant-Isolated Audit Ledger</h2>
    <div class="table-wrap">
      <table>
        <thead>
          <tr>
            <th>Run ID</th>
            <th>Suite</th>
            <th>Verdict</th>
            <th>Gates</th>
            <th>Prev Hash &rarr; Entry Hash (SHA-256)</th>
          </tr>
        </thead>
        <tbody id="ledgerBody"></tbody>
      </table>
    </div>
  </main>

  <script>
    let currentReport = null;
    let activeDomainFilter = "all";
    let gateCatalogCache = {};

    function escapeHtml(raw) {
      const str = String(raw === null || raw === undefined ? "" : raw);
      return str
        .replace(/&/g, "&amp;")
        .replace(/</g, "&lt;")
        .replace(/>/g, "&gt;")
        .replace(/"/g, "&quot;")
        .replace(/'/g, "&#39;");
    }

    function tenantHeaders() {
      const t = document.getElementById("tenantInput").value.trim() || "default";
      return { "X-Tenant-ID": t, "Content-Type": "application/json" };
    }

    function setToast(msg) {
      document.getElementById("toast").textContent = msg;
    }

    function toMarkdown(rep) {
      const lines = [
        `# Invaria Verification Report: ${rep.suite_name}`,
        "",
        `- **Overall Verdict:** \`${rep.verdict}\``,
        `- **Run ID:** \`${rep.run_id}\``,
        `- **Tenant:** \`${rep.tenant_id}\``,
        "",
        "| Gate | Domain | Verdict | Summary |",
        "| :--- | :--- | :---: | :--- |"
      ];
      for (const g of rep.gates) {
        lines.push(`| \`${g.gate_name}\` | \`${g.domain}\` | \`${g.verdict}\` | ${g.summary} |`);
      }
      return lines.join("\n");
    }

    function renderFindingsHtml(findings) {
      return (findings || []).map(f => {
        const sev = escapeHtml(String(f.severity || "").toUpperCase());
        const code = escapeHtml(f.code);
        const msg = escapeHtml(f.message);
        const rem = f.remediation
          ? ` <em>Fix: ${escapeHtml(f.remediation)}</em>`
          : "";
        return `<div class="finding"><strong>[${sev}] ${code}:</strong> ${msg}${rem}</div>`;
      }).join("");
    }

    function renderGateGrid() {
      const grid = document.getElementById("gateGrid");
      grid.innerHTML = "";
      if (currentReport === null) {
        grid.innerHTML =
          `<div class="empty-hint">` +
          `Run a suite above to populate domain telemetry cards.</div>`;
        return;
      }
      const visible = currentReport.gates.filter(g =>
        activeDomainFilter === "all" ? true : g.domain === activeDomainFilter
      );
      if (visible.length === 0) {
        const domCode = escapeHtml(activeDomainFilter);
        grid.innerHTML =
          `<div class="empty-hint">No gates in the current report match ` +
          `domain filter <code>${domCode}</code>.</div>`;
        return;
      }
      for (const g of visible) {
        const card = document.createElement("div");
        card.className = "gate-card";
        const verdictSafe = escapeHtml(g.verdict);
        const durMs = Number(g.duration_ms).toFixed(2);
        const findingsHtml = renderFindingsHtml(g.findings);
        card.innerHTML = `
          <div class="gate-head">
            <span class="gate-name">${escapeHtml(g.gate_name)}</span>
            <span class="pill pill-${verdictSafe}">${verdictSafe}</span>
          </div>
          <div style="font-size:0.76rem;color:var(--muted);">
            Domain: <code>${escapeHtml(g.domain)}</code> &bull; ${durMs} ms
          </div>
          <div class="gate-summary">${escapeHtml(g.summary)}</div>
          ${findingsHtml}
        `;
        grid.appendChild(card);
      }
    }

    function renderReport(rep) {
      currentReport = rep;
      const verdictSafe = escapeHtml(rep.verdict);
      document.getElementById("statVerdict").innerHTML =
        `<span class="pill pill-${verdictSafe}">${verdictSafe}</span>`;
      document.getElementById("statRunId").textContent = rep.run_id;
      document.getElementById("btnSarif").disabled = false;
      document.getElementById("btnMarkdown").disabled = false;
      renderGateGrid();
    }

    async function refreshLedger() {
      const res = await fetch("/v1/runs", { headers: tenantHeaders() });
      if (res.ok === false) {
        setToast("Invalid tenant header.");
        return;
      }
      const data = await res.json();
      document.getElementById("statChain").textContent =
        data.chain_valid ? "VERIFIED" : "TAMPERED";
      document.getElementById("statChain").style.color =
        data.chain_valid ? "var(--pass)" : "var(--fail)";
      const tbody = document.getElementById("ledgerBody");
      tbody.innerHTML = "";
      for (const r of data.runs) {
        const tr = document.createElement("tr");
        const verdictSafe = escapeHtml(r.verdict);
        tr.innerHTML = `
          <td><code>${escapeHtml(r.run_id)}</code></td>
          <td>${escapeHtml(r.suite_name)}</td>
          <td><span class="pill pill-${verdictSafe}">${verdictSafe}</span></td>
          <td>${escapeHtml(r.gate_count)}</td>
          <td>
            <code>${escapeHtml(String(r.prev_hash).slice(0, 10))}&hellip; &rarr;
            ${escapeHtml(String(r.entry_hash).slice(0, 10))}&hellip;</code>
          </td>
        `;
        tbody.appendChild(tr);
      }
    }

    async function triggerDemo(mode) {
      setToast(`Running ${mode} suite...`);
      const res = await fetch(`/v1/demo/${mode}`, {
        method: "POST",
        headers: tenantHeaders()
      });
      if (res.ok === false) {
        const err = await res.json();
        setToast(`Error: ${err.detail || res.status}`);
        return;
      }
      const report = await res.json();
      renderReport(report);
      await refreshLedger();
      setToast(`Completed ${report.run_id} (${report.verdict}).`);
    }

    async function fetchGateCatalog(gateName) {
      if (gateCatalogCache[gateName]) {
        return gateCatalogCache[gateName];
      }
      const res = await fetch(`/v1/gates/${encodeURIComponent(gateName)}`);
      if (res.ok === false) return null;
      const info = await res.json();
      gateCatalogCache[gateName] = info;
      return info;
    }

    async function selectPlaygroundGate(gateName, presetKind) {
      const info = await fetchGateCatalog(gateName);
      if (info === null) return;
      document.getElementById("pgWhyText").textContent = info.plain_why;
      const listEl = document.getElementById("pgParamList");
      listEl.innerHTML = (info.key_params || []).slice(0, 4).map(p =>
        `<li><code>${escapeHtml(p.name)}</code> ` +
        `(<code>${escapeHtml(p.type_and_default)}</code>): ` +
        `${escapeHtml(p.description)}</li>`
      ).join("");
      const sample = presetKind === "failing" ? info.failing_example : info.passing_example;
      document.getElementById("pgParams").value = JSON.stringify(sample, null, 2);
    }

    function renderSingleGateResult(rep) {
      const box = document.getElementById("pgResult");
      const verdictSafe = escapeHtml(rep.verdict);
      const durMs = Number(rep.duration_ms).toFixed(2);
      const metricEntries = Object.entries(rep.metrics || {});
      const metricsTable = metricEntries.length > 0
        ? `<div class="table-wrap" style="margin-top:0.65rem;">
             <table>
               <thead><tr><th>Metric</th><th>Measured Value</th></tr></thead>
               <tbody>${metricEntries.map(([k, v]) =>
                 `<tr><td><code>${escapeHtml(k)}</code></td>` +
                 `<td><code>${escapeHtml(v)}</code></td></tr>`
               ).join("")}</tbody>
             </table>
           </div>`
        : "";
      const findingsHtml = renderFindingsHtml(rep.findings);
      box.innerHTML = `
        <div class="gate-head">
          <span class="gate-name">${escapeHtml(rep.gate_name)}</span>
          <span class="pill pill-${verdictSafe}">${verdictSafe}</span>
        </div>
        <div style="font-size:0.78rem;color:var(--muted);">
          Domain: <code>${escapeHtml(rep.domain)}</code> &bull; ${durMs} ms
        </div>
        <div class="gate-summary">${escapeHtml(rep.summary)}</div>
        ${findingsHtml}
        ${metricsTable}
      `;
    }

    async function runPlaygroundGate() {
      const gateName = document.getElementById("pgGateSelect").value;
      if (gateName === "") return;
      let parsedParams = {};
      try {
        parsedParams = JSON.parse(document.getElementById("pgParams").value || "{}");
      } catch (err) {
        const errMsg = escapeHtml(err.message);
        document.getElementById("pgResult").innerHTML =
          `<div class="finding"><strong>[JSON ERROR]</strong> ` +
          `Invalid parameter JSON: ${errMsg}</div>`;
        return;
      }
      const res = await fetch(`/v1/gates/${encodeURIComponent(gateName)}/run`, {
        method: "POST",
        headers: tenantHeaders(),
        body: JSON.stringify({ params: parsedParams })
      });
      const payload = await res.json();
      if (res.ok === false) {
        const apiErr = escapeHtml(payload.detail || res.status);
        document.getElementById("pgResult").innerHTML =
          `<div class="finding"><strong>[API ERROR]</strong> ${apiErr}</div>`;
        return;
      }
      renderSingleGateResult(payload);
    }

    async function initPlayground() {
      const res = await fetch("/v1/gates");
      if (res.ok === false) return;
      const gates = await res.json();
      const sel = document.getElementById("pgGateSelect");
      sel.innerHTML = gates.map(g => {
        const gName = escapeHtml(g.name);
        const gDom = escapeHtml(g.domain);
        return `<option value="${gName}">${gName} (${gDom})</option>`;
      }).join("");
      if (gates.length > 0) {
        await selectPlaygroundGate(gates[0].name, "passing");
      }
    }

    document.getElementById("domainFilters").addEventListener("click", (ev) => {
      const btn = ev.target.closest(".filter-pill");
      if (btn === null) return;
      activeDomainFilter = btn.getAttribute("data-domain") || "all";
      for (const el of document.querySelectorAll(".filter-pill")) {
        el.classList.toggle("active", el === btn);
      }
      renderGateGrid();
    });

    document.getElementById("pgGateSelect").addEventListener("change", (ev) => {
      selectPlaygroundGate(ev.target.value, "passing");
    });
    document.getElementById("btnLoadPassing").addEventListener("click", () => {
      selectPlaygroundGate(document.getElementById("pgGateSelect").value, "passing");
    });
    document.getElementById("btnLoadBuggy").addEventListener("click", () => {
      selectPlaygroundGate(document.getElementById("pgGateSelect").value, "failing");
    });
    document.getElementById("btnRunGate").addEventListener("click", runPlaygroundGate);

    document.getElementById("btnPassing").addEventListener("click", () => triggerDemo("passing"));
    document.getElementById("btnFailures").addEventListener(
      "click", () => triggerDemo("showcase_failures")
    );
    document.getElementById("refreshBtn").addEventListener("click", refreshLedger);

    document.getElementById("btnSarif").addEventListener("click", async () => {
      if (currentReport === null) return;
      const res = await fetch(`/v1/runs/${currentReport.run_id}/sarif`, {
        headers: tenantHeaders()
      });
      if (res.ok === false) return;
      const blob = new Blob([JSON.stringify(await res.json(), null, 2)], {
        type: "application/sarif+json"
      });
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = `${currentReport.run_id}.sarif.json`;
      a.click();
      URL.revokeObjectURL(url);
    });

    document.getElementById("btnMarkdown").addEventListener("click", async () => {
      if (currentReport === null) return;
      await navigator.clipboard.writeText(toMarkdown(currentReport));
      setToast("Markdown report copied to clipboard.");
    });

    fetch("/healthz").then(r => r.json()).then(d => {
      document.getElementById("statGates").textContent = String(d.registered_gates);
    });
    initPlayground();
    refreshLedger();
  </script>
</body>
</html>
"""


def create_app(ledger_path: Path | None = None) -> FastAPI:
    """Creates a configured FastAPI verification control plane instance."""
    ledger: AuditLedger = _build_default_ledger(ledger_path)
    metrics = _MetricsRegistry()

    fastapi_app = FastAPI(
        title="Invaria Control Plane",
        version=__version__,
        description=(
            "Multi-tenant scientific, physical, biomolecular, statistical, "
            "and agent/data safety verification service."
        ),
    )

    @fastapi_app.middleware("http")
    async def traceparent_middleware(
        request: Request,
        call_next: Callable[[Request], Awaitable[Response]],
    ) -> Response:
        traceparent = _resolve_traceparent(request.headers.get("traceparent"))
        response = await call_next(request)
        response.headers["X-Traceparent"] = traceparent
        return response

    @fastapi_app.get("/", response_class=HTMLResponse)
    def mission_control() -> HTMLResponse:
        return HTMLResponse(content=_MISSION_CONTROL_HTML)

    @fastapi_app.get("/healthz")
    def healthz() -> dict[str, Any]:
        gates = list_gates()
        return {
            "status": "ok",
            "version": __version__,
            "registered_gates": len(gates),
        }

    @fastapi_app.get("/metrics", response_class=PlainTextResponse)
    def prometheus_metrics() -> Response:
        return Response(
            content=metrics.render_prometheus(),
            media_type="text/plain; version=0.0.4; charset=utf-8",
        )

    @fastapi_app.get("/v1/gates")
    def get_registered_gates() -> list[dict[str, Any]]:
        return [
            {
                "name": g.name,
                "domain": g.domain,
                "description": g.description,
                "source_repos": list(g.source_repos),
            }
            for g in list_gates()
        ]

    @fastapi_app.post("/v1/gates/{gate_name:path}/run", response_model=GateReport)
    def run_single_gate_endpoint(
        gate_name: str,
        tenant_id: Annotated[str, Depends(_extract_tenant_id)],
        payload: Annotated[dict[str, Any] | None, Body()] = None,
    ) -> GateReport:
        del tenant_id
        spec = _lookup_gate_or_404(gate_name)
        if payload is None:
            gate_params: dict[str, Any] = {}
        elif "params" in payload and len(payload) == 1:
            inner = payload["params"]
            if not isinstance(inner, dict):
                raise HTTPException(
                    status_code=400,
                    detail="Field 'params' must decode to a JSON object.",
                )
            gate_params = dict(inner)
        else:
            gate_params = dict(payload)

        try:
            report = run_single_gate(spec.name, gate_params)
        except (ValueError, TypeError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        metrics.observe_gate(report)
        return report

    @fastapi_app.get("/v1/gates/{gate_name:path}")
    def get_single_gate_catalog(gate_name: str) -> dict[str, Any]:
        spec = _lookup_gate_or_404(gate_name)
        return serialize_gate_catalog_item(spec)

    @fastapi_app.post("/v1/verify", response_model=SuiteReport)
    def verify_suite(
        manifest: SuiteManifest,
        tenant_id: Annotated[str, Depends(_extract_tenant_id)],
    ) -> SuiteReport:
        scoped_manifest = manifest.model_copy(update={"tenant_id": tenant_id})
        try:
            report = run_manifest(scoped_manifest)
        except KeyError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        metrics.observe_suite(report)
        ledger.append_run(report, tenant_id=tenant_id)
        return report

    @fastapi_app.post("/v1/demo/{mode}", response_model=SuiteReport)
    def run_demo_endpoint(
        mode: str,
        tenant_id: Annotated[str, Depends(_extract_tenant_id)],
    ) -> SuiteReport:
        try:
            manifest = build_demo_manifest(mode)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        scoped_manifest = manifest.model_copy(update={"tenant_id": tenant_id})
        report = run_manifest(scoped_manifest)
        metrics.observe_suite(report)
        ledger.append_run(report, tenant_id=tenant_id)
        return report

    @fastapi_app.get("/v1/runs")
    def list_tenant_runs(
        tenant_id: Annotated[str, Depends(_extract_tenant_id)],
    ) -> dict[str, Any]:
        records = ledger.list_runs(tenant_id)
        chain_valid = ledger.verify_chain(tenant_id)
        return {
            "tenant_id": tenant_id,
            "chain_valid": chain_valid,
            "count": len(records),
            "runs": [r.to_summary_dict() for r in records],
        }

    @fastapi_app.get("/v1/runs/{run_id}", response_model=SuiteReport)
    def get_tenant_run(
        run_id: str,
        tenant_id: Annotated[str, Depends(_extract_tenant_id)],
    ) -> SuiteReport:
        record = ledger.get_run(tenant_id, run_id)
        if record is None:
            raise HTTPException(status_code=404, detail="Run not found.")
        return record.report

    @fastapi_app.get("/v1/runs/{run_id}/sarif")
    def get_tenant_run_sarif(
        run_id: str,
        tenant_id: Annotated[str, Depends(_extract_tenant_id)],
    ) -> dict[str, Any]:
        record = ledger.get_run(tenant_id, run_id)
        if record is None:
            raise HTTPException(status_code=404, detail="Run not found.")
        return record.report.to_sarif()

    return fastapi_app
