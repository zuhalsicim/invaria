"""FastAPI verification server with W3C traceparent, Prometheus metrics, and RLS run log."""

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
from invaria.demo import run_demo_suite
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


_LOCAL_WEB_HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Invaria: Twenty-Two Checks for Silent Failures | Local Verification Server</title>
  <script>
    try {
      const savedTheme = localStorage.getItem("theme");
      if (savedTheme === "light" || savedTheme === "dark") {
        document.documentElement.dataset.theme = savedTheme;
      }
    } catch (_err) {
      // Storage unavailable; system theme applies.
    }
  </script>
  <style>
    :root {
      color-scheme: light;
      --bg: #faf8f5;
      --card: #ffffff;
      --subtle: #f3f1ec;
      --ink: #18181b;
      --muted: #52525b;
      --border: #e4e4e7;
      --teal: #0f766e;
      --teal-hover: #0d665f;
      --teal-tint: #f0fdfa;
      --teal-border: #99f6e4;
      --red: #c83e2b;
      --red-tint: #fef2f2;
      --red-border: #fecaca;
      --amber: #b45309;
      --amber-tint: #fffbeb;
      --amber-border: #fde68a;
      --blue: #1d4ed8;
      --blue-tint: #eff6ff;
      --blue-border: #bfdbfe;
      --primary-bg: #0f766e;
      --primary-hover: #0d665f;
      --primary-fg: #ffffff;
      --primary-border: #0f766e;
      --serif: Georgia, "Source Serif 4", Cambria, serif;
      --sans: Inter, system-ui, -apple-system, "Segoe UI", sans-serif;
      --mono: "IBM Plex Mono", ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
    }
    @media (prefers-color-scheme: dark) {
      :root:not([data-theme="light"]) {
        color-scheme: dark;
        --bg: #0f1114;
        --card: #15181e;
        --subtle: #1c2028;
        --ink: #e8e6e1;
        --muted: #a1a6b0;
        --border: #2a2e35;
        --teal: #5eead4;
        --teal-hover: #2dd4bf;
        --teal-tint: #112624;
        --teal-border: #1f544e;
        --red: #ff8a75;
        --red-tint: #281616;
        --red-border: #5c2824;
        --amber: #f0b35c;
        --amber-tint: #261e12;
        --amber-border: #57401a;
        --blue: #93c5fd;
        --blue-tint: #141e30;
        --blue-border: #27406b;
        --primary-bg: #115e59;
        --primary-hover: #0f766e;
        --primary-fg: #f0fdfa;
        --primary-border: #2dd4bf;
      }
    }
    :root[data-theme="dark"] {
      color-scheme: dark;
      --bg: #0f1114;
      --card: #15181e;
      --subtle: #1c2028;
      --ink: #e8e6e1;
      --muted: #a1a6b0;
      --border: #2a2e35;
      --teal: #5eead4;
      --teal-hover: #2dd4bf;
      --teal-tint: #112624;
      --teal-border: #1f544e;
      --red: #ff8a75;
      --red-tint: #281616;
      --red-border: #5c2824;
      --amber: #f0b35c;
      --amber-tint: #261e12;
      --amber-border: #57401a;
      --blue: #93c5fd;
      --blue-tint: #141e30;
      --blue-border: #27406b;
      --primary-bg: #115e59;
      --primary-hover: #0f766e;
      --primary-fg: #f0fdfa;
      --primary-border: #2dd4bf;
    }
    *, *::before, *::after { box-sizing: border-box; }
    html, body {
      margin: 0;
      padding: 0;
      max-width: 100%;
      overflow-x: hidden;
      background: var(--bg);
      color: var(--ink);
      font-family: var(--serif);
      line-height: 1.62;
    }
    a { color: var(--teal); text-decoration: none; }
    a:hover { text-decoration: underline; }
    code, pre, textarea, input {
      font-family: var(--mono);
      font-variant-numeric: tabular-nums;
    }
    p code, li code, td code, .field-label code {
      font-family: var(--mono);
      font-size: 0.87em;
      background: var(--subtle);
      padding: 1px 5px;
      border-radius: 4px;
    }
    .wrap {
      max-width: 980px;
      margin: 0 auto;
      padding: 36px 22px 76px;
      min-width: 0;
    }
    .top-nav {
      display: flex;
      flex-wrap: wrap;
      justify-content: space-between;
      align-items: center;
      gap: 12px 16px;
      margin-bottom: 24px;
      padding-bottom: 14px;
      border-bottom: 1px solid var(--border);
      font-family: var(--sans);
      font-size: 13.5px;
      color: var(--muted);
      min-width: 0;
    }
    .top-nav-crumbs, .top-nav-tools {
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      gap: 10px;
      min-width: 0;
    }
    .top-nav-crumbs a { color: var(--muted); }
    .top-nav-crumbs a:hover { color: var(--teal); }
    .tenant-input {
      background: var(--card);
      border: 1px solid var(--border);
      color: var(--ink);
      padding: 4px 8px;
      border-radius: 6px;
      font-size: 12px;
      width: 128px;
    }
    .eyebrow {
      font-family: var(--mono);
      font-size: 12px;
      letter-spacing: 0.04em;
      color: var(--teal);
      margin-bottom: 10px;
    }
    h1 {
      font-family: var(--serif);
      font-size: clamp(27px, 3.8vw, 38px);
      line-height: 1.16;
      margin: 0 0 14px;
      letter-spacing: -0.02em;
    }
    .lede {
      font-size: 18px;
      color: var(--muted);
      margin: 0 0 22px;
      max-width: 74ch;
    }
    h2 {
      font-family: var(--sans);
      font-size: 19px;
      font-weight: 700;
      margin: 34px 0 10px;
      letter-spacing: -0.01em;
    }
    h3 {
      font-family: var(--sans);
      font-size: 15px;
      font-weight: 600;
      margin: 20px 0 8px;
    }
    p { margin: 0 0 15px; max-width: 74ch; }
    .panel {
      background: var(--card);
      border: 1px solid var(--border);
      border-radius: 11px;
      padding: 20px 22px;
      margin: 16px 0 26px;
      min-width: 0;
    }
    .toolbar {
      display: flex;
      flex-wrap: wrap;
      gap: 8px;
      align-items: center;
      margin-bottom: 14px;
      min-width: 0;
    }
    .toolbar-between { justify-content: space-between; }
    button.btn, button.theme-btn {
      font-family: var(--sans);
      font-size: 12.5px;
      font-weight: 600;
      line-height: 1.3;
      padding: 6px 12px;
      border-radius: 7px;
      border: 1px solid var(--border);
      background: var(--bg);
      color: var(--ink);
      cursor: pointer;
    }
    button.btn:hover:enabled, button.theme-btn:hover:enabled {
      border-color: var(--teal);
      background: var(--teal-tint);
    }
    button.btn:disabled { opacity: 0.52; cursor: not-allowed; }
    button.btn.primary, button.btn.active {
      background: var(--primary-bg);
      color: var(--primary-fg);
      border-color: var(--primary-border);
    }
    button.btn.primary:hover:enabled, button.btn.active:hover:enabled {
      background: var(--primary-hover);
      color: var(--primary-fg);
    }
    button.btn-small, button.theme-btn { padding: 4px 10px; font-size: 12px; }
    .split-grid {
      display: grid;
      grid-template-columns: minmax(0, 1.04fr) minmax(0, 0.96fr);
      gap: 20px;
      min-width: 0;
    }
    .col { min-width: 0; }
    .field-label {
      display: block;
      font-family: var(--sans);
      font-size: 13px;
      font-weight: 600;
      margin-bottom: 6px;
    }
    .field-label-spaced { margin-top: 12px; }
    .field-select, .code-input {
      width: 100%;
      max-width: 100%;
      background: var(--bg);
      border: 1px solid var(--border);
      border-radius: 8px;
      color: var(--ink);
      padding: 8px 10px;
      font-size: 13px;
    }
    .field-select { font-family: var(--sans); }
    .code-input {
      min-height: 185px;
      resize: vertical;
      line-height: 1.48;
      font-size: 12.5px;
    }
    .note-box {
      background: var(--subtle);
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 12px 14px;
      margin: 12px 0;
      font-family: var(--sans);
      font-size: 13.5px;
      line-height: 1.52;
      min-width: 0;
    }
    .note-heading {
      font-size: 12.5px;
      font-weight: 700;
      color: var(--teal);
      margin-bottom: 4px;
    }
    .note-heading-spaced { margin-top: 10px; }
    .note-text { margin: 0; overflow-wrap: anywhere; }
    .param-list {
      margin: 4px 0 0;
      padding-left: 18px;
      color: var(--muted);
      font-size: 12.5px;
      overflow-wrap: anywhere;
    }
    .param-list li { margin-bottom: 4px; }
    .result-box {
      background: var(--bg);
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 14px 15px;
      min-height: 235px;
      font-family: var(--sans);
      font-size: 13.5px;
      min-width: 0;
    }
    .code-pre {
      margin: 0;
      padding: 12px 14px;
      background: var(--subtle);
      border: 1px solid var(--border);
      border-radius: 8px;
      font-size: 12.5px;
      line-height: 1.5;
      max-width: 100%;
      overflow-x: auto;
    }
    .tag {
      display: inline-block;
      font-family: var(--mono);
      font-size: 11.5px;
      font-weight: 700;
      padding: 2px 8px;
      border-radius: 6px;
      white-space: nowrap;
    }
    .tag-PASS {
      background: var(--teal-tint);
      color: var(--teal);
      border: 1px solid var(--teal-border);
    }
    .tag-HOLD, .tag-INSUFFICIENT_POWER {
      background: var(--amber-tint);
      color: var(--amber);
      border: 1px solid var(--amber-border);
    }
    .tag-FAIL {
      background: var(--red-tint);
      color: var(--red);
      border: 1px solid var(--red-border);
    }
    .outcome-grid {
      display: grid;
      grid-template-columns: repeat(2, minmax(0, 1fr));
      gap: 12px;
      margin: 16px 0 26px;
    }
    .outcome-card {
      background: var(--card);
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 14px 16px;
      min-width: 0;
    }
    .outcome-head {
      display: flex;
      justify-content: space-between;
      align-items: center;
      gap: 8px;
      margin-bottom: 8px;
    }
    .outcome-card p {
      margin: 0;
      font-family: var(--sans);
      font-size: 13.5px;
      line-height: 1.52;
      color: var(--muted);
    }
    .mono-muted {
      font-family: var(--mono);
      font-size: 12px;
      color: var(--muted);
      overflow-wrap: anywhere;
    }
    .stats-grid {
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(min(100%, 190px), 1fr));
      gap: 10px;
      margin: 12px 0 16px;
    }
    .stat-item {
      background: var(--bg);
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 10px 12px;
      min-width: 0;
    }
    .stat-label {
      font-family: var(--sans);
      font-size: 12px;
      font-weight: 600;
      color: var(--muted);
    }
    .stat-value {
      font-family: var(--mono);
      font-size: 13.5px;
      font-weight: 700;
      margin-top: 4px;
      overflow-wrap: anywhere;
    }
    .stat-ok { color: var(--teal); }
    .stat-bad { color: var(--red); }
    .check-grid {
      display: grid;
      grid-template-columns: repeat(auto-fill, minmax(min(100%, 285px), 1fr));
      gap: 12px;
      margin: 14px 0 22px;
    }
    .check-card {
      background: var(--bg);
      border: 1px solid var(--border);
      border-radius: 9px;
      padding: 13px 14px;
      font-family: var(--sans);
      min-width: 0;
    }
    .check-head {
      display: flex;
      flex-wrap: wrap;
      justify-content: space-between;
      align-items: center;
      gap: 6px;
      margin-bottom: 5px;
      min-width: 0;
    }
    .check-name {
      font-family: var(--mono);
      font-size: 13px;
      font-weight: 600;
      color: var(--teal);
      overflow-wrap: anywhere;
    }
    .check-meta {
      font-family: var(--mono);
      font-size: 11.5px;
      color: var(--muted);
      overflow-wrap: anywhere;
    }
    .check-summary {
      font-size: 13.5px;
      line-height: 1.5;
      margin: 6px 0 0;
      overflow-wrap: anywhere;
    }
    .finding-note {
      margin-top: 8px;
      padding: 8px 10px;
      border-radius: 6px;
      font-size: 12.5px;
      line-height: 1.48;
      background: var(--red-tint);
      color: var(--red);
      border: 1px solid var(--red-border);
      overflow-wrap: anywhere;
    }
    .finding-fix {
      display: block;
      margin-top: 4px;
      color: var(--ink);
    }
    .table-wrap {
      width: 100%;
      max-width: 100%;
      overflow-x: auto;
      -webkit-overflow-scrolling: touch;
      background: var(--card);
      border: 1px solid var(--border);
      border-radius: 9px;
      margin-top: 10px;
    }
    .data-table {
      width: 100%;
      border-collapse: collapse;
      font-family: var(--mono);
      font-size: 12.5px;
      line-height: 1.45;
    }
    .data-table th, .data-table td {
      padding: 8px 11px;
      text-align: left;
      border-bottom: 1px solid var(--border);
      vertical-align: top;
    }
    .data-table thead th {
      font-family: var(--sans);
      font-size: 12px;
      font-weight: 600;
      color: var(--muted);
      background: var(--subtle);
      white-space: nowrap;
    }
    .data-table tbody tr:last-child td { border-bottom: 0; }
    .empty-hint {
      font-family: var(--sans);
      font-size: 13.5px;
      color: var(--muted);
      padding: 6px 0;
    }
    @media (max-width: 820px) {
      .split-grid, .outcome-grid { grid-template-columns: minmax(0, 1fr); }
    }
    @media (max-width: 640px) {
      .wrap { padding: 24px 16px 56px; }
      .panel { padding: 16px; }
    }
  </style>
</head>
<body>
  <main class="wrap">
    <nav class="top-nav" aria-label="Breadcrumb">
      <div class="top-nav-crumbs">
        <a
          href="https://zuhalsicimkaradavut.com/"
          target="_blank"
          rel="noopener noreferrer"
        >Zuhal Karadavut</a>
        <span aria-hidden="true">/</span>
        <span>Invaria</span>
        <span aria-hidden="true">/</span>
        <span>Local server</span>
      </div>
      <div class="top-nav-tools">
        <label for="tenantInput">Tenant (RLS):</label>
        <input id="tenantInput" class="tenant-input" type="text" value="default" maxlength="64" />
        <button id="refreshBtn" class="btn btn-small" type="button">Refresh log</button>
        <button id="themeToggle" class="theme-btn" type="button">Dark theme</button>
      </div>
    </nav>

    <div class="eyebrow">
      Local Verification Server &middot; Numerical, Physical &amp; Statistical Checks in Python
    </div>
    <h1>Twenty-Two Checks for Silent Failures When Aggregate Metrics Pass</h1>
    <p class="lede">
      Run any of the 22 checks against the local Python process, inspect multi-check suites with
      tenant-isolated SHA-256 log chaining, and export SARIF 2.1.0, PhysDeckTrace v1, or Markdown
      summaries.
    </p>

    <h2>1. Test a single check in Python</h2>
    <section class="panel" aria-label="Single-check runner">
      <div class="split-grid">
        <div class="col">
          <label for="pgGateSelect" class="field-label">
            Check (22 checks across 6 domains)
          </label>
          <select id="pgGateSelect" class="field-select"></select>

          <div class="note-box">
            <div class="note-heading">What goes wrong</div>
            <p id="pgWhyText" class="note-text">
              Select a check to inspect its invariant and parameters.
            </p>
            <div class="note-heading note-heading-spaced">Key parameters</div>
            <ul id="pgParamList" class="param-list"></ul>
          </div>

          <div class="toolbar">
            <button id="btnLoadPassing" class="btn" type="button">Valid input</button>
            <button id="btnLoadBuggy" class="btn" type="button">Silent-bug input</button>
            <button id="btnRunGate" class="btn primary" type="button">Run check in Python</button>
          </div>

          <label for="pgParams" class="field-label field-label-spaced">
            Input parameters (JSON)
          </label>
          <textarea id="pgParams" class="code-input" spellcheck="false">{}</textarea>
        </div>

        <div class="col">
          <div class="field-label">Measured result</div>
          <div id="pgResult" class="result-box">
            <div class="empty-hint">
              Choose Valid input or Silent-bug input, edit the JSON parameters, and run the check.
            </div>
          </div>

          <div class="toolbar toolbar-between" style="margin-top:14px;margin-bottom:6px;">
            <span class="field-label" style="margin-bottom:0;">
              Python call (<code>invaria.check</code>)
            </span>
          </div>
          <pre class="code-pre"><code id="pgSnippetCode">import invaria</code></pre>
        </div>
      </div>
    </section>

    <h2>2. Why four outcomes instead of pass or fail</h2>
    <div class="outcome-grid" aria-label="Four outcomes">
      <article class="outcome-card">
        <div class="outcome-head">
          <span class="tag tag-PASS">PASS</span>
          <span class="mono-muted">exit 0</span>
        </div>
        <p>
          The measured invariant holds within numerical, physical, stereochemical, or statistical
          tolerance.
        </p>
      </article>
      <article class="outcome-card">
        <div class="outcome-head">
          <span class="tag tag-HOLD">HOLD</span>
          <span class="mono-muted">exit 2</span>
        </div>
        <p>
          Borderline practical effect size, or a runtime fallback to an exact solver repaired a
          surrogate conservation breach.
        </p>
      </article>
      <article class="outcome-card">
        <div class="outcome-head">
          <span class="tag tag-INSUFFICIENT_POWER">INSUFFICIENT_POWER</span>
          <span class="mono-muted">exit 2</span>
        </div>
        <p>
          The paired sample count or observation window lacks statistical power to rule out the
          target regression size.
        </p>
      </article>
      <article class="outcome-card">
        <div class="outcome-head">
          <span class="tag tag-FAIL">FAIL</span>
          <span class="mono-muted">exit 2</span>
        </div>
        <p>
          The invariant failed, with measured drift, the violated threshold, and a concrete fix
          note.
        </p>
      </article>
    </div>

    <h2>3. Run a multi-check suite and inspect the hash-chained log</h2>
    <div class="panel">
      <div class="toolbar">
        <button id="btnPassing" class="btn primary" type="button">
          Run 22-check valid baseline
        </button>
        <button id="btnFailures" class="btn" type="button">
          Run 5 hidden-bug examples
        </button>
        <button id="btnSarif" class="btn" type="button" disabled>Download SARIF 2.1.0</button>
        <button id="btnMarkdown" class="btn" type="button" disabled>Copy Markdown</button>
        <span id="toast" class="mono-muted"></span>
      </div>

      <div class="stats-grid">
        <div class="stat-item">
          <div class="stat-label">Suite outcome</div>
          <div id="statVerdict" class="stat-value">-</div>
        </div>
        <div class="stat-item">
          <div class="stat-label">Run ID</div>
          <div id="statRunId" class="stat-value">-</div>
        </div>
        <div class="stat-item">
          <div class="stat-label">Registered checks</div>
          <div id="statGates" class="stat-value">22</div>
        </div>
        <div class="stat-item">
          <div class="stat-label">SHA-256 log chain</div>
          <div id="statChain" class="stat-value stat-ok">verified</div>
        </div>
      </div>

      <div id="domainFilters" class="toolbar" role="tablist" aria-label="Domain filter">
        <button type="button" class="btn filter-btn active" data-domain="all">All domains</button>
        <button type="button" class="btn filter-btn" data-domain="precision">Precision</button>
        <button type="button" class="btn filter-btn" data-domain="physics_sim">
          Physics &amp; Simulation
        </button>
        <button type="button" class="btn filter-btn" data-domain="geometry_quantum">
          Geometry, Optics &amp; Quantum
        </button>
        <button type="button" class="btn filter-btn" data-domain="bio_imaging">
          Biomolecular Geometry
        </button>
        <button type="button" class="btn filter-btn" data-domain="stats_eval">
          Statistical Power
        </button>
        <button type="button" class="btn filter-btn" data-domain="agent_data_safety">
          Sandbox &amp; SQL Parity
        </button>
      </div>

      <div id="gateGrid" class="check-grid">
        <div class="empty-hint">Run a suite above to inspect per-check measurements.</div>
      </div>

      <h3>Tenant-scoped SHA-256 hash-chained run log</h3>
      <div class="table-wrap">
        <table class="data-table">
          <thead>
            <tr>
              <th>Run ID</th>
              <th>Suite</th>
              <th>Outcome</th>
              <th>Checks</th>
              <th>SHA-256 chain (prev &rarr; entry)</th>
            </tr>
          </thead>
          <tbody id="ledgerBody"></tbody>
        </table>
      </div>
    </div>
  </main>

  <script>
    let currentReport = null;
    let activeDomainFilter = "all";
    let gateCatalogCache = {};

    function getEffectiveTheme() {
      const explicit = document.documentElement.getAttribute("data-theme");
      if (explicit === "dark" || explicit === "light") return explicit;
      if (window.matchMedia && window.matchMedia("(prefers-color-scheme: dark)").matches) {
        return "dark";
      }
      return "light";
    }

    function syncThemeButton() {
      const btn = document.getElementById("themeToggle");
      if (btn === null) return;
      btn.textContent = getEffectiveTheme() === "dark" ? "Light theme" : "Dark theme";
    }

    document.getElementById("themeToggle").addEventListener("click", () => {
      const next = getEffectiveTheme() === "dark" ? "light" : "dark";
      document.documentElement.setAttribute("data-theme", next);
      try {
        localStorage.setItem("theme", next);
      } catch (_err) {
        // Ignore storage errors.
      }
      syncThemeButton();
    });
    syncThemeButton();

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
        "| Check | Domain | Outcome | Summary |",
        "| :--- | :--- | :---: | :--- |"
      ];
      for (const g of rep.gates) {
        lines.push(`| \`${g.gate_name}\` | \`${g.domain}\` | \`${g.verdict}\` | ${g.summary} |`);
      }
      return lines.join("\n");
    }

    function renderFindingsHtml(findings) {
      return (findings || []).map(f => {
        const code = escapeHtml(f.code);
        const msg = escapeHtml(f.message);
        const rem = f.remediation
          ? `<span class="finding-fix"><strong>Fix note:</strong> ` +
            `${escapeHtml(f.remediation)}</span>`
          : "";
        return `<div class="finding-note"><strong>${code}:</strong> ${msg}${rem}</div>`;
      }).join("");
    }

    function renderGateGrid() {
      const grid = document.getElementById("gateGrid");
      grid.innerHTML = "";
      if (currentReport === null) {
        grid.innerHTML =
          `<div class="empty-hint">` +
          `Run a suite above to inspect per-check measurements.</div>`;
        return;
      }
      const visible = currentReport.gates.filter(g =>
        activeDomainFilter === "all" ? true : g.domain === activeDomainFilter
      );
      if (visible.length === 0) {
        const domCode = escapeHtml(activeDomainFilter);
        grid.innerHTML =
          `<div class="empty-hint">No checks in the current report match ` +
          `domain <code>${domCode}</code>.</div>`;
        return;
      }
      for (const g of visible) {
        const card = document.createElement("div");
        card.className = "check-card";
        const verdictSafe = escapeHtml(g.verdict);
        const durMs = Number(g.duration_ms).toFixed(2);
        const findingsHtml = renderFindingsHtml(g.findings);
        card.innerHTML = `
          <div class="check-head">
            <span class="check-name">${escapeHtml(g.gate_name)}</span>
            <span class="tag tag-${verdictSafe}">${verdictSafe}</span>
          </div>
          <div class="check-meta">
            domain: <code>${escapeHtml(g.domain)}</code> &middot; ${durMs} ms
          </div>
          <div class="check-summary">${escapeHtml(g.summary)}</div>
          ${findingsHtml}
        `;
        grid.appendChild(card);
      }
    }

    function renderReport(rep) {
      currentReport = rep;
      const verdictSafe = escapeHtml(rep.verdict);
      document.getElementById("statVerdict").innerHTML =
        `<span class="tag tag-${verdictSafe}">${verdictSafe}</span>`;
      document.getElementById("statRunId").textContent = rep.run_id;
      document.getElementById("btnSarif").disabled = false;
      document.getElementById("btnMarkdown").disabled = false;
      renderGateGrid();
    }

    async function refreshLedger() {
      const res = await fetch("/v1/runs", { headers: tenantHeaders() });
      if (res.ok === false) {
        setToast("Invalid tenant identifier.");
        return;
      }
      const data = await res.json();
      const chainEl = document.getElementById("statChain");
      chainEl.textContent = data.chain_valid ? "verified" : "tampered";
      chainEl.className = data.chain_valid ? "stat-value stat-ok" : "stat-value stat-bad";
      const tbody = document.getElementById("ledgerBody");
      tbody.innerHTML = "";
      for (const r of data.runs) {
        const tr = document.createElement("tr");
        const verdictSafe = escapeHtml(r.verdict);
        tr.innerHTML = `
          <td><code>${escapeHtml(r.run_id)}</code></td>
          <td>${escapeHtml(r.suite_name)}</td>
          <td><span class="tag tag-${verdictSafe}">${verdictSafe}</span></td>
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
        const detailText = typeof err.detail === "string"
          ? err.detail
          : JSON.stringify(err.detail || res.status);
        setToast(`Error: ${detailText}`);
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

    async function selectSingleCheck(gateName, presetKind) {
      const info = await fetchGateCatalog(gateName);
      if (info === null) return;
      document.getElementById("pgWhyText").textContent = info.plain_why;
      const listEl = document.getElementById("pgParamList");
      listEl.innerHTML = (info.key_params || []).slice(0, 5).map(p =>
        `<li><code>${escapeHtml(p.name)}</code> ` +
        `(<code>${escapeHtml(p.type_and_default)}</code>): ` +
        `${escapeHtml(p.description)}</li>`
      ).join("");
      const sample = presetKind === "failing" ? info.failing_example : info.passing_example;
      document.getElementById("pgParams").value = JSON.stringify(sample, null, 2);
      document.getElementById("pgSnippetCode").textContent =
        info.python_snippet || `import invaria\ninvaria.check("${gateName}")`;
    }

    function renderSingleGateResult(rep) {
      const box = document.getElementById("pgResult");
      const verdictSafe = escapeHtml(rep.verdict);
      const durMs = Number(rep.duration_ms).toFixed(2);
      const metricEntries = Object.entries(rep.metrics || {});
      const metricsTable = metricEntries.length > 0
        ? `<div class="table-wrap">
             <table class="data-table">
               <thead><tr><th>Measured quantity</th><th>Value</th></tr></thead>
               <tbody>${metricEntries.map(([k, v]) =>
                 `<tr><td><code>${escapeHtml(k)}</code></td>` +
                 `<td><code>${escapeHtml(v)}</code></td></tr>`
               ).join("")}</tbody>
             </table>
           </div>`
        : "";
      const findingsHtml = renderFindingsHtml(rep.findings);
      box.innerHTML = `
        <div class="check-head">
          <span class="check-name">${escapeHtml(rep.gate_name)}</span>
          <span class="tag tag-${verdictSafe}">${verdictSafe}</span>
        </div>
        <div class="check-meta">
          domain: <code>${escapeHtml(rep.domain)}</code> &middot; ${durMs} ms
        </div>
        <div class="check-summary">${escapeHtml(rep.summary)}</div>
        ${findingsHtml}
        ${metricsTable}
      `;
    }

    async function runSelectedCheck() {
      const gateName = document.getElementById("pgGateSelect").value;
      if (gateName === "") return;
      let parsedParams = {};
      try {
        parsedParams = JSON.parse(document.getElementById("pgParams").value || "{}");
      } catch (err) {
        const errMsg = escapeHtml(err.message);
        document.getElementById("pgResult").innerHTML =
          `<div class="finding-note"><strong>JSON error:</strong> ${errMsg}</div>`;
        return;
      }
      if (
        parsedParams === null ||
        typeof parsedParams === "boolean" ||
        typeof parsedParams === "number" ||
        typeof parsedParams === "string" ||
        Array.isArray(parsedParams)
      ) {
        document.getElementById("pgResult").innerHTML =
          `<div class="finding-note"><strong>JSON error:</strong> ` +
          `Parameters must decode to a JSON object.</div>`;
        return;
      }
      const res = await fetch(`/v1/gates/${encodeURIComponent(gateName)}/run`, {
        method: "POST",
        headers: tenantHeaders(),
        body: JSON.stringify({ params: parsedParams })
      });
      const payload = await res.json();
      if (res.ok === false) {
        const detailStr = typeof payload.detail === "string"
          ? payload.detail
          : JSON.stringify(payload.detail || res.status);
        const apiErr = escapeHtml(detailStr);
        document.getElementById("pgResult").innerHTML =
          `<div class="finding-note"><strong>API error:</strong> ${apiErr}</div>`;
        return;
      }
      renderSingleGateResult(payload);
    }

    async function initChecks() {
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
        await selectSingleCheck(gates[0].name, "passing");
      }
    }

    document.getElementById("domainFilters").addEventListener("click", (ev) => {
      const btn = ev.target.closest(".filter-btn");
      if (btn === null) return;
      activeDomainFilter = btn.getAttribute("data-domain") || "all";
      for (const el of document.querySelectorAll(".filter-btn")) {
        el.classList.toggle("active", el === btn);
      }
      renderGateGrid();
    });

    document.getElementById("pgGateSelect").addEventListener("change", (ev) => {
      selectSingleCheck(ev.target.value, "passing");
    });
    document.getElementById("btnLoadPassing").addEventListener("click", () => {
      selectSingleCheck(document.getElementById("pgGateSelect").value, "passing");
    });
    document.getElementById("btnLoadBuggy").addEventListener("click", () => {
      selectSingleCheck(document.getElementById("pgGateSelect").value, "failing");
    });
    document.getElementById("btnRunGate").addEventListener("click", runSelectedCheck);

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
      setToast("Markdown summary copied to clipboard.");
    });

    fetch("/healthz").then(r => r.json()).then(d => {
      document.getElementById("statGates").textContent = String(d.registered_gates);
    });
    initChecks();
    refreshLedger();
  </script>
</body>
</html>
"""


def create_app(ledger_path: Path | None = None) -> FastAPI:
    """Creates a configured FastAPI verification server instance."""
    ledger: AuditLedger = _build_default_ledger(ledger_path)
    metrics = _MetricsRegistry()

    fastapi_app = FastAPI(
        title="Invaria Verification Server",
        version=__version__,
        description=(
            "Local HTTP interface and tenant-scoped SHA-256 run log for numerical, "
            "physical, biomolecular, statistical, and SQL or sandbox checks."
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
    def local_web_index() -> HTMLResponse:
        return HTMLResponse(content=_LOCAL_WEB_HTML)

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
        except (ValueError, TypeError, KeyError) as exc:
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
        except (KeyError, ValueError, TypeError) as exc:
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
            report = run_demo_suite(mode, tenant_id=tenant_id)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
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

    @fastapi_app.get("/v1/runs/{run_id}/physdeck")
    def get_tenant_run_physdeck(
        run_id: str,
        tenant_id: Annotated[str, Depends(_extract_tenant_id)],
    ) -> dict[str, Any]:
        record = ledger.get_run(tenant_id, run_id)
        if record is None:
            raise HTTPException(status_code=404, detail="Run not found.")
        return record.report.to_physdeck_trace()

    return fastapi_app
