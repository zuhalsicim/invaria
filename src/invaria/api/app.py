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

from fastapi import Depends, FastAPI, Header, HTTPException, Request, Response
from fastapi.responses import HTMLResponse, PlainTextResponse

from invaria import __version__
from invaria.core.config import SuiteManifest
from invaria.core.models import SuiteReport, Verdict
from invaria.core.registry import list_gates
from invaria.core.runner import run_manifest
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
      padding: 1.25rem 2rem;
      display: flex;
      flex-wrap: wrap;
      justify-content: space-between;
      align-items: center;
      gap: 1rem;
    }
    .brand h1 { margin: 0; font-size: 1.35rem; letter-spacing: 0.02em; }
    .brand p { margin: 0.2rem 0 0; color: var(--muted); font-size: 0.88rem; }
    .tenant-bar { display: flex; align-items: center; gap: 0.6rem; font-size: 0.85rem; }
    .tenant-bar input {
      background: var(--panel);
      border: 1px solid var(--border);
      color: var(--text);
      padding: 0.45rem 0.7rem;
      border-radius: 6px;
      font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
      width: 150px;
    }
    main { max-width: 1240px; margin: 0 auto; padding: 1.5rem 2rem 3rem; }
    .controls {
      display: flex;
      flex-wrap: wrap;
      gap: 0.75rem;
      margin-bottom: 1.5rem;
      align-items: center;
    }
    button {
      cursor: pointer;
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 0.65rem 1.05rem;
      font-weight: 600;
      font-size: 0.9rem;
      color: var(--text);
      background: var(--panel-alt);
      transition: filter 0.15s ease;
    }
    button:hover:not(:disabled) { filter: brightness(1.15); }
    button:disabled { opacity: 0.5; cursor: not-allowed; }
    .btn-pass { background: #064e3b; border-color: #059669; }
    .btn-audit { background: #7f1d1d; border-color: #dc2626; }
    .status-strip {
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(210px, 1fr));
      gap: 1rem;
      margin-bottom: 1.5rem;
    }
    .stat-card {
      background: var(--panel);
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 1rem 1.15rem;
    }
    .stat-label {
      color: var(--muted);
      font-size: 0.78rem;
      text-transform: uppercase;
      letter-spacing: 0.05em;
    }
    .stat-value {
      font-size: 1.25rem;
      font-weight: 700;
      margin-top: 0.3rem;
      font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
    }
    .pill {
      display: inline-block;
      padding: 0.15rem 0.55rem;
      border-radius: 999px;
      font-size: 0.76rem;
      font-weight: 700;
      font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
    }
    .pill-PASS { background: rgba(16, 185, 129, 0.18); color: #34d399; }
    .pill-FAIL { background: rgba(239, 68, 68, 0.2); color: #f87171; }
    .pill-HOLD, .pill-INSUFFICIENT_POWER {
      background: rgba(245, 158, 11, 0.2);
      color: #fbbf24;
    }
    .grid {
      display: grid;
      grid-template-columns: repeat(auto-fill, minmax(350px, 1fr));
      gap: 1rem;
      margin-bottom: 2rem;
    }
    .gate-card {
      background: var(--panel);
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 1rem 1.15rem;
    }
    .gate-head {
      display: flex;
      justify-content: space-between;
      align-items: center;
      gap: 0.5rem;
      margin-bottom: 0.5rem;
    }
    .gate-name {
      font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
      font-size: 0.9rem;
      font-weight: 600;
      color: var(--accent);
    }
    .gate-summary { font-size: 0.88rem; color: var(--text); margin: 0.35rem 0 0.6rem; }
    .finding {
      margin-top: 0.5rem;
      padding: 0.55rem 0.7rem;
      background: rgba(239, 68, 68, 0.1);
      border-left: 3px solid var(--fail);
      border-radius: 4px;
      font-size: 0.82rem;
    }
    table {
      width: 100%;
      border-collapse: collapse;
      background: var(--panel);
      border: 1px solid var(--border);
      border-radius: 10px;
      overflow: hidden;
      font-size: 0.85rem;
    }
    th, td {
      padding: 0.7rem 0.9rem;
      text-align: left;
      border-bottom: 1px solid var(--border);
    }
    th { background: var(--panel-alt); color: var(--muted); font-weight: 600; }
    code { font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 0.82rem; }
    .section-title { font-size: 1.05rem; margin: 1.5rem 0 0.75rem; }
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

    <h2 class="section-title">Gate Execution Telemetry</h2>
    <div id="gateGrid" class="grid"></div>

    <h2 class="section-title">Tenant-Isolated Audit Ledger</h2>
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
  </main>

  <script>
    let currentReport = null;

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

    function renderReport(rep) {
      currentReport = rep;
      document.getElementById("statVerdict").innerHTML =
        `<span class="pill pill-${rep.verdict}">${rep.verdict}</span>`;
      document.getElementById("statRunId").textContent = rep.run_id;
      document.getElementById("btnSarif").disabled = false;
      document.getElementById("btnMarkdown").disabled = false;

      const grid = document.getElementById("gateGrid");
      grid.innerHTML = "";
      for (const g of rep.gates) {
        const card = document.createElement("div");
        card.className = "gate-card";
        const findingsHtml = (g.findings || []).map(f =>
          `<div class="finding"><strong>[${f.severity.toUpperCase()}] ${f.code}:</strong> ` +
          `${f.message}${f.remediation ? " <em>Fix: " + f.remediation + "</em>" : ""}</div>`
        ).join("");
        card.innerHTML = `
          <div class="gate-head">
            <span class="gate-name">${g.gate_name}</span>
            <span class="pill pill-${g.verdict}">${g.verdict}</span>
          </div>
          <div style="font-size:0.76rem;color:var(--muted);">
            Domain: <code>${g.domain}</code> &bull; ${g.duration_ms.toFixed(2)} ms
          </div>
          <div class="gate-summary">${g.summary}</div>
          ${findingsHtml}
        `;
        grid.appendChild(card);
      }
    }

    async function refreshLedger() {
      const res = await fetch("/v1/runs", { headers: tenantHeaders() });
      if (!res.ok) {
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
        tr.innerHTML = `
          <td><code>${r.run_id}</code></td>
          <td>${r.suite_name}</td>
          <td><span class="pill pill-${r.verdict}">${r.verdict}</span></td>
          <td>${r.gate_count}</td>
          <td>
            <code>${r.prev_hash.slice(0, 10)}&hellip; &rarr;
            ${r.entry_hash.slice(0, 10)}&hellip;</code>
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
      if (!res.ok) {
        const err = await res.json();
        setToast(`Error: ${err.detail || res.status}`);
        return;
      }
      const report = await res.json();
      renderReport(report);
      await refreshLedger();
      setToast(`Completed ${report.run_id} (${report.verdict}).`);
    }

    document.getElementById("btnPassing").addEventListener("click", () => triggerDemo("passing"));
    document.getElementById("btnFailures").addEventListener(
      "click", () => triggerDemo("showcase_failures")
    );
    document.getElementById("refreshBtn").addEventListener("click", refreshLedger);

    document.getElementById("btnSarif").addEventListener("click", async () => {
      if (!currentReport) return;
      const res = await fetch(`/v1/runs/${currentReport.run_id}/sarif`, {
        headers: tenantHeaders()
      });
      if (!res.ok) return;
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
      if (!currentReport) return;
      await navigator.clipboard.writeText(toMarkdown(currentReport));
      setToast("Markdown report copied to clipboard.");
    });

    fetch("/healthz").then(r => r.json()).then(d => {
      document.getElementById("statGates").textContent = String(d.registered_gates);
    });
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
