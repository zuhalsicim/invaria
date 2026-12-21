# Copyright 2026 Zuhal Karadavut
# SPDX-License-Identifier: Apache-2.0
"""Self-contained local FastAPI HTML interface without external script dependencies."""

from __future__ import annotations

from invaria.api._dashboard_script import DASHBOARD_SCRIPT_TAIL
from invaria.api._dashboard_styles import DASHBOARD_CSS

_HTML_HEAD_PREFIX = r"""<!DOCTYPE html>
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
"""

_HTML_BODY_MARKUP = r"""</head>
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

"""

LOCAL_WEB_HTML: str = (
    _HTML_HEAD_PREFIX
    + "  <style>\n"
    + DASHBOARD_CSS
    + "  </style>\n"
    + _HTML_BODY_MARKUP
    + "  <script>\n"
    + DASHBOARD_SCRIPT_TAIL
)
