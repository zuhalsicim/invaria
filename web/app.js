// Copyright 2026 Zuhal Karadavut
// SPDX-License-Identifier: Apache-2.0
"use strict";

const PYODIDE_CDN_BASE = "https://cdn.jsdelivr.net/pyodide/v0.27.5/full/";
const PYODIDE_SCRIPT_URL = `${PYODIDE_CDN_BASE}pyodide.js`;

const PYTHON_BRIDGE_INIT = `
import json
import tomllib
from pathlib import Path

import invaria
from invaria.core.catalog import render_python_snippet
from invaria.core.config import GateInvocationConfig, SuiteManifest
from invaria.core.models import SuiteReport
from invaria.core.runner import run_manifest
from invaria.demo import run_demo_suite
from invaria.storage.ledger import SqliteAuditLedger

_BROWSER_LEDGER = SqliteAuditLedger(Path("/tmp/invaria_browser_ledger.sqlite3"))


def wasm_seed_initial_suites(passing_json: str, failures_json: str) -> str:
    for raw_payload in (passing_json, failures_json):
        rep = SuiteReport.model_validate(json.loads(raw_payload))
        if _BROWSER_LEDGER.get_run("default", rep.run_id) is None:
            _BROWSER_LEDGER.append_run(rep, tenant_id="default")
    return json.dumps(
        {
            "tenant_id": "default",
            "chain_valid": _BROWSER_LEDGER.verify_chain("default"),
            "runs": [r.to_summary_dict() for r in _BROWSER_LEDGER.list_runs("default", limit=30)],
        }
    )


def wasm_run_single_gate(gate_name: str, raw_params_json: str) -> str:
    params = json.loads(raw_params_json)
    if not isinstance(params, dict):
        raise ValueError("Check parameters must decode to a JSON object.")
    report = invaria.check(gate_name, **params)
    snippet = render_python_snippet(gate_name, params)
    return json.dumps(
        {
            "report": report.model_dump(mode="json"),
            "python_snippet": snippet,
            "physdeck_permalink": report.to_physdeck_permalink(),
        }
    )


def _serialize_suite_bundle(suite_report: SuiteReport) -> str:
    chain_valid = _BROWSER_LEDGER.verify_chain("default")
    runs = [r.to_summary_dict() for r in _BROWSER_LEDGER.list_runs("default", limit=30)]
    return json.dumps(
        {
            "report": suite_report.model_dump(mode="json"),
            "sarif": suite_report.to_sarif(),
            "markdown": suite_report.to_markdown(),
            "physdeck_permalink": suite_report.to_physdeck_permalink(),
            "ledger": {
                "tenant_id": "default",
                "chain_valid": chain_valid,
                "runs": runs,
            },
        }
    )


def wasm_run_demo_suite(mode: str) -> str:
    suite_report = run_demo_suite(mode)
    _BROWSER_LEDGER.append_run(suite_report, tenant_id="default")
    return _serialize_suite_bundle(suite_report)


def wasm_run_toml_manifest(toml_text: str) -> str:
    raw = tomllib.loads(toml_text)
    suite_section = raw.get("suite", {})
    steps_raw = raw.get("steps", [])
    if not isinstance(suite_section, dict) or not isinstance(steps_raw, list) or len(steps_raw) == 0:
        raise ValueError("TOML manifest must define a [suite] table and at least one [[steps]] item.")
    manifest = SuiteManifest(
        suite_name=str(suite_section.get("name", "browser-custom-suite")),
        tenant_id="default",
        steps=tuple(
            GateInvocationConfig(
                id=str(item.get("id", item.get("gate", f"step_{idx}"))),
                gate=str(item["gate"]),
                params=dict(item.get("params", {})),
            )
            for idx, item in enumerate(steps_raw)
        ),
    )
    suite_report = run_manifest(manifest)
    _BROWSER_LEDGER.append_run(suite_report, tenant_id="default")
    return _serialize_suite_bundle(suite_report)
`;

const STACK_RECIPES = {
  tesseract: `from invaria.adapters.tesseract import audit_tesseract_pipeline

# Checks eps-free bilinear <JVP(v), u> == <v, VJP(u)> and Richardson FD order
# to separate broken custom VJPs from C0 kinks and float32 stagnation.
report = audit_tesseract_pipeline(stages=[radial_flux_stage], inputs=state_f64)
if report.verdict.value in ("FAIL", "HOLD"):
    print(report.to_physdeck_permalink())`,
  warp_genesis: `import invaria
from invaria.adapters.genesis import audit_rollout

# Accepts wp.array (DLPack), torch.Tensor (GPU or CPU), or jax.Array directly
step_report = invaria.check("physics.symplectic_energy", energies=hamiltonian_trace)
rollout_report = audit_rollout(energies=hamiltonian_trace, clearances=contact_gaps)
print(step_report.verdict.value, rollout_report.summary)`,
  pymc: `from invaria.adapters.pymc import audit_inference_data

# Duck-types arviz.InferenceData and xarray.DataTree without importing PyMC:
# checks NUTS divergences, E-BFMI < 0.30, mu vs posterior_predictive noise,
# and exact rational Frechet-Boole posterior interval bounds.
report = audit_inference_data(idata)
print(report.verdict.value, report.findings)`,
  evals: `from invaria.adapters.inspect_ai import audit_eval_pair, audit_lean_submission
from invaria.adapters.verifiers import make_finite_reward

pair_gate = audit_eval_pair(baseline_log, candidate_log, min_effect=0.03)
lean_gate = audit_lean_submission(generated_lean_source)
safe_reward = make_finite_reward(raw_env_reward_fn)  # guaranteed finite in [0.0, 1.0]`,
  arrow_vericore: `import invaria
from invaria.adapters.cps import certify_polynomial_lyapunov

# Zero-copy Apache Arrow PyCapsule (__arrow_c_array__) + exact rational LDL^T -> Lean 4
leak_gate = invaria.check("stats.split_leakage", x_train=arrow_train, y_train=y_tr, x_test=arrow_test)
cert = certify_polynomial_lyapunov(gram_matrix_q)
print(leak_gate.verdict.value, cert.emit_lean4()[:160])`,
};

const PHYSDECK_BASE_URL = "https://zuhalsicimkaradavut.com/physdeck/";
const VERICORE_BASE_URL = "https://zuhalsicimkaradavut.com/vericore/";

const GATE_TO_VERICORE_DOMAIN = {
  "precision.float32_stagnation": "storage",
  "precision.krylov_defect": "gpu_alloc",
  "precision.quantization_collapse": "prob",
  "precision.reduction_determinism": "automata",
  "physics.thermal_conservation": "cps",
  "physics.jbeam_2000hz_stability": "cps",
  "physics.degradation_window_drift": "storage",
  "physics.symplectic_energy": "cps",
  "geometry.manifold_watertight": "cps",
  "geometry.oriented_aabb_clearance": "cps",
  "optics.nyquist_propagation": "prob",
  "quantum.cptp_trace_positivity": "circuit",
  "bio.structure_stereochemistry": "automata",
  "bio.e3_equivariance": "cps",
  "bio.morozov_tomography": "prob",
  "stats.paired_release_gate": "prob",
  "stats.judge_cluster_audit": "prob",
  "stats.Frechet_prob_bounds": "prob",
  "stats.split_leakage": "sql",
  "safety.python_sandbox_diff": "ifc",
  "safety.tenant_log_isolation": "sql",
  "safety.clinical_phi_scan": "ifc",
};

function resolveGateFromUrlHash(gatesMap) {
  const raw = (window.location.hash || "").replace(/^#/, "");
  if (raw === "") {
    return null;
  }
  const params = new URLSearchParams(raw);
  const cand = (params.get("gate") || raw).trim();
  if (gatesMap[cand] !== undefined) {
    return cand;
  }
  return null;
}

function encodeUtf8Base64Url(text) {
  const bytes = new TextEncoder().encode(text);
  let binary = "";
  for (let i = 0; i < bytes.length; i += 1) {
    binary += String.fromCharCode(bytes[i]);
  }
  return btoa(binary).replace(/\+/g, "-").replace(/\//g, "_").replace(/=+$/g, "");
}

function buildFallbackPhysdeckPermalink(reportObj) {
  if (reportObj === null || reportObj === undefined) {
    return `${PHYSDECK_BASE_URL}#deck=trace-inspector`;
  }
  const isSuite = Array.isArray(reportObj.gates);
  let frames = [];
  if (isSuite) {
    frames = reportObj.gates.slice(0, 32).map((g, idx) => {
      const mVals = Object.values(g.metrics || {}).filter(
        (v) => typeof v === "number" && Number.isFinite(v)
      );
      const vals = mVals.length > 0 ? mVals.slice(0, 8) : [Number(g.duration_ms || 0)];
      return {
        step: idx,
        label: String(g.gate_name || `step_${idx}`),
        values: vals,
        reference: vals,
        defect: g.verdict === "PASS" ? 0 : 1,
      };
    });
  } else {
    const entries = Object.entries(reportObj.metrics || {}).filter(
      ([, v]) => typeof v === "number" && Number.isFinite(v)
    );
    frames =
      entries.length > 0
        ? entries.slice(0, 16).map(([k, v], idx) => ({
            step: idx,
            label: String(k),
            values: [Number(v)],
            reference: [Number(v)],
            defect: reportObj.verdict === "PASS" ? 0 : 1,
          }))
        : [
            {
              step: 0,
              label: String(reportObj.gate_name || "check"),
              values: [Number(reportObj.duration_ms || 0)],
              reference: [0],
              defect: reportObj.verdict === "PASS" ? 0 : 1,
            },
          ];
  }
  const gateName = isSuite
    ? String(reportObj.suite_name || "invaria.suite")
    : String(reportObj.gate_name || "invaria.gate");
  const verdictRaw = String(reportObj.verdict || "FAIL");
  const verdict =
    verdictRaw === "PASS" ||
    verdictRaw === "HOLD" ||
    verdictRaw === "INSUFFICIENT_POWER" ||
    verdictRaw === "FAIL"
      ? verdictRaw
      : "FAIL";
  const tracePayload = {
    schema: "physdeck.trace.v1",
    source: "invaria",
    version: "1.3.0",
    title: isSuite
      ? `Invaria Suite: ${gateName} (${verdict})`
      : `Invaria Check: ${gateName} (${verdict})`,
    gateName,
    verdict,
    summary: String(reportObj.summary || `Run ${reportObj.run_id || ""}`),
    frames,
  };
  const encoded = encodeUtf8Base64Url(JSON.stringify(tracePayload));
  return `${PHYSDECK_BASE_URL}#trace=${encoded}`;
}

const state = {
  catalog: null,
  gatesByName: {},
  activeDomainFilter: "all",
  currentReport: null,
  currentSarif: null,
  currentMarkdown: "",
  currentSourceTag: "precomputed snapshot",
  pyodide: null,
  pyodideStatus: "loading",
  pyodideBootPromise: null,
};

function getEffectiveTheme() {
  const explicit = document.documentElement.getAttribute("data-theme");
  if (explicit === "dark" || explicit === "light") {
    return explicit;
  }
  if (window.matchMedia && window.matchMedia("(prefers-color-scheme: dark)").matches) {
    return "dark";
  }
  return "light";
}

function syncThemeToggleButton() {
  const btn = document.getElementById("themeToggle");
  if (btn === null) {
    return;
  }
  const current = getEffectiveTheme();
  btn.textContent = current === "dark" ? "Light theme" : "Dark theme";
}

function toggleThemeChoice() {
  const next = getEffectiveTheme() === "dark" ? "light" : "dark";
  document.documentElement.setAttribute("data-theme", next);
  try {
    localStorage.setItem("theme", next);
  } catch (_err) {
    // Storage blocked in sandboxed iframe; keep attribute on documentElement.
  }
  syncThemeToggleButton();
}

function escapeHtml(raw) {
  const str = String(raw === null || raw === undefined ? "" : raw);
  return str
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}

function formatPythonLiteralJs(val) {
  if (val === null || val === undefined) {
    return "None";
  }
  if (typeof val === "boolean") {
    return val ? "True" : "False";
  }
  if (typeof val === "number") {
    if (Object.is(val, -0)) {
      return "-0.0";
    }
    return String(val);
  }
  if (typeof val === "string") {
    return JSON.stringify(val);
  }
  if (Array.isArray(val)) {
    return `[${val.map((item) => formatPythonLiteralJs(item)).join(", ")}]`;
  }
  if (typeof val === "object") {
    const pairs = Object.entries(val).map(
      ([k, v]) => `${JSON.stringify(k)}: ${formatPythonLiteralJs(v)}`
    );
    return `{${pairs.join(", ")}}`;
  }
  return JSON.stringify(val);
}

function buildPythonSnippetJs(gateName, paramsObj) {
  const entries = Object.entries(paramsObj || {});
  const lines = [
    "import invaria",
    "",
    "report = invaria.check(",
    `    ${JSON.stringify(gateName)},`,
  ];
  for (const [key, val] of entries) {
    lines.push(`    ${key}=${formatPythonLiteralJs(val)},`);
  }
  lines.push(")");
  lines.push("print(report.verdict.value, report.summary)");
  return lines.join("\n");
}

function setSuiteToast(msg) {
  const el = document.getElementById("suiteToast");
  if (el !== null) {
    el.textContent = msg;
  }
}

async function copyTextWithFeedback(text, buttonEl, defaultLabel) {
  let copied = false;
  if (navigator.clipboard && typeof navigator.clipboard.writeText === "function") {
    try {
      await navigator.clipboard.writeText(text);
      copied = true;
    } catch (_err) {
      copied = false;
    }
  }
  if (copied === false) {
    const temp = document.createElement("textarea");
    temp.value = text;
    temp.style.position = "fixed";
    temp.style.opacity = "0";
    document.body.appendChild(temp);
    temp.select();
    try {
      document.execCommand("copy");
      copied = true;
    } finally {
      document.body.removeChild(temp);
    }
  }
  if (buttonEl !== null && copied) {
    const prev = defaultLabel || buttonEl.textContent;
    buttonEl.textContent = "Copied";
    window.setTimeout(() => {
      buttonEl.textContent = prev;
    }, 1400);
  }
}

function updateRuntimeStatus(status, labelText, bannerMessage) {
  state.pyodideStatus = status;
  const textEl = document.getElementById("runtimeText");
  const banner = document.getElementById("runtimeBanner");

  textEl.classList.remove("is-ready", "is-offline");
  if (status === "ready") {
    textEl.classList.add("is-ready");
  } else if (status === "offline") {
    textEl.classList.add("is-offline");
  }
  textEl.textContent = labelText;

  if (bannerMessage) {
    banner.textContent = bannerMessage;
    banner.hidden = false;
  } else {
    banner.textContent = "";
    banner.hidden = true;
  }
}

function renderFindingsHtml(findings) {
  return (findings || [])
    .map((f) => {
      const sevRaw = String(f.severity || "error").toLowerCase();
      const cls = sevRaw === "warning" ? "finding-note finding-warn" : "finding-note";
      const code = escapeHtml(f.code);
      const msg = escapeHtml(f.message);
      const rem = f.remediation
        ? `<span class="finding-fix"><strong>Fix note:</strong> ${escapeHtml(f.remediation)}</span>`
        : "";
      return `<div class="${cls}"><strong>${code}:</strong> ${msg}${rem}</div>`;
    })
    .join("");
}

function renderSingleGateResult(report, engineLabel, explicitPermalink) {
  const linkEl = document.getElementById("btnOpenPhysdeckSingle");
  if (linkEl !== null) {
    linkEl.href = explicitPermalink || buildFallbackPhysdeckPermalink(report);
  }
  const vcEl = document.getElementById("btnOpenVericoreSingle");
  if (vcEl !== null && report && report.gate_name) {
    const dom = GATE_TO_VERICORE_DOMAIN[report.gate_name] || "cps";
    vcEl.href = `${VERICORE_BASE_URL}#domain=${dom}`;
  }
  const box = document.getElementById("pgResult");
  const verdictSafe = escapeHtml(report.verdict);
  const durMs = Number(report.duration_ms || 0).toFixed(2);
  const metricEntries = Object.entries(report.metrics || {});
  const metricsTable =
    metricEntries.length > 0
      ? `<div class="table-wrap" tabindex="0">
           <table class="data-table">
             <thead><tr><th>Measured quantity</th><th>Value</th></tr></thead>
             <tbody>${metricEntries
               .map(
                 ([k, v]) =>
                   `<tr><td><code>${escapeHtml(k)}</code></td>` +
                   `<td><code>${escapeHtml(v)}</code></td></tr>`
               )
               .join("")}</tbody>
           </table>
         </div>`
      : "";
  const findingsHtml = renderFindingsHtml(report.findings);
  box.innerHTML = `
    <div class="check-head">
      <span class="check-name">${escapeHtml(report.gate_name)}</span>
      <span class="tag tag-${verdictSafe}">${verdictSafe}</span>
    </div>
    <div class="check-meta">
      domain: <code>${escapeHtml(report.domain)}</code> &middot; ${durMs} ms &middot; ${escapeHtml(engineLabel)}
    </div>
    <div class="check-summary">${escapeHtml(report.summary)}</div>
    ${findingsHtml}
    ${metricsTable}
  `;
}

function renderGateGrid() {
  const grid = document.getElementById("gateGrid");
  grid.innerHTML = "";
  if (state.currentReport === null) {
    grid.innerHTML = `<div class="empty-hint">Run a suite above to inspect check outputs.</div>`;
    return;
  }
  const visible = (state.currentReport.gates || []).filter((g) =>
    state.activeDomainFilter === "all" ? true : g.domain === state.activeDomainFilter
  );
  if (visible.length === 0) {
    grid.innerHTML =
      `<div class="empty-hint">No checks in the current run match domain ` +
      `<code>${escapeHtml(state.activeDomainFilter)}</code>.</div>`;
    return;
  }
  for (const g of visible) {
    const card = document.createElement("article");
    card.className = "check-card";
    const verdictSafe = escapeHtml(g.verdict);
    const durMs = Number(g.duration_ms || 0).toFixed(2);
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

function renderLedger(ledgerPayload) {
  const chainValid = Boolean(ledgerPayload && ledgerPayload.chain_valid);
  const statChain = document.getElementById("statChain");
  statChain.textContent = chainValid ? "verified" : "tampered";
  statChain.className = chainValid ? "stat-value stat-ok" : "stat-value stat-bad";

  const tbody = document.getElementById("ledgerBody");
  tbody.innerHTML = "";
  const runs = (ledgerPayload && ledgerPayload.runs) || [];
  for (const row of runs) {
    const tr = document.createElement("tr");
    const verdictSafe = escapeHtml(row.verdict);
    const durText = `${Number(row.total_duration_ms || 0).toFixed(2)} ms`;
    const prevShort = escapeHtml(String(row.prev_hash || "").slice(0, 12));
    const entryShort = escapeHtml(String(row.entry_hash || "").slice(0, 12));
    tr.innerHTML = `
      <td><code>${escapeHtml(row.run_id)}</code></td>
      <td>${escapeHtml(row.suite_name)}</td>
      <td><span class="tag tag-${verdictSafe}">${verdictSafe}</span></td>
      <td>${escapeHtml(row.gate_count)}</td>
      <td><code>${escapeHtml(durText)}</code></td>
      <td><code>${prevShort}&hellip; &rarr; ${entryShort}&hellip;</code></td>
    `;
    tbody.appendChild(tr);
  }
}

function applySuiteBundle(bundle, sourceLabel) {
  state.currentReport = bundle.report;
  state.currentSarif = bundle.sarif;
  state.currentMarkdown = bundle.markdown;
  state.currentSourceTag = sourceLabel;

  const suiteLinkEl = document.getElementById("btnOpenPhysdeckSuite");
  if (suiteLinkEl !== null) {
    suiteLinkEl.href =
      bundle.physdeck_permalink || buildFallbackPhysdeckPermalink(bundle.report);
  }

  const rep = bundle.report;
  const verdictSafe = escapeHtml(rep.verdict);
  document.getElementById("statVerdict").innerHTML =
    `<span class="tag tag-${verdictSafe}">${verdictSafe}</span>`;
  document.getElementById("statRunId").textContent = rep.run_id;
  const gateCount = (rep.gates || []).length;
  const durMs = Number(rep.total_duration_ms || 0).toFixed(2);
  document.getElementById("statGatesAndTime").textContent =
    `${gateCount} checks (${durMs} ms, ${sourceLabel})`;

  renderGateGrid();
  if (bundle.ledger) {
    renderLedger(bundle.ledger);
  }
}

function populateGateSelector(gates) {
  const selectEl = document.getElementById("pgGateSelect");
  const grouped = {};
  for (const gate of gates) {
    const label = gate.domain_label || gate.domain;
    if (grouped[label] === undefined) {
      grouped[label] = [];
    }
    grouped[label].push(gate);
  }

  const htmlParts = [];
  for (const [groupLabel, items] of Object.entries(grouped)) {
    const options = items
      .map(
        (g) =>
          `<option value="${escapeHtml(g.name)}">` +
          `${escapeHtml(g.name)} (${escapeHtml(g.plain_title)})</option>`
      )
      .join("");
    htmlParts.push(`<optgroup label="${escapeHtml(groupLabel)}">${options}</optgroup>`);
  }
  selectEl.innerHTML = htmlParts.join("");
}

function selectGatePreset(gateName, presetKind) {
  const info = state.gatesByName[gateName];
  if (info === undefined) {
    return;
  }
  document.getElementById("pgWhyText").textContent = info.plain_why;
  const listEl = document.getElementById("pgParamList");
  listEl.innerHTML = (info.key_params || [])
    .map(
      (p) =>
        `<li><code>${escapeHtml(p.name)}</code> ` +
        `(<code>${escapeHtml(p.type_and_default)}</code>): ` +
        `${escapeHtml(p.description)}</li>`
    )
    .join("");

  const isBuggy = presetKind === "failing";
  const rawJson = isBuggy ? info.failing_json : info.passing_json;
  const exampleObj = isBuggy ? info.failing_example : info.passing_example;
  document.getElementById("pgParams").value = rawJson;

  const snippet = isBuggy
    ? buildPythonSnippetJs(gateName, exampleObj)
    : info.python_snippet || buildPythonSnippetJs(gateName, exampleObj);
  document.getElementById("pgSnippetCode").textContent = snippet;

  const preReport = isBuggy ? info.precomputed_failing_report : info.precomputed_passing_report;
  if (preReport) {
    renderSingleGateResult(preReport, "precomputed preset");
  }
}

function syncSnippetFromEditor() {
  const gateName = document.getElementById("pgGateSelect").value;
  if (gateName === "") {
    return;
  }
  try {
    const parsed = JSON.parse(document.getElementById("pgParams").value || "{}");
    if (parsed !== null && typeof parsed === "object" && Array.isArray(parsed) === false) {
      document.getElementById("pgSnippetCode").textContent = buildPythonSnippetJs(
        gateName,
        parsed
      );
    }
  } catch (_err) {
    // Keep last valid snippet while user edits JSON.
  }
}

function loadExternalScript(srcUrl) {
  return new Promise((resolve, reject) => {
    const script = document.createElement("script");
    script.src = srcUrl;
    script.async = true;
    script.onload = () => resolve();
    script.onerror = () => reject(new Error(`Unable to reach ${srcUrl}`));
    document.head.appendChild(script);
  });
}

async function bootPyodideKernel(wheelManifest) {
  try {
    const wheelUrl = new URL(wheelManifest.wheel, window.location.href).href;
    const wheelBytesPromise = fetch(wheelUrl).then((res) => {
      if (res.ok === false) {
        throw new Error(`Failed to fetch local wheel (${res.status})`);
      }
      return res.arrayBuffer();
    });

    await loadExternalScript(PYODIDE_SCRIPT_URL);
    if (typeof window.loadPyodide !== "function") {
      throw new Error("loadPyodide global unavailable after script load");
    }

    const pyodide = await window.loadPyodide({ indexURL: PYODIDE_CDN_BASE });
    const [wheelBuf] = await Promise.all([
      wheelBytesPromise,
      pyodide.loadPackage(["numpy", "pydantic", "pyyaml", "sqlite3", "micropip"]),
    ]);

    const wheelFilename = wheelManifest.wheel.split("/").pop() || "invaria-1.3.0-py3-none-any.whl";
    const emfsWheelPath = `/tmp/${wheelFilename}`;
    pyodide.FS.writeFile(emfsWheelPath, new Uint8Array(wheelBuf));

    pyodide.globals.set("_invaria_emfs_wheel", `emfs:${emfsWheelPath}`);
    await pyodide.runPythonAsync(
      "import micropip\nawait micropip.install(_invaria_emfs_wheel, deps=False)\n"
    );
    pyodide.globals.delete("_invaria_emfs_wheel");

    await pyodide.runPythonAsync(PYTHON_BRIDGE_INIT);

    if (state.catalog && state.catalog.precomputed_suites) {
      const seedFn = pyodide.globals.get("wasm_seed_initial_suites");
      try {
        const passStr = JSON.stringify(state.catalog.precomputed_suites.passing.report);
        const failStr = JSON.stringify(state.catalog.precomputed_suites.showcase_failures.report);
        const seededJson = seedFn(passStr, failStr);
        renderLedger(JSON.parse(seededJson));
      } finally {
        seedFn.destroy();
      }
    }

    state.pyodide = pyodide;
    updateRuntimeStatus("ready", "Python in browser: CPython 3.12 + NumPy ready", "");
    return pyodide;
  } catch (err) {
    const reason = err && err.message ? err.message : String(err);
    updateRuntimeStatus(
      "offline",
      "Python in browser: offline (precomputed results active)",
      `Pyodide WebAssembly runtime could not be loaded (${reason}). Precomputed 22-check baseline, ` +
        `5-bug examples, coupled loop, check presets, SHA-256 log, and SARIF 2.1.0 download remain active.`
    );
    return null;
  }
}

async function ensurePyodideReady() {
  if (state.pyodideStatus === "ready" && state.pyodide !== null) {
    return state.pyodide;
  }
  if (state.pyodideStatus === "loading" && state.pyodideBootPromise !== null) {
    return await state.pyodideBootPromise;
  }
  return null;
}

async function handleRunSingleGate() {
  const gateName = document.getElementById("pgGateSelect").value;
  if (gateName === "") {
    return;
  }
  const rawParams = document.getElementById("pgParams").value || "{}";
  let parsedCheck = null;
  try {
    parsedCheck = JSON.parse(rawParams);
  } catch (err) {
    const msg = escapeHtml(err && err.message ? err.message : String(err));
    document.getElementById("pgResult").innerHTML =
      `<div class="finding-note"><strong>JSON parse error:</strong> ${msg}</div>`;
    return;
  }
  if (
    parsedCheck === null ||
    typeof parsedCheck !== "object" ||
    Array.isArray(parsedCheck)
  ) {
    document.getElementById("pgResult").innerHTML =
      `<div class="finding-note"><strong>JSON error:</strong> Parameters must be a JSON object.</div>`;
    return;
  }

  if (state.pyodideStatus === "loading") {
    document.getElementById("pgResult").innerHTML =
      `<div class="empty-hint">Finishing CPython 3.12 + NumPy boot, then running check...</div>`;
  }

  const pyodide = await ensurePyodideReady();
  if (pyodide === null) {
    const info = state.gatesByName[gateName];
    if (info !== undefined) {
      const normalizedInput = rawParams.trim();
      if (normalizedInput === info.passing_json.trim() && info.precomputed_passing_report) {
        renderSingleGateResult(info.precomputed_passing_report, "precomputed offline preset");
        return;
      }
      if (normalizedInput === info.failing_json.trim() && info.precomputed_failing_report) {
        renderSingleGateResult(info.precomputed_failing_report, "precomputed offline preset");
        return;
      }
    }
    document.getElementById("pgResult").innerHTML =
      `<div class="finding-note finding-warn"><strong>Offline mode:</strong> ` +
      `Edited JSON parameters require the Pyodide WebAssembly runtime from jsDelivr. ` +
      `Use Valid input or Silent-bug input while offline.</div>`;
    return;
  }

  const btn = document.getElementById("btnRunGate");
  btn.disabled = true;
  try {
    const runFn = pyodide.globals.get("wasm_run_single_gate");
    let resultStr = "";
    try {
      resultStr = runFn(gateName, rawParams);
    } finally {
      runFn.destroy();
    }
    const payload = JSON.parse(resultStr);
    document.getElementById("pgSnippetCode").textContent = payload.python_snippet;
    renderSingleGateResult(
      payload.report,
      "CPython 3.12 + NumPy (WASM)",
      payload.physdeck_permalink
    );
  } catch (err) {
    const errText = escapeHtml(err && err.message ? err.message : String(err));
    document.getElementById("pgResult").innerHTML =
      `<div class="finding-note"><strong>Execution error:</strong> ${errText}</div>`;
  } finally {
    btn.disabled = false;
  }
}

async function handleRunDemoSuite(mode) {
  const errBox = document.getElementById("tomlErrorBox");
  errBox.hidden = true;

  if (state.pyodideStatus === "ready" && state.pyodide !== null) {
    setSuiteToast(`Running ${mode} suite in CPython 3.12...`);
    try {
      const demoFn = state.pyodide.globals.get("wasm_run_demo_suite");
      let bundleStr = "";
      try {
        bundleStr = demoFn(mode);
      } finally {
        demoFn.destroy();
      }
      const bundle = JSON.parse(bundleStr);
      applySuiteBundle(bundle, "CPython 3.12 WASM");
      setSuiteToast(`Completed ${bundle.report.run_id} (${bundle.report.verdict}).`);
      return;
    } catch (err) {
      const msg = err && err.message ? err.message : String(err);
      setSuiteToast(`Python error: ${msg}`);
      return;
    }
  }

  if (
    state.catalog &&
    state.catalog.precomputed_suites &&
    state.catalog.precomputed_suites[mode]
  ) {
    const pre = state.catalog.precomputed_suites[mode];
    applySuiteBundle(
      {
        report: pre.report,
        sarif: pre.sarif,
        markdown: pre.markdown,
        ledger: state.catalog.initial_ledger,
      },
      state.pyodideStatus === "loading" ? "precomputed (WASM loading)" : "offline snapshot"
    );
    setSuiteToast(`Loaded ${pre.report.suite_name} (${pre.report.verdict}).`);
  }
}

async function handleRunCustomToml() {
  const errBox = document.getElementById("tomlErrorBox");
  errBox.hidden = true;
  const tomlText = document.getElementById("tomlEditor").value || "";
  if (tomlText.trim() === "") {
    errBox.innerHTML = "<strong>TOML error:</strong> Manifest editor is empty.";
    errBox.hidden = false;
    return;
  }

  if (state.pyodideStatus === "loading") {
    setSuiteToast("Waiting for CPython 3.12 to finish loading...");
  }
  const pyodide = await ensurePyodideReady();
  if (pyodide === null) {
    errBox.innerHTML =
      "<strong>Offline mode:</strong> Running edited TOML manifests requires " +
      "CPython 3.12 tomllib in WebAssembly (jsDelivr CDN unreachable).";
    errBox.hidden = false;
    return;
  }

  const btn = document.getElementById("btnRunToml");
  btn.disabled = true;
  setSuiteToast("Running invaria.toml manifest in CPython 3.12...");
  try {
    const tomlFn = pyodide.globals.get("wasm_run_toml_manifest");
    let bundleStr = "";
    try {
      bundleStr = tomlFn(tomlText);
    } finally {
      tomlFn.destroy();
    }
    const bundle = JSON.parse(bundleStr);
    applySuiteBundle(bundle, "CPython 3.12 WASM (TOML)");
    setSuiteToast(`Completed ${bundle.report.run_id} (${bundle.report.verdict}) from TOML.`);
  } catch (err) {
    const rawMsg = err && err.message ? err.message : String(err);
    const tailLine = rawMsg.trim().split("\n").slice(-2).join(" ");
    errBox.innerHTML = `<strong>TOML manifest error:</strong> ${escapeHtml(tailLine)}`;
    errBox.hidden = false;
    setSuiteToast("TOML manifest failed validation.");
  } finally {
    btn.disabled = false;
  }
}

function handleDownloadSarif() {
  if (state.currentSarif === null) {
    return;
  }
  const text = `${JSON.stringify(state.currentSarif, null, 2)}\n`;
  const blob = new Blob([text], { type: "application/sarif+json;charset=utf-8" });
  const url = URL.createObjectURL(blob);
  const anchor = document.createElement("a");
  const runId = (state.currentReport && state.currentReport.run_id) || "report";
  anchor.href = url;
  anchor.download = `invaria-${runId}.sarif`;
  document.body.appendChild(anchor);
  anchor.click();
  document.body.removeChild(anchor);
  URL.revokeObjectURL(url);
  setSuiteToast("Downloaded SARIF 2.1.0 report.");
}

function bindEvents() {
  const themeBtn = document.getElementById("themeToggle");
  if (themeBtn !== null) {
    themeBtn.addEventListener("click", toggleThemeChoice);
  }
  if (window.matchMedia) {
    const mq = window.matchMedia("(prefers-color-scheme: dark)");
    if (typeof mq.addEventListener === "function") {
      mq.addEventListener("change", syncThemeToggleButton);
    }
  }
  syncThemeToggleButton();

  document.getElementById("pgGateSelect").addEventListener("change", (ev) => {
    selectGatePreset(ev.target.value, "passing");
  });
  document.getElementById("btnLoadPassing").addEventListener("click", () => {
    selectGatePreset(document.getElementById("pgGateSelect").value, "passing");
  });
  document.getElementById("btnLoadBuggy").addEventListener("click", () => {
    selectGatePreset(document.getElementById("pgGateSelect").value, "failing");
  });
  document.getElementById("pgParams").addEventListener("input", () => {
    syncSnippetFromEditor();
  });
  document.getElementById("btnRunGate").addEventListener("click", () => {
    handleRunSingleGate();
  });

  document.getElementById("btnCopySnippet").addEventListener("click", (ev) => {
    const code = document.getElementById("pgSnippetCode").textContent || "";
    copyTextWithFeedback(code, ev.currentTarget, "Copy Python");
  });

  document.getElementById("btnRunPassingSuite").addEventListener("click", () => {
    handleRunDemoSuite("passing");
  });
  document.getElementById("btnRunFailuresSuite").addEventListener("click", () => {
    handleRunDemoSuite("showcase_failures");
  });
  const coupledBtn = document.getElementById("btnRunCoupledSuite");
  if (coupledBtn !== null) {
    coupledBtn.addEventListener("click", () => {
      handleRunDemoSuite("coupled");
    });
  }
  document.getElementById("btnDownloadSarif").addEventListener("click", () => {
    handleDownloadSarif();
  });
  document.getElementById("btnCopyMarkdown").addEventListener("click", (ev) => {
    if (state.currentMarkdown) {
      copyTextWithFeedback(state.currentMarkdown, ev.currentTarget, "Copy Markdown");
    }
  });

  document.getElementById("btnLoadFullToml").addEventListener("click", () => {
    if (state.catalog && state.catalog.starter_toml) {
      document.getElementById("tomlEditor").value = state.catalog.starter_toml;
      document.getElementById("tomlErrorBox").hidden = true;
    }
  });
  document.getElementById("btnLoadMinToml").addEventListener("click", () => {
    if (state.catalog && state.catalog.minimal_toml) {
      document.getElementById("tomlEditor").value = state.catalog.minimal_toml;
      document.getElementById("tomlErrorBox").hidden = true;
    }
  });
  document.getElementById("btnRunToml").addEventListener("click", () => {
    handleRunCustomToml();
  });

  document.getElementById("domainFilters").addEventListener("click", (ev) => {
    const btn = ev.target.closest(".filter-btn");
    if (btn === null) {
      return;
    }
    state.activeDomainFilter = btn.getAttribute("data-domain") || "all";
    for (const el of document.querySelectorAll(".filter-btn")) {
      el.classList.toggle("active", el === btn);
      el.setAttribute("aria-pressed", String(el === btn));
    }
    renderGateGrid();
  });

  for (const copyBtn of document.querySelectorAll(".qs-copy-btn")) {
    copyBtn.addEventListener("click", (ev) => {
      const targetId = ev.currentTarget.getAttribute("data-copy-target");
      const codeEl = targetId ? document.getElementById(targetId) : null;
      if (codeEl !== null) {
        copyTextWithFeedback(codeEl.textContent || "", ev.currentTarget, "Copy");
      }
    });
  }

  const stackCodeEl = document.getElementById("stackRecipeCode");
  const stackTabsEl = document.getElementById("stackTabs");
  const copyStackBtn = document.getElementById("btnCopyStackRecipe");
  if (stackCodeEl !== null) {
    stackCodeEl.textContent = STACK_RECIPES.tesseract;
  }
  if (stackTabsEl !== null && stackCodeEl !== null) {
    stackTabsEl.addEventListener("click", (ev) => {
      const tab = ev.target.closest(".stack-tab");
      if (tab === null) {
        return;
      }
      const key = tab.getAttribute("data-stack") || "tesseract";
      if (STACK_RECIPES[key]) {
        stackCodeEl.textContent = STACK_RECIPES[key];
      }
      for (const el of stackTabsEl.querySelectorAll(".stack-tab")) {
        el.classList.toggle("active", el === tab);
        el.setAttribute("aria-pressed", String(el === tab));
      }
    });
  }
  if (copyStackBtn !== null && stackCodeEl !== null) {
    copyStackBtn.addEventListener("click", (ev) => {
      copyTextWithFeedback(stackCodeEl.textContent || "", ev.currentTarget, "Copy snippet");
    });
  }
}

async function initInvariaNote() {
  bindEvents();
  try {
    const [catalogRes, wheelRes] = await Promise.all([
      fetch("./catalog.json"),
      fetch("./wheel-manifest.json"),
    ]);
    if (catalogRes.ok === false) {
      throw new Error(`Failed to load catalog.json (${catalogRes.status})`);
    }
    const catalog = await catalogRes.json();
    const wheelManifest = wheelRes.ok
      ? await wheelRes.json()
      : { wheel: "wheels/invaria-1.3.0-py3-none-any.whl", version: "1.3.0" };

    state.catalog = catalog;
    state.gatesByName = {};
    for (const g of catalog.gates || []) {
      state.gatesByName[g.name] = g;
    }

    populateGateSelector(catalog.gates || []);
    if (catalog.gates && catalog.gates.length > 0) {
      const hashGate = resolveGateFromUrlHash(state.gatesByName);
      const initialGate = hashGate || catalog.gates[0].name;
      document.getElementById("pgGateSelect").value = initialGate;
      selectGatePreset(initialGate, "passing");
    }
    window.addEventListener("hashchange", () => {
      const nextGate = resolveGateFromUrlHash(state.gatesByName);
      if (nextGate !== null) {
        document.getElementById("pgGateSelect").value = nextGate;
        selectGatePreset(nextGate, "passing");
      }
    });

    document.getElementById("tomlEditor").value = catalog.starter_toml || "";

    if (catalog.precomputed_suites && catalog.precomputed_suites.passing) {
      const initialSuite = catalog.precomputed_suites.passing;
      applySuiteBundle(
        {
          report: initialSuite.report,
          sarif: initialSuite.sarif,
          markdown: initialSuite.markdown,
          ledger: catalog.initial_ledger,
        },
        "precomputed snapshot"
      );
    }

    state.pyodideBootPromise = bootPyodideKernel(wheelManifest);
  } catch (err) {
    const msg = err && err.message ? err.message : String(err);
    updateRuntimeStatus(
      "offline",
      "Python in browser: catalog initialization error",
      `Unable to load check catalog: ${msg}`
    );
  }
}

function initOfflinePwa() {
  const installBtn = document.getElementById("installPwaBtn");
  let deferredPrompt = null;
  if (installBtn) {
    window.addEventListener("beforeinstallprompt", (ev) => {
      ev.preventDefault();
      deferredPrompt = ev;
      installBtn.hidden = false;
    });
    window.addEventListener("appinstalled", () => {
      deferredPrompt = null;
      installBtn.hidden = true;
    });
    installBtn.addEventListener("click", () => {
      if (deferredPrompt === null) {
        return;
      }
      const promptEvent = deferredPrompt;
      deferredPrompt = null;
      installBtn.hidden = true;
      promptEvent.prompt();
    });
  }
  if ("serviceWorker" in navigator && window.self === window.top) {
    navigator.serviceWorker.register("./sw.js", { scope: "./" }).catch(() => {});
  }
}

document.addEventListener("DOMContentLoaded", () => {
  initOfflinePwa();
  initInvariaNote();
});
