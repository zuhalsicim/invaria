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
from invaria.demo import build_demo_manifest
from invaria.storage.ledger import SqliteAuditLedger

_BROWSER_LEDGER = SqliteAuditLedger(Path("/tmp/invaria_playground_ledger.sqlite3"))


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
        raise ValueError("Gate parameters must decode to a JSON object.")
    report = invaria.check(gate_name, **params)
    snippet = render_python_snippet(gate_name, params)
    return json.dumps(
        {
            "report": report.model_dump(mode="json"),
            "python_snippet": snippet,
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
            "ledger": {
                "tenant_id": "default",
                "chain_valid": chain_valid,
                "runs": runs,
            },
        }
    )


def wasm_run_demo_suite(mode: str) -> str:
    manifest = build_demo_manifest(mode)
    suite_report = run_manifest(manifest)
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

const state = {
  catalog: null,
  gatesByName: {},
  activeDomainFilter: "all",
  currentReport: null,
  currentSarif: null,
  currentMarkdown: "",
  currentSourceTag: "Precomputed instant snapshot",
  pyodide: null,
  pyodideStatus: "loading",
  pyodideBootPromise: null,
};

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

function updateRuntimeBadge(status, labelText, bannerMessage) {
  state.pyodideStatus = status;
  const badge = document.getElementById("runtimeBadge");
  const textEl = document.getElementById("runtimeText");
  const banner = document.getElementById("runtimeBanner");

  badge.classList.remove("runtime-loading", "runtime-ready", "runtime-offline");
  if (status === "ready") {
    badge.classList.add("runtime-ready");
  } else if (status === "offline") {
    badge.classList.add("runtime-offline");
  } else {
    badge.classList.add("runtime-loading");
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
      const sevLabel = escapeHtml(sevRaw.toUpperCase());
      const cls = sevRaw === "warning" ? "finding finding-warn" : "finding";
      const code = escapeHtml(f.code);
      const msg = escapeHtml(f.message);
      const rem = f.remediation ? ` <em>Fix: ${escapeHtml(f.remediation)}</em>` : "";
      return `<div class="${cls}"><strong>[${sevLabel}] ${code}:</strong> ${msg}${rem}</div>`;
    })
    .join("");
}

function renderSingleGateResult(report, engineLabel) {
  const box = document.getElementById("pgResult");
  const verdictSafe = escapeHtml(report.verdict);
  const durMs = Number(report.duration_ms || 0).toFixed(2);
  const metricEntries = Object.entries(report.metrics || {});
  const metricsTable =
    metricEntries.length > 0
      ? `<div class="table-wrap" style="margin-top:0.7rem;">
           <table>
             <thead><tr><th>Metric</th><th>Measured Value</th></tr></thead>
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
    <div class="gate-head">
      <span class="gate-name">${escapeHtml(report.gate_name)}</span>
      <span class="pill pill-${verdictSafe}">${verdictSafe}</span>
    </div>
    <div class="gate-meta">
      Domain: <code>${escapeHtml(report.domain)}</code> &bull; ${durMs} ms &bull; ${escapeHtml(engineLabel)}
    </div>
    <div class="gate-summary">${escapeHtml(report.summary)}</div>
    ${findingsHtml}
    ${metricsTable}
  `;
}

function renderGateGrid() {
  const grid = document.getElementById("gateGrid");
  grid.innerHTML = "";
  if (state.currentReport === null) {
    grid.innerHTML = `<div class="empty-hint">Select a suite run above to inspect gate telemetry.</div>`;
    return;
  }
  const visible = (state.currentReport.gates || []).filter((g) =>
    state.activeDomainFilter === "all" ? true : g.domain === state.activeDomainFilter
  );
  if (visible.length === 0) {
    grid.innerHTML =
      `<div class="empty-hint">No gates in the current suite match domain filter ` +
      `<code>${escapeHtml(state.activeDomainFilter)}</code>.</div>`;
    return;
  }
  for (const g of visible) {
    const card = document.createElement("article");
    card.className = "gate-card";
    const verdictSafe = escapeHtml(g.verdict);
    const durMs = Number(g.duration_ms || 0).toFixed(2);
    const findingsHtml = renderFindingsHtml(g.findings);
    card.innerHTML = `
      <div class="gate-head">
        <span class="gate-name">${escapeHtml(g.gate_name)}</span>
        <span class="pill pill-${verdictSafe}">${verdictSafe}</span>
      </div>
      <div class="gate-meta">
        Domain: <code>${escapeHtml(g.domain)}</code> &bull; ${durMs} ms
      </div>
      <div class="gate-summary">${escapeHtml(g.summary)}</div>
      ${findingsHtml}
    `;
    grid.appendChild(card);
  }
}

function renderLedger(ledgerPayload) {
  const chainValid = Boolean(ledgerPayload && ledgerPayload.chain_valid);
  const statChain = document.getElementById("statChain");
  statChain.textContent = chainValid ? "VERIFIED" : "TAMPERED";
  statChain.style.color = chainValid ? "var(--pass)" : "var(--fail)";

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
      <td><span class="pill pill-${verdictSafe}">${verdictSafe}</span></td>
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

  const rep = bundle.report;
  const verdictSafe = escapeHtml(rep.verdict);
  document.getElementById("statVerdict").innerHTML =
    `<span class="pill pill-${verdictSafe}">${verdictSafe}</span>`;
  document.getElementById("statRunId").textContent = rep.run_id;
  const gateCount = (rep.gates || []).length;
  const durMs = Number(rep.total_duration_ms || 0).toFixed(2);
  document.getElementById("statGatesAndTime").textContent =
    `${gateCount} gates (${durMs} ms, ${sourceLabel})`;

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
    renderSingleGateResult(preReport, "Precomputed preset snapshot");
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
    // Keep last valid snippet while user is mid-edit.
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

    const wheelFilename = wheelManifest.wheel.split("/").pop() || "invaria-1.0.0-py3-none-any.whl";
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
    updateRuntimeBadge("ready", "Runtime: Live CPython + NumPy (WASM Ready)", "");
    return pyodide;
  } catch (err) {
    const reason = err && err.message ? err.message : String(err);
    updateRuntimeBadge(
      "offline",
      "Runtime: Precomputed Offline Mode (CDN Blocked)",
      `Pyodide WebAssembly CDN could not be loaded (${reason}). Precomputed 15-gate baseline, ` +
        `5-bug audit, gate presets, SHA-256 ledger, and SARIF 2.1.0 download remain active.`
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
      `<div class="finding"><strong>[JSON ERROR]</strong> Invalid parameter JSON: ${msg}</div>`;
    return;
  }
  if (
    parsedCheck === null ||
    typeof parsedCheck !== "object" ||
    Array.isArray(parsedCheck)
  ) {
    document.getElementById("pgResult").innerHTML =
      `<div class="finding"><strong>[JSON ERROR]</strong> Gate parameters must be a JSON object.</div>`;
    return;
  }

  if (state.pyodideStatus === "loading") {
    document.getElementById("pgResult").innerHTML =
      `<div class="empty-hint">Finishing CPython 3.12 + NumPy WASM boot, then executing gate...</div>`;
  }

  const pyodide = await ensurePyodideReady();
  if (pyodide === null) {
    const info = state.gatesByName[gateName];
    if (info !== undefined) {
      const normalizedInput = rawParams.trim();
      if (normalizedInput === info.passing_json.trim() && info.precomputed_passing_report) {
        renderSingleGateResult(info.precomputed_passing_report, "Precomputed offline preset");
        return;
      }
      if (normalizedInput === info.failing_json.trim() && info.precomputed_failing_report) {
        renderSingleGateResult(info.precomputed_failing_report, "Precomputed offline preset");
        return;
      }
    }
    document.getElementById("pgResult").innerHTML =
      `<div class="finding finding-warn"><strong>[OFFLINE MODE]</strong> ` +
      `Custom edited JSON parameters require the Pyodide WebAssembly runtime from jsDelivr. ` +
      `Use Load Passing Preset or Load Buggy Preset while offline.</div>`;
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
    renderSingleGateResult(payload.report, "Live CPython 3.12 + NumPy WASM");
  } catch (err) {
    const errText = escapeHtml(err && err.message ? err.message : String(err));
    document.getElementById("pgResult").innerHTML =
      `<div class="finding"><strong>[GATE EXECUTION ERROR]</strong> ${errText}</div>`;
  } finally {
    btn.disabled = false;
  }
}

async function handleRunDemoSuite(mode) {
  const errBox = document.getElementById("tomlErrorBox");
  errBox.hidden = true;

  if (state.pyodideStatus === "ready" && state.pyodide !== null) {
    setSuiteToast(`Executing ${mode} suite in CPython 3.12 WASM...`);
    try {
      const demoFn = state.pyodide.globals.get("wasm_run_demo_suite");
      let bundleStr = "";
      try {
        bundleStr = demoFn(mode);
      } finally {
        demoFn.destroy();
      }
      const bundle = JSON.parse(bundleStr);
      applySuiteBundle(bundle, "Live CPython WASM");
      setSuiteToast(`Completed ${bundle.report.run_id} (${bundle.report.verdict}) in WASM.`);
      return;
    } catch (err) {
      const msg = err && err.message ? err.message : String(err);
      setSuiteToast(`WASM error: ${msg}`);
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
      state.pyodideStatus === "loading" ? "0 ms precomputed (WASM booting)" : "Offline snapshot"
    );
    setSuiteToast(`Loaded ${pre.report.suite_name} (${pre.report.verdict}).`);
  }
}

async function handleRunCustomToml() {
  const errBox = document.getElementById("tomlErrorBox");
  errBox.hidden = true;
  const tomlText = document.getElementById("tomlEditor").value || "";
  if (tomlText.trim() === "") {
    errBox.innerHTML = "<strong>[TOML ERROR]</strong> Manifest editor is empty.";
    errBox.hidden = false;
    return;
  }

  if (state.pyodideStatus === "loading") {
    setSuiteToast("Waiting for CPython 3.12 WASM kernel to finish booting...");
  }
  const pyodide = await ensurePyodideReady();
  if (pyodide === null) {
    errBox.innerHTML =
      "<strong>[OFFLINE MODE]</strong> Parsing arbitrary custom TOML manifests requires " +
      "CPython 3.12 tomllib in WebAssembly (jsDelivr CDN unreachable).";
    errBox.hidden = false;
    return;
  }

  const btn = document.getElementById("btnRunToml");
  btn.disabled = true;
  setSuiteToast("Executing custom invaria.toml manifest in CPython WASM...");
  try {
    const tomlFn = pyodide.globals.get("wasm_run_toml_manifest");
    let bundleStr = "";
    try {
      bundleStr = tomlFn(tomlText);
    } finally {
      tomlFn.destroy();
    }
    const bundle = JSON.parse(bundleStr);
    applySuiteBundle(bundle, "Live CPython WASM (TOML)");
    setSuiteToast(`Completed ${bundle.report.run_id} (${bundle.report.verdict}) from custom TOML.`);
  } catch (err) {
    const rawMsg = err && err.message ? err.message : String(err);
    const tailLine = rawMsg.trim().split("\n").slice(-2).join(" ");
    errBox.innerHTML = `<strong>[TOML MANIFEST ERROR]</strong> ${escapeHtml(tailLine)}`;
    errBox.hidden = false;
    setSuiteToast("Custom TOML manifest failed validation.");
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
  setSuiteToast("Downloaded SARIF 2.1.0 artifact.");
}

function bindEvents() {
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
    copyTextWithFeedback(code, ev.currentTarget, "Copy Python Snippet");
  });

  document.getElementById("btnRunPassingSuite").addEventListener("click", () => {
    handleRunDemoSuite("passing");
  });
  document.getElementById("btnRunFailuresSuite").addEventListener("click", () => {
    handleRunDemoSuite("showcase_failures");
  });
  document.getElementById("btnDownloadSarif").addEventListener("click", () => {
    handleDownloadSarif();
  });
  document.getElementById("btnCopyMarkdown").addEventListener("click", (ev) => {
    if (state.currentMarkdown) {
      copyTextWithFeedback(state.currentMarkdown, ev.currentTarget, "Copy Markdown Report");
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
    const btn = ev.target.closest(".filter-pill");
    if (btn === null) {
      return;
    }
    state.activeDomainFilter = btn.getAttribute("data-domain") || "all";
    for (const el of document.querySelectorAll(".filter-pill")) {
      el.classList.toggle("active", el === btn);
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
}

async function initPlaygroundApp() {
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
      : { wheel: "wheels/invaria-1.0.0-py3-none-any.whl", version: "1.0.0" };

    state.catalog = catalog;
    state.gatesByName = {};
    for (const g of catalog.gates || []) {
      state.gatesByName[g.name] = g;
    }

    populateGateSelector(catalog.gates || []);
    if (catalog.gates && catalog.gates.length > 0) {
      selectGatePreset(catalog.gates[0].name, "passing");
    }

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
        "0 ms instant snapshot"
      );
    }

    state.pyodideBootPromise = bootPyodideKernel(wheelManifest);
  } catch (err) {
    const msg = err && err.message ? err.message : String(err);
    updateRuntimeBadge(
      "offline",
      "Runtime: Initialization Error",
      `Unable to initialize playground catalog: ${msg}`
    );
  }
}

document.addEventListener("DOMContentLoaded", () => {
  initPlaygroundApp();
});
