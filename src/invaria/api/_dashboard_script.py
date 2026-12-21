# Copyright 2026 Zuhal Karadavut
# SPDX-License-Identifier: Apache-2.0
"""Inline client script for the local FastAPI verification UI."""

DASHBOARD_SCRIPT_TAIL = r"""    let currentReport = null;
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
