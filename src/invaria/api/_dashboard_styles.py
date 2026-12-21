# Copyright 2026 Zuhal Karadavut
# SPDX-License-Identifier: Apache-2.0
"""Stylesheet tokens and layout rules for the local FastAPI verification UI."""

DASHBOARD_CSS = r"""    :root {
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
"""
