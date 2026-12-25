# Copyright 2026 Zuhal Karadavut
# SPDX-License-Identifier: Apache-2.0
"""Unified command-line interface for Invaria verification suites, gates, MCP, and API."""

from __future__ import annotations

import argparse
import importlib
import json
import sys
from pathlib import Path
from typing import Any

from invaria import __version__
from invaria._cli_diagnostics import _cmd_doctor, _cmd_explain
from invaria.core.catalog import build_init_manifest_toml
from invaria.core.config import SuiteManifest
from invaria.core.models import GateReport, SuiteReport
from invaria.core.registry import list_gates
from invaria.core.runner import run_manifest, run_single_gate
from invaria.demo import run_demo_suite
from invaria.mcp.server import serve_stdio
from invaria.storage.ledger import SqliteAuditLedger, validate_tenant_id


def _render_quickstart_overview() -> str:
    lines = [
        f"Invaria v{__version__}: scientific, physical, geometric, optical, quantum, "
        "biomolecular, statistical, and safety verification.",
        "",
        "Quickstart Commands:",
        "  invaria demo                       Run the 22-gate passing baseline across 6 domains",
        "  invaria demo --mode showcase_failures  Catch 5 silent domain bugs where RMSE passes",
        "  invaria demo --mode coupled        Run closed-loop gate + rational SOS + PhysDeckTrace",
        "  invaria init                       Create a commented invaria.toml in this directory",
        "  invaria run invaria.toml           Execute a TOML suite manifest",
        "  invaria explain                    Browse plain-English guides for all 22 gates",
        "  invaria explain <gate>             Show parameters, Python snippet, and TOML config",
        "  invaria doctor                     Run an end-to-end self-diagnostic (< 250 ms)",
        "  invaria serve                      Start the local FastAPI web interface and REST API",
        "  invaria mcp                        Start the JSON-RPC 2.0 MCP server over stdio",
        "",
        "One-Line Python API:",
        '  python -c "import invaria; '
        "print(invaria.check('precision.float32_stagnation').verdict)\"",
        "",
        "Run 'invaria --help' or 'invaria <command> --help' for full options.",
    ]
    return "\n".join(lines) + "\n"


def _format_suite_output(report: SuiteReport, fmt: str) -> str:
    if fmt == "json":
        return json.dumps(report.model_dump(mode="json"), indent=2, sort_keys=True) + "\n"
    if fmt == "sarif":
        return json.dumps(report.to_sarif(), indent=2, sort_keys=True) + "\n"
    if fmt == "physdeck":
        return json.dumps(report.to_physdeck_trace(), indent=2, allow_nan=False) + "\n"
    return report.to_markdown()


def _format_gate_markdown(report: GateReport) -> str:
    lines = [
        f"# Invaria Gate Report: `{report.gate_name}`",
        "",
        f"- **Domain:** `{report.domain}`",
        f"- **Verdict:** `{report.verdict.value}`",
        f"- **Duration:** `{report.duration_ms:.2f} ms`",
        f"- **Summary:** {report.summary}",
    ]
    if report.metrics:
        lines.extend(["", "## Metrics", ""])
        for key, val in sorted(report.metrics.items()):
            lines.append(f"- `{key}`: `{val}`")
    if report.findings:
        lines.extend(["", "## Findings", ""])
        for f in report.findings:
            rem = f" Fix: {f.remediation}" if f.remediation else ""
            lines.append(f"- **[{f.severity.value.upper()}]** `{f.code}`: {f.message}{rem}")
    return "\n".join(lines) + "\n"


def _emit_output(text: str, output_path: str | None) -> None:
    if output_path is not None:
        target = Path(output_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text, encoding="utf-8", newline="\n")
    else:
        sys.stdout.write(text)
        sys.stdout.flush()


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="invaria",
        description=(
            "Invaria: scientific, physical, biomolecular, statistical, "
            "and agent/data safety verification engine."
        ),
    )
    parser.add_argument("--version", action="version", version=f"invaria {__version__}")
    subparsers = parser.add_subparsers(dest="command", required=True)

    p_init = subparsers.add_parser(
        "init",
        help="Generate a well-commented, ready-to-run invaria.toml manifest.",
    )
    p_init.add_argument(
        "--output",
        default="invaria.toml",
        help="Target TOML file path (default: invaria.toml).",
    )
    p_init.add_argument(
        "--preset",
        choices=("minimal", "full"),
        default="minimal",
        help="Manifest preset: minimal (6 gates across 6 domains) or full (all 22 gates).",
    )
    p_init.add_argument(
        "--force",
        action="store_true",
        help="Overwrite the output file if it already exists.",
    )

    p_explain = subparsers.add_parser(
        "explain",
        help="Explain one gate (parameters, Python & TOML snippets) or all 22 gates.",
    )
    p_explain.add_argument(
        "gate_name",
        nargs="?",
        default=None,
        help="Optional gate identifier or prefix/substring (e.g. float32_stagnation).",
    )
    p_explain.add_argument(
        "--format",
        choices=("markdown", "json"),
        default="markdown",
        help="Explanation output format.",
    )

    p_doctor = subparsers.add_parser(
        "doctor",
        help="Run a fast end-to-end self-diagnostic across all 22 gates, checkpoints, and WAL.",
    )
    p_doctor.add_argument(
        "--format",
        choices=("markdown", "json"),
        default="markdown",
        help="Diagnostic report output format.",
    )

    p_list = subparsers.add_parser("list-gates", help="List all registered verification gates.")
    p_list.add_argument(
        "--format",
        choices=("table", "json"),
        default="table",
        help="Output representation format.",
    )

    p_run = subparsers.add_parser("run", help="Execute a declarative TOML verification manifest.")
    p_run.add_argument("manifest", help="Path to invaria.toml suite manifest.")
    p_run.add_argument(
        "--format",
        choices=("markdown", "json", "sarif", "physdeck"),
        default="markdown",
        help="Report serialization format.",
    )
    p_run.add_argument("--output", default=None, help="Optional file path to write report.")
    p_run.add_argument(
        "--checkpoint",
        default=None,
        help="Optional JSONL checkpoint file for crash-safe resumption.",
    )
    p_run.add_argument(
        "--no-resume",
        action="store_true",
        help="Ignore any existing checkpoint records and re-execute all steps.",
    )
    p_run.add_argument(
        "--ledger",
        default=None,
        help="Optional SQLite ledger path to append tamper-evident run record.",
    )
    p_run.add_argument(
        "--tenant",
        default=None,
        help="Optional tenant identifier override (validated against ^[a-zA-Z0-9_-]{1,64}$).",
    )

    p_gate = subparsers.add_parser("gate", help="Execute a single verification gate directly.")
    p_gate.add_argument(
        "gate_name", help="Registered gate name (e.g. physics.thermal_conservation)."
    )
    p_gate.add_argument(
        "--params",
        default="{}",
        help="JSON object string of gate parameters.",
    )
    p_gate.add_argument(
        "--format",
        choices=("markdown", "json", "physdeck"),
        default="markdown",
        help="Gate report output format.",
    )

    p_demo = subparsers.add_parser("demo", help="Run built-in 6-domain demonstration suites.")
    p_demo.add_argument(
        "pos_mode",
        nargs="?",
        choices=("passing", "showcase_failures", "coupled"),
        default=None,
        help="Optional positional demo mode ('passing', 'showcase_failures', or 'coupled').",
    )
    p_demo.add_argument(
        "--mode",
        choices=("passing", "showcase_failures", "coupled"),
        default=None,
        help="Demo suite mode.",
    )
    p_demo.add_argument(
        "--format",
        choices=("markdown", "json", "sarif", "physdeck"),
        default="markdown",
        help="Report serialization format.",
    )
    p_demo.add_argument("--output", default=None, help="Optional file path to write report.")

    subparsers.add_parser("mcp", help="Start the JSON-RPC 2.0 MCP server over stdio.")

    p_serve = subparsers.add_parser("serve", help="Start the local FastAPI web server.")
    p_serve.add_argument("--host", default="127.0.0.1", help="Bind host address.")
    p_serve.add_argument("--port", type=int, default=8000, help="Bind TCP port.")
    p_serve.add_argument(
        "--ledger",
        default=None,
        help="Optional SQLite audit ledger file path.",
    )

    return parser


def _cmd_init(args: argparse.Namespace) -> int:
    output_arg = str(args.output)
    target = Path(output_arg)
    if target.exists() and not bool(args.force):
        raise FileExistsError(f"File '{output_arg}' already exists. Pass --force to overwrite it.")

    preset = str(args.preset)
    content = build_init_manifest_toml(preset)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(content, encoding="utf-8", newline="\n")

    gate_count = 6 if preset == "minimal" else 22
    lines = [
        f"Created '{output_arg}' ({preset} preset, {gate_count} gates across 6 domains).",
        f"Next step: invaria run {output_arg}",
    ]
    sys.stdout.write("\n".join(lines) + "\n")
    sys.stdout.flush()
    return 0


def _cmd_list_gates(fmt: str) -> int:
    gates = list_gates()
    if fmt == "json":
        payload = [
            {
                "name": g.name,
                "domain": g.domain,
                "description": g.description,
                "source_repos": list(g.source_repos),
            }
            for g in gates
        ]
        sys.stdout.write(json.dumps(payload, indent=2, sort_keys=True) + "\n")
        sys.stdout.flush()
        return 0

    lines = [
        "| Gate | Domain | Description | Source Repositories |",
        "| :--- | :--- | :--- | :--- |",
    ]
    for g in gates:
        repos = ", ".join(g.source_repos)
        lines.append(f"| `{g.name}` | `{g.domain}` | {g.description} | {repos} |")
    sys.stdout.write("\n".join(lines) + "\n")
    sys.stdout.flush()
    return 0


def _cmd_run(args: argparse.Namespace) -> int:
    manifest_path = Path(str(args.manifest))
    manifest, base_dir = SuiteManifest.from_toml_file(manifest_path)
    tenant_override = args.tenant
    effective_tenant = validate_tenant_id(
        str(tenant_override) if tenant_override is not None else manifest.tenant_id
    )
    if effective_tenant != manifest.tenant_id:
        manifest = manifest.model_copy(update={"tenant_id": effective_tenant})

    checkpoint_file = Path(str(args.checkpoint)) if args.checkpoint is not None else None
    report = run_manifest(
        manifest,
        base_dir=base_dir,
        checkpoint_file=checkpoint_file,
        resume=not bool(args.no_resume),
    )

    if args.ledger is not None:
        ledger = SqliteAuditLedger(Path(str(args.ledger)))
        ledger.append_run(report, tenant_id=effective_tenant)

    rendered = _format_suite_output(report, str(args.format))
    _emit_output(rendered, str(args.output) if args.output is not None else None)
    return 2 if report.verdict.is_blocking else 0


def _cmd_gate(args: argparse.Namespace) -> int:
    raw_params: Any = json.loads(str(args.params))
    if not isinstance(raw_params, dict):
        raise ValueError("--params must decode to a JSON object.")
    report = run_single_gate(str(args.gate_name), raw_params, Path.cwd())
    fmt = str(args.format)
    if fmt == "json":
        sys.stdout.write(
            json.dumps(report.model_dump(mode="json"), indent=2, sort_keys=True) + "\n"
        )
    elif fmt == "physdeck":
        sys.stdout.write(json.dumps(report.to_physdeck_trace(), indent=2, allow_nan=False) + "\n")
    else:
        sys.stdout.write(_format_gate_markdown(report))
    sys.stdout.flush()
    return 2 if report.verdict.is_blocking else 0


def _cmd_demo(args: argparse.Namespace) -> int:
    effective_mode = str(args.mode or args.pos_mode or "passing")
    report = run_demo_suite(effective_mode)
    rendered = _format_suite_output(report, str(args.format))
    _emit_output(rendered, str(args.output) if args.output is not None else None)
    return 2 if report.verdict.is_blocking else 0


def _cmd_serve(args: argparse.Namespace) -> int:
    try:
        uvicorn_mod = importlib.import_module("uvicorn")
        api_mod = importlib.import_module("invaria.api.app")
    except ModuleNotFoundError as exc:
        sys.stderr.write(
            "FastAPI/Uvicorn extras are required for `invaria serve`. "
            "Install with: pip install fastapi uvicorn\n"
        )
        raise SystemExit(1) from exc

    ledger_path = Path(str(args.ledger)) if args.ledger is not None else None
    fastapi_app = api_mod.create_app(ledger_path=ledger_path)
    uvicorn_mod.run(fastapi_app, host=str(args.host), port=int(args.port))
    return 0


def main(argv: list[str] | None = None) -> int:
    """CLI entry point returning 0 on PASS, 2 on blocking verification verdict, 1 on error."""
    effective_argv = sys.argv[1:] if argv is None else list(argv)
    if not effective_argv:
        sys.stdout.write(_render_quickstart_overview())
        sys.stdout.flush()
        return 0

    parser = _build_parser()
    args = parser.parse_args(effective_argv)
    cmd = str(args.command)

    try:
        if cmd == "init":
            return _cmd_init(args)
        if cmd == "explain":
            return _cmd_explain(args)
        if cmd == "doctor":
            return _cmd_doctor(args)
        if cmd == "list-gates":
            return _cmd_list_gates(str(args.format))
        if cmd == "run":
            return _cmd_run(args)
        if cmd == "gate":
            return _cmd_gate(args)
        if cmd == "demo":
            return _cmd_demo(args)
        if cmd == "mcp":
            return serve_stdio()
        if cmd == "serve":
            return _cmd_serve(args)
    except Exception as exc:
        sys.stderr.write(f"invaria error: {exc}\n")
        sys.stderr.flush()
        return 1

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
