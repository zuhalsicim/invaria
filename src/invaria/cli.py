"""Unified command-line interface for Invaria verification suites, gates, MCP, and API."""

from __future__ import annotations

import argparse
import importlib
import importlib.util
import json
import sqlite3
import sys
import tempfile
import time
from contextlib import closing, suppress
from pathlib import Path
from typing import Any

from invaria import __version__
from invaria.core.catalog import (
    DOMAIN_LABELS,
    DOMAIN_ORDER,
    build_init_manifest_toml,
    get_catalog_entry,
    serialize_gate_catalog_item,
)
from invaria.core.config import GateInvocationConfig, SuiteManifest
from invaria.core.models import GateReport, SuiteReport, Verdict
from invaria.core.registry import list_gates, resolve_gate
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


def _render_single_gate_explanation_markdown(item: dict[str, Any]) -> str:
    lines = [
        f"# Gate: `{item['name']}` ({item['plain_title']})",
        "",
        f"- **Domain Pack:** {item['domain_label']} (`{item['domain']}`)",
        f"- **Invariant Checked:** {item['description']}",
        f"- **Source Repositories:** {', '.join(item['source_repos'])}",
        "",
        "## Why Standard Tests Miss This",
        "",
        str(item["plain_why"]),
        "",
        "## Key Parameters",
        "",
    ]
    for param in item["key_params"]:
        lines.append(f"- `{param['name']}` (`{param['type_and_default']}`): {param['description']}")
    lines.extend(
        [
            "",
            "## Python Quickstart",
            "",
            "```python",
            str(item["python_snippet"]),
            "```",
            "",
            "## Declarative Manifest Snippet (`invaria.toml`)",
            "",
            "```toml",
            str(item["toml_snippet"]),
            "```",
        ]
    )
    return "\n".join(lines) + "\n"


def _render_all_gates_explanation_markdown(items: list[dict[str, Any]]) -> str:
    lines = [
        "# Invaria Gate Guide (6 Domain Packs, 22 Gates)",
        "",
        "Invaria checks numerical, physical, geometric, optical, quantum, biomolecular, "
        "statistical, and agent invariants that pass aggregate RMSE or top-line accuracy checks "
        "when broken.",
    ]
    by_domain: dict[str, list[dict[str, Any]]] = {dom: [] for dom in DOMAIN_ORDER}
    for item in items:
        by_domain.setdefault(str(item["domain"]), []).append(item)

    for dom in DOMAIN_ORDER:
        dom_items = by_domain.get(dom, [])
        if not dom_items:
            continue
        label = DOMAIN_LABELS.get(dom, dom)
        lines.extend(["", f"## {label} (`{dom}`)", ""])
        for item in dom_items:
            lines.append(f"- **`{item['name']}`** ({item['plain_title']}): {item['plain_why']}")

    lines.extend(
        [
            "",
            "Run `invaria explain <gate_name>` for parameter defaults, Python `invaria.check(...)` "
            "code, and `invaria.toml` snippets.",
        ]
    )
    return "\n".join(lines) + "\n"


def _cmd_explain(args: argparse.Namespace) -> int:
    fmt = str(args.format)
    raw_query = args.gate_name
    if raw_query is None:
        all_items = [serialize_gate_catalog_item(spec) for spec in list_gates()]
        if fmt == "json":
            sys.stdout.write(json.dumps(all_items, indent=2, sort_keys=True) + "\n")
        else:
            sys.stdout.write(_render_all_gates_explanation_markdown(all_items))
        sys.stdout.flush()
        return 0

    try:
        spec = resolve_gate(str(raw_query))
    except KeyError as exc:
        msg = exc.args[0] if exc.args else str(exc)
        raise ValueError(msg) from exc

    item = serialize_gate_catalog_item(spec)
    if fmt == "json":
        sys.stdout.write(json.dumps(item, indent=2, sort_keys=True) + "\n")
    else:
        sys.stdout.write(_render_single_gate_explanation_markdown(item))
    sys.stdout.flush()
    return 0


def _cmd_doctor(args: argparse.Namespace) -> int:
    t0 = time.perf_counter()
    specs = list_gates()
    gate_checks: list[dict[str, Any]] = []
    all_gates_ok = True

    for spec in specs:
        entry = get_catalog_entry(spec.name)
        pass_rep = run_single_gate(spec.name, entry.passing_example)
        fail_rep = run_single_gate(spec.name, entry.failing_example)
        ok = (
            pass_rep.verdict == Verdict.PASS
            and len(pass_rep.findings) == 0
            and fail_rep.verdict.is_blocking
            and len(fail_rep.findings) >= 1
        )
        if not ok:
            all_gates_ok = False
        gate_checks.append(
            {
                "gate": spec.name,
                "passing_verdict": pass_rep.verdict.value,
                "failing_verdict": fail_rep.verdict.value,
                "ok": ok,
            }
        )

    checkpoint_ok = False
    ledger_ok = False
    with tempfile.TemporaryDirectory(prefix="invaria_doctor_") as tmp_str:
        tmp_dir = Path(tmp_str)
        ckpt_path = tmp_dir / "doctor.ckpt.jsonl"
        doc_manifest = SuiteManifest(
            suite_name="doctor-self-check",
            tenant_id="doctor_tenant",
            steps=(
                GateInvocationConfig(
                    id="step_1",
                    gate="precision.float32_stagnation",
                    params=get_catalog_entry("precision.float32_stagnation").passing_example,
                ),
                GateInvocationConfig(
                    id="step_2",
                    gate="stats.paired_release_gate",
                    params=get_catalog_entry("stats.paired_release_gate").passing_example,
                ),
            ),
        )
        with suppress(RuntimeError):
            run_manifest(doc_manifest, checkpoint_file=ckpt_path, fail_after_steps=1)
        # Simulate an unterminated power-loss tail write before resuming
        with ckpt_path.open("ab") as fh:
            fh.write(b'{"checkpoint_key":"truncated_power_loss_tail')

        resumed = run_manifest(doc_manifest, checkpoint_file=ckpt_path, resume=True)
        checkpoint_ok = (
            resumed.verdict == Verdict.PASS
            and len(resumed.gates) == 2
            and resumed.gates[0].resumed_from_checkpoint is True
            and resumed.gates[1].resumed_from_checkpoint is False
        )

        db_path = tmp_dir / "doctor_ledger.sqlite3"
        ledger = SqliteAuditLedger(db_path)
        ledger.append_run(resumed, tenant_id="doctor_tenant")
        chain_valid_before = ledger.verify_chain("doctor_tenant")
        isolated_other = ledger.get_run("other_tenant", resumed.run_id) is None

        with closing(sqlite3.connect(str(db_path))) as conn:
            conn.execute(
                "UPDATE invaria_runs SET verdict = 'FAIL' WHERE tenant_id = 'doctor_tenant'"
            )
            conn.commit()
        tamper_detected = ledger.verify_chain("doctor_tenant") is False
        ledger_ok = chain_valid_before and isolated_other and tamper_detected

    extras = {
        pkg: importlib.util.find_spec(pkg) is not None for pkg in ("fastapi", "uvicorn", "psycopg")
    }
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    overall_ok = all_gates_ok and checkpoint_ok and ledger_ok and len(specs) == 22

    payload: dict[str, Any] = {
        "status": "ok" if overall_ok else "failed",
        "version": __version__,
        "duration_ms": elapsed_ms,
        "gates_verified": len(specs),
        "all_gates_ok": all_gates_ok,
        "checkpoint_recovery_ok": checkpoint_ok,
        "sqlite_wal_hash_chain_ok": ledger_ok,
        "optional_extras": extras,
        "gate_checks": gate_checks,
    }

    if str(args.format) == "json":
        sys.stdout.write(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    else:
        extras_text = ", ".join(
            f"{pkg}={'installed' if present else 'not installed'}"
            for pkg, present in sorted(extras.items())
        )
        lines = [
            f"# Invaria Doctor Self-Diagnostic (v{__version__})",
            "",
            f"- **Overall Status:** `{'OK' if overall_ok else 'FAILED'}`",
            f"- **Total Duration:** `{elapsed_ms:.2f} ms`",
            f"- **Gates Verified (Passing + Failing Fixtures):** `{len(specs)}/22` "
            f"(`{'PASS' if all_gates_ok else 'FAIL'}`)",
            f"- **Crash-Atomic O(1) Checkpoint Recovery:** `{'PASS' if checkpoint_ok else 'FAIL'}`",
            f"- **SQLite WAL SHA-256 Hash-Chain & Tamper Detection:** "
            f"`{'PASS' if ledger_ok else 'FAIL'}`",
            f"- **Optional Extras:** {extras_text}",
        ]
        sys.stdout.write("\n".join(lines) + "\n")
    sys.stdout.flush()
    return 0 if overall_ok else 1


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
            "Install with: pip install 'invaria[api]'\n"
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
