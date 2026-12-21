# Copyright 2026 Zuhal Karadavut
# SPDX-License-Identifier: Apache-2.0
"""CLI `explain` and `doctor` diagnostic subcommands for Invaria."""

from __future__ import annotations

import argparse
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
    get_catalog_entry,
    serialize_gate_catalog_item,
)
from invaria.core.config import GateInvocationConfig, SuiteManifest
from invaria.core.models import Verdict
from invaria.core.registry import list_gates, resolve_gate
from invaria.core.runner import run_manifest, run_single_gate
from invaria.storage.ledger import SqliteAuditLedger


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
