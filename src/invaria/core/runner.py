"""Crash-resumable suite execution engine with atomic JSONL checkpointing."""

from __future__ import annotations

import hashlib
import json
import os
import time
import uuid
from pathlib import Path
from typing import Any

from invaria.core.config import GateInvocationConfig, SuiteManifest
from invaria.core.models import GateReport, SuiteReport
from invaria.core.registry import get_gate


def _step_fingerprint(step: GateInvocationConfig) -> str:
    payload = json.dumps(
        {"id": step.id, "gate": step.gate, "params": step.params},
        sort_keys=True,
        default=str,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def load_checkpoints(checkpoint_file: Path) -> dict[str, GateReport]:
    """Loads completed gate checkpoints keyed by `step_id:fingerprint`."""
    completed: dict[str, GateReport] = {}
    if not checkpoint_file.exists():
        return completed
    for line in checkpoint_file.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        record: dict[str, Any] = json.loads(stripped)
        key = str(record["checkpoint_key"])
        report = GateReport.model_validate(record["report"])
        completed[key] = report.model_copy(update={"resumed_from_checkpoint": True})
    return completed


def _append_checkpoint_atomic(checkpoint_file: Path, key: str, report: GateReport) -> None:
    checkpoint_file.parent.mkdir(parents=True, exist_ok=True)
    record = {
        "checkpoint_key": key,
        "report": report.model_dump(mode="json"),
    }
    line = json.dumps(record, sort_keys=True) + "\n"
    existing = checkpoint_file.read_text(encoding="utf-8") if checkpoint_file.exists() else ""
    tmp_path = checkpoint_file.with_suffix(f".tmp.{os.getpid()}")
    tmp_path.write_text(existing + line, encoding="utf-8", newline="\n")
    tmp_path.replace(checkpoint_file)


def run_single_gate(
    gate_name: str,
    params: dict[str, Any],
    base_dir: Path | None = None,
) -> GateReport:
    """Executes one registered gate and records wall-clock execution duration."""
    spec = get_gate(gate_name)
    resolved_dir = (base_dir or Path.cwd()).resolve()
    t0 = time.perf_counter()
    report = spec.handler(params, resolved_dir)
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)
    return report.model_copy(update={"duration_ms": elapsed_ms})


def run_manifest(
    manifest: SuiteManifest,
    *,
    base_dir: Path | None = None,
    checkpoint_file: Path | None = None,
    resume: bool = True,
    run_id: str | None = None,
    fail_after_steps: int | None = None,
) -> SuiteReport:
    """Executes a suite manifest with optional crash-safe checkpointing and deterministic resume."""
    resolved_dir = (base_dir or Path.cwd()).resolve()
    prior = load_checkpoints(checkpoint_file) if (checkpoint_file is not None and resume) else {}
    reports: list[GateReport] = []
    t_suite = time.perf_counter()
    fresh_executed = 0

    for step in manifest.steps:
        ckey = f"{step.id}:{_step_fingerprint(step)}"
        if ckey in prior:
            reports.append(prior[ckey])
            continue
        report = run_single_gate(step.gate, step.params, resolved_dir)
        if checkpoint_file is not None:
            _append_checkpoint_atomic(checkpoint_file, ckey, report)
        reports.append(report)
        fresh_executed += 1
        if fail_after_steps is not None and fresh_executed >= fail_after_steps:
            raise RuntimeError(
                f"Simulated worker crash after {fresh_executed} freshly executed gate(s)."
            )

    total_ms = round((time.perf_counter() - t_suite) * 1000.0, 3)
    return SuiteReport(
        suite_name=manifest.suite_name,
        tenant_id=manifest.tenant_id,
        run_id=run_id or f"run_{uuid.uuid4().hex[:12]}",
        verdict=SuiteReport.aggregate_verdict(reports),
        gates=tuple(reports),
        total_duration_ms=total_ms,
    )
