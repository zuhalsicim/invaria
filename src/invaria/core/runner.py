# Copyright 2026 Zuhal Karadavut
# SPDX-License-Identifier: Apache-2.0
"""Crash-resumable suite execution engine with O(1) fsynced JSONL checkpointing."""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import sys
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


def _canonical_gate_report_json(report_payload: dict[str, Any]) -> str:
    return json.dumps(report_payload, sort_keys=True, separators=(",", ":"))


def compute_checkpoint_sha256(checkpoint_key: str, canonical_report_json: str) -> str:
    """Computes `SHA256(checkpoint_key + canonical_report_json)` for JSONL record integrity."""
    material = checkpoint_key + canonical_report_json
    return hashlib.sha256(material.encode("utf-8")).hexdigest()


def load_checkpoints(checkpoint_file: Path) -> dict[str, GateReport]:
    """Loads verified gate checkpoints keyed by `step_id:fingerprint`, ignoring corrupt tails."""
    completed: dict[str, GateReport] = {}
    if not checkpoint_file.exists():
        return completed
    raw_text = checkpoint_file.read_bytes().decode("utf-8", errors="replace")
    for line in raw_text.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        try:
            record = json.loads(stripped)
        except json.JSONDecodeError:
            continue
        if not isinstance(record, dict):
            continue
        raw_key = record.get("checkpoint_key")
        raw_report = record.get("report")
        raw_sha = record.get("sha256")
        if (
            not isinstance(raw_key, str)
            or not raw_key
            or not isinstance(raw_report, dict)
            or not isinstance(raw_sha, str)
            or not raw_sha
        ):
            continue

        canonical_report = _canonical_gate_report_json(raw_report)
        expected_sha = compute_checkpoint_sha256(raw_key, canonical_report)
        if not hmac.compare_digest(raw_sha, expected_sha):
            continue

        try:
            report = GateReport.model_validate(raw_report)
        except Exception:
            continue
        completed[raw_key] = report.model_copy(update={"resumed_from_checkpoint": True})
    return completed


def _append_checkpoint_atomic(checkpoint_file: Path, key: str, report: GateReport) -> None:
    """Appends one SHA-256 checksummed JSONL checkpoint record in O(1) with flush + fsync."""
    checkpoint_file.parent.mkdir(parents=True, exist_ok=True)
    report_payload = report.model_dump(mode="json")
    canonical_report = _canonical_gate_report_json(report_payload)
    digest = compute_checkpoint_sha256(key, canonical_report)
    record = {
        "checkpoint_key": key,
        "report": report_payload,
        "sha256": digest,
    }
    encoded_line = (json.dumps(record, sort_keys=True, separators=(",", ":")) + "\n").encode(
        "utf-8"
    )
    with checkpoint_file.open("a+b") as fh:
        fh.seek(0, os.SEEK_END)
        if fh.tell() > 0:
            fh.seek(-1, os.SEEK_END)
            if fh.read(1) != b"\n":
                fh.seek(0, os.SEEK_END)
                fh.write(b"\n")
        fh.write(encoded_line)
        fh.flush()
        try:
            os.fsync(fh.fileno())
        except OSError:
            if sys.platform != "emscripten":
                raise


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
