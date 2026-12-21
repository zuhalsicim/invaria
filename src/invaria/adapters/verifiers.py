# Copyright 2026 Zuhal Karadavut
# SPDX-License-Identifier: Apache-2.0
"""Prime Intellect NaN-proof RL rewards, ARC-AGI-3 replay chain audit, and HF Trackio logger."""

from __future__ import annotations

import hashlib
import inspect
import json
import math
from collections.abc import Callable, Mapping, Sequence
from typing import Any

import numpy as np

from invaria.core.array_io import as_int64_array
from invaria.core.models import Finding, GateReport, Severity, SuiteReport, Verdict
from invaria.core.runner import run_single_gate

_ARC_GENESIS_HASH = "0" * 64


def _clamp_unit_finite(value: float, fallback: float) -> float:
    if not math.isfinite(value):
        return fallback
    return float(max(0.0, min(1.0, value)))


def make_finite_reward(
    gate_name: str,
    param_extractor: Callable[..., dict[str, Any]],
    *,
    hold_reward: float = 0.5,
    insufficient_power_reward: float = 0.25,
) -> Callable[..., float]:
    """Wrap an Invaria gate into a guaranteed-finite `[0.0, 1.0]` NaN-proof RL reward function."""
    safe_hold = _clamp_unit_finite(float(hold_reward), 0.5)
    safe_power = _clamp_unit_finite(float(insufficient_power_reward), 0.25)

    def _reward_fn(*args: Any, **kwargs: Any) -> float:
        try:
            params: Any = param_extractor(*args, **kwargs)
            if not isinstance(params, Mapping):
                return 0.0
            report = run_single_gate(gate_name, dict(params))
        except Exception:
            return 0.0

        if report.verdict == Verdict.PASS:
            raw = 1.0
        elif report.verdict == Verdict.HOLD:
            raw = safe_hold
        elif report.verdict == Verdict.INSUFFICIENT_POWER:
            raw = safe_power
        else:
            raw = 0.0
        return _clamp_unit_finite(raw, 0.0)

    return _reward_fn


def compute_arc_frame_hash(
    prev_hash: str,
    step: int,
    action: str,
    grid_rows: list[list[int]],
) -> str:
    """Compute canonical SHA-256 chain hash for an ARC-AGI-3 replay frame."""
    canonical_grid = json.dumps(grid_rows, separators=(",", ":"))
    material = f"{prev_hash}|{step}|{action}|{canonical_grid}"
    return hashlib.sha256(material.encode("utf-8")).hexdigest()


def audit_arc_replay(frames: Sequence[Mapping[str, Any]]) -> GateReport:
    """Audit ARC-AGI-3 replay logs for frame-0 inclusion, contiguous steps, and SHA-256 chain."""
    gate_name = "adapters.arc_replay_integrity"
    domain = "agent_data_safety"

    frame_list = list(frames)
    if not frame_list:
        finding = Finding(
            code="ARC_EMPTY_REPLAY",
            severity=Severity.ERROR,
            message="ARC replay log contains zero frames.",
            subject="frames",
            remediation="Record frame 0 (initial board state) and every subsequent action frame.",
        )
        return GateReport(
            gate_name=gate_name,
            domain=domain,
            verdict=Verdict.FAIL,
            summary="Empty ARC replay trajectory.",
            metrics={"num_frames": 0},
            findings=(finding,),
        )

    findings: list[Finding] = []
    prev_hash = _ARC_GENESIS_HASH
    chain_verified_frames = 0

    for idx, raw_frame in enumerate(frame_list):
        frame: Any = raw_frame
        if not isinstance(frame, Mapping):
            findings.append(
                Finding(
                    code="ARC_MALFORMED_FRAME",
                    severity=Severity.ERROR,
                    message=f"Frame {idx} must be a dict/mapping.",
                    subject=f"frames[{idx}]",
                    remediation="Serialize each replay frame as a JSON object.",
                )
            )
            continue

        raw_step = frame.get("step", frame.get("frame_index", frame.get("frame_id")))
        if isinstance(raw_step, bool) or not isinstance(raw_step, int):
            findings.append(
                Finding(
                    code="ARC_MISSING_STEP_INDEX",
                    severity=Severity.ERROR,
                    message=f"Frame {idx} is missing an integer 'step' or 'frame_index' field.",
                    subject=f"frames[{idx}].step",
                    remediation="Include 0-based contiguous integer step indices starting at 0.",
                )
            )
            step_val = -1
        else:
            step_val = int(raw_step)

        if idx == 0 and step_val != 0:
            findings.append(
                Finding(
                    code="ARC_MISSING_FRAME_ZERO",
                    severity=Severity.ERROR,
                    message=(
                        f"Replay trajectory starts at step={step_val} instead of step=0 "
                        f"(initial board state omitted)."
                    ),
                    subject="frames[0].step",
                    measured=step_val,
                    threshold=0,
                    remediation="Always emit initial board state as step=0 before action 1.",
                )
            )
        elif idx > 0 and step_val != idx:
            findings.append(
                Finding(
                    code="ARC_NONCONTIGUOUS_FRAME_SEQUENCE",
                    severity=Severity.ERROR,
                    message=(
                        f"Frame at position {idx} has non-contiguous step={step_val} "
                        f"(expected {idx})."
                    ),
                    subject=f"frames[{idx}].step",
                    measured=step_val,
                    threshold=idx,
                    remediation=(
                        "Log every intermediate step contiguously without gaps or duplicates."
                    ),
                )
            )

        raw_grid = frame.get("grid")
        try:
            grid_arr = as_int64_array(raw_grid) if raw_grid is not None else None
        except (ValueError, TypeError):
            grid_arr = None

        if (
            grid_arr is None
            or grid_arr.ndim != 2
            or grid_arr.shape[0] < 1
            or grid_arr.shape[1] < 1
            or grid_arr.shape[0] > 64
            or grid_arr.shape[1] > 64
            or bool(np.any(grid_arr < 0))
            or bool(np.any(grid_arr > 15))
        ):
            findings.append(
                Finding(
                    code="ARC_INVALID_GRID",
                    severity=Severity.ERROR,
                    message=(
                        f"Frame {idx} grid must be a 2D integer matrix (1..64 x 1..64) with "
                        f"palette values in [0, 15]."
                    ),
                    subject=f"frames[{idx}].grid",
                    remediation="Validate 2D integer ARC grid cells before recording replay frame.",
                )
            )
            continue

        action_str = str(frame.get("action", "INIT" if idx == 0 else "STEP"))
        grid_rows: list[list[int]] = [
            [int(cell) for cell in grid_arr[r_idx]] for r_idx in range(int(grid_arr.shape[0]))
        ]
        expected_hash = compute_arc_frame_hash(prev_hash, step_val, action_str, grid_rows)

        recorded_prev = frame.get("prev_hash")
        if recorded_prev is not None and str(recorded_prev) != prev_hash:
            findings.append(
                Finding(
                    code="ARC_HASH_CHAIN_BROKEN",
                    severity=Severity.ERROR,
                    message=(
                        f"Frame {idx} prev_hash mismatch: expected {prev_hash[:12]}..., "
                        f"got {str(recorded_prev)[:12]}..."
                    ),
                    subject=f"frames[{idx}].prev_hash",
                    remediation="Link each replay frame to the exact SHA-256 hash of frame t-1.",
                )
            )

        recorded_hash = frame.get("frame_hash", frame.get("entry_hash"))
        if recorded_hash is not None:
            if str(recorded_hash) != expected_hash:
                findings.append(
                    Finding(
                        code="ARC_HASH_CHAIN_BROKEN",
                        severity=Severity.ERROR,
                        message=(
                            f"Frame {idx} SHA-256 hash mismatch: expected {expected_hash[:12]}..., "
                            f"got {str(recorded_hash)[:12]}..."
                        ),
                        subject=f"frames[{idx}].frame_hash",
                        remediation=(
                            "Compute frame_hash = sha256(prev_hash|step|action|canonical_grid)."
                        ),
                    )
                )
            else:
                chain_verified_frames += 1

        prev_hash = expected_hash

    verdict = Verdict.FAIL if findings else Verdict.PASS
    return GateReport(
        gate_name=gate_name,
        domain=domain,
        verdict=verdict,
        summary=(
            f"ARC replay audit ({len(frame_list)} frame(s)): verdict={verdict.value}, "
            f"final_hash={prev_hash[:12]}."
        ),
        metrics={
            "num_frames": len(frame_list),
            "chain_verified_frames": chain_verified_frames,
            "final_chain_hash": prev_hash,
        },
        findings=tuple(findings),
    )


def _verdict_numeric_score(verdict: Verdict) -> float:
    if verdict == Verdict.PASS:
        return 1.0
    if verdict == Verdict.HOLD:
        return 0.5
    if verdict == Verdict.INSUFFICIENT_POWER:
        return 0.25
    return 0.0


def log_to_trackio(
    trackio_run: Any,
    step: int,
    report: GateReport | SuiteReport,
    *,
    prefix: str = "invaria",
) -> dict[str, float | int]:
    """Log sanitized finite numeric metrics from a GateReport or SuiteReport to Trackio."""
    log_fn = getattr(trackio_run, "log", None)
    if not callable(log_fn):
        raise TypeError("trackio_run must expose a callable `.log(metrics, step=...)` method.")

    clean_prefix = prefix.strip().rstrip("/") or "invaria"
    payload: dict[str, float | int] = {}

    if isinstance(report, GateReport):
        scope = f"{clean_prefix}/{report.gate_name}"
        payload[f"{scope}/verdict_score"] = _verdict_numeric_score(report.verdict)
        payload[f"{scope}/is_blocking"] = 1 if report.verdict.is_blocking else 0
        payload[f"{scope}/findings_count"] = len(report.findings)
        if math.isfinite(report.duration_ms):
            payload[f"{scope}/duration_ms"] = float(report.duration_ms)
        for key, val in report.metrics.items():
            if isinstance(val, bool):
                payload[f"{scope}/{key}"] = 1 if val else 0
            elif isinstance(val, int) or (isinstance(val, float) and math.isfinite(val)):
                payload[f"{scope}/{key}"] = val
    else:
        scope = f"{clean_prefix}/{report.suite_name}"
        payload[f"{scope}/verdict_score"] = _verdict_numeric_score(report.verdict)
        payload[f"{scope}/is_blocking"] = 1 if report.verdict.is_blocking else 0
        payload[f"{scope}/gate_count"] = len(report.gates)
        payload[f"{scope}/findings_count"] = sum(len(g.findings) for g in report.gates)
        if math.isfinite(report.total_duration_ms):
            payload[f"{scope}/total_duration_ms"] = float(report.total_duration_ms)

    accepts_step = True
    try:
        sig = inspect.signature(log_fn)
        has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
        accepts_step = "step" in sig.parameters or has_var_kw
    except (TypeError, ValueError):
        accepts_step = True

    if accepts_step:
        log_fn(payload, step=int(step))
    else:
        log_fn(payload)

    return payload
