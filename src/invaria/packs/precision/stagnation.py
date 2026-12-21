# Copyright 2026 Zuhal Karadavut
# SPDX-License-Identifier: Apache-2.0
"""Float32 sub-half-ULP update stagnation gate."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np

from invaria.core.models import Finding, GateReport, Severity, Verdict
from invaria.core.registry import register_gate
from invaria.packs.precision._common import (
    _FP32_MAX,
    DOMAIN,
    _ensure_sequence_not_scalar_container,
)


def _default_micro_updates() -> list[float]:
    return [float(5.0e-6 + 4.5e-5 * (idx / 63.0)) for idx in range(64)]


@register_gate(
    name="precision.float32_stagnation",
    domain=DOMAIN,
    description=(
        "Audits IEEE-754 float32 state accumulation on large physical baselines "
        "against float64 ground truth and shifted-origin delta storage."
    ),
    source_repos=("mixed-precision-stencils", "Scientia-finita/physics"),
)
def check_float32_stagnation(params: dict[str, Any], _base_dir: Path) -> GateReport:
    """Checks whether small state updates stagnate when accumulated on a float32 baseline."""
    gate_name = "precision.float32_stagnation"
    base_offset = float(params.get("base_offset", 288.15))
    raw_updates = params.get("updates")
    updates_list = (
        _default_micro_updates()
        if raw_updates is None
        else [float(val) for val in _ensure_sequence_not_scalar_container(raw_updates, "updates")]
    )
    max_drop_fraction = float(params.get("max_drop_fraction", 0.05))
    max_rel_error = float(params.get("max_rel_error", 0.05))
    suggest_shifted_origin = bool(params.get("suggest_shifted_origin", True))

    if (
        not math.isfinite(base_offset)
        or abs(base_offset) > _FP32_MAX
        or not math.isfinite(max_drop_fraction)
        or max_drop_fraction < 0.0
        or not math.isfinite(max_rel_error)
        or max_rel_error < 0.0
        or any(not math.isfinite(val) or abs(val) > _FP32_MAX for val in updates_list)
    ):
        finding = Finding(
            code="PRECISION_NONFINITE_OR_OVERFLOW",
            severity=Severity.ERROR,
            message=(
                "base_offset, thresholds, and updates must be finite and within IEEE-754 "
                "float32 dynamic range."
            ),
            subject="updates",
            remediation="Supply finite base_offset and updates within +/-3.4028235e38.",
        )
        return GateReport(
            gate_name=gate_name,
            domain=DOMAIN,
            verdict=Verdict.FAIL,
            summary="Non-finite or float32-overflowing inputs supplied to stagnation check.",
            metrics={"total_steps": len(updates_list)},
            findings=(finding,),
        )

    if not updates_list:
        finding = Finding(
            code="PRECISION_EMPTY_UPDATES",
            severity=Severity.WARNING,
            message="No state updates were supplied to audit float32 accumulation.",
            subject="updates",
            remediation="Provide a non-empty sequence of representative stencil state updates.",
        )
        return GateReport(
            gate_name=gate_name,
            domain=DOMAIN,
            verdict=Verdict.INSUFFICIENT_POWER,
            summary="Cannot evaluate float32 stagnation on an empty update sequence.",
            metrics={"total_steps": 0, "base_offset": base_offset},
            findings=(finding,),
        )

    init32 = np.float32(base_offset)
    state32 = init32
    delta32 = np.float32(0.0)
    du64_terms: list[float] = []
    abs64_terms: list[float] = []
    nonzero_steps = 0
    dropped_steps = 0

    for raw_du in updates_list:
        du64 = float(raw_du)
        du32 = np.float32(du64)
        du64_terms.append(du64)
        abs64_terms.append(abs(du64))

        next_state32 = np.float32(np.add(state32, du32, dtype=np.float32))
        if du64 != 0.0:
            nonzero_steps += 1
            if next_state32 == state32:
                dropped_steps += 1
        state32 = next_state32
        delta32 = np.float32(np.add(delta32, du32, dtype=np.float32))

    delta64 = math.fsum(du64_terms)
    abs_sum64 = math.fsum(abs64_terms)

    if not (np.isfinite(state32) and np.isfinite(delta32)):
        finding = Finding(
            code="PRECISION_NONFINITE_OR_OVERFLOW",
            severity=Severity.ERROR,
            message="Float32 state or shifted-origin accumulator overflowed to infinity.",
            subject="state_accumulator",
            remediation="Rescale physical units or accumulate in IEEE-754 float64.",
        )
        return GateReport(
            gate_name=gate_name,
            domain=DOMAIN,
            verdict=Verdict.FAIL,
            summary="Float32 accumulation overflowed IEEE-754 float32 range.",
            metrics={"total_steps": len(updates_list), "nonzero_steps": nonzero_steps},
            findings=(finding,),
        )

    fp32_accumulated_delta = float(np.float64(state32) - np.float64(init32))
    shifted_accumulated_delta = float(np.float64(delta32))
    dropped_fraction = float(dropped_steps / nonzero_steps) if nonzero_steps > 0 else 0.0

    net_floor = max(1.0e-30, 1.0e-12 * abs_sum64)
    denom = abs(delta64) if abs(delta64) > net_floor else max(abs_sum64, 1.0e-30)
    fp32_rel_error = float(abs(fp32_accumulated_delta - delta64) / denom)
    shifted_fp32_rel_error = float(abs(shifted_accumulated_delta - delta64) / denom)
    ulp_at_base = abs(float(np.spacing(init32)))

    metrics: dict[str, float | int | str | bool] = {
        "base_offset": base_offset,
        "ulp_at_base": ulp_at_base,
        "total_steps": len(updates_list),
        "nonzero_steps": nonzero_steps,
        "dropped_steps": dropped_steps,
        "dropped_fraction": dropped_fraction,
        "fp64_total_delta": delta64,
        "fp32_total_delta": fp32_accumulated_delta,
        "shifted_fp32_total_delta": shifted_accumulated_delta,
        "fp32_rel_error": fp32_rel_error,
        "shifted_fp32_rel_error": shifted_fp32_rel_error,
        "suggest_shifted_origin": suggest_shifted_origin,
    }

    if dropped_fraction > max_drop_fraction or fp32_rel_error > max_rel_error:
        remediation = (
            f"Store perturbation delta (T - {base_offset:g}) in float32 "
            f"(reducing relative error from {fp32_rel_error:.4e} to "
            f"{shifted_fp32_rel_error:.4e}) or accumulate state updates in float64."
            if suggest_shifted_origin
            else "Accumulate state updates in float64 or use compensated Kahan summation."
        )
        measured_val = dropped_fraction if dropped_fraction > max_drop_fraction else fp32_rel_error
        threshold_val = max_drop_fraction if dropped_fraction > max_drop_fraction else max_rel_error
        finding = Finding(
            code="FLOAT32_UPDATE_STAGNATION",
            severity=Severity.ERROR,
            message=(
                f"Float32 state accumulation at baseline {base_offset:g} (ULP={ulp_at_base:.3e}) "
                f"dropped {dropped_steps}/{nonzero_steps} updates "
                f"(dropped_fraction={dropped_fraction:.4f}, fp32_rel_error={fp32_rel_error:.4e}, "
                f"shifted_fp32_rel_error={shifted_fp32_rel_error:.4e})."
            ),
            subject="state_accumulator",
            measured=round(measured_val, 8),
            threshold=threshold_val,
            remediation=remediation,
        )
        return GateReport(
            gate_name=gate_name,
            domain=DOMAIN,
            verdict=Verdict.FAIL,
            summary=(
                f"Float32 stagnation detected: {dropped_fraction:.1%} updates dropped, "
                f"rel error {fp32_rel_error:.2%} (shifted-origin: {shifted_fp32_rel_error:.2e})."
            ),
            metrics=metrics,
            findings=(finding,),
        )

    return GateReport(
        gate_name=gate_name,
        domain=DOMAIN,
        verdict=Verdict.PASS,
        summary=(
            f"Float32 accumulation preserved updates (dropped {dropped_fraction:.2%}, "
            f"relative error {fp32_rel_error:.2e})."
        ),
        metrics=metrics,
        findings=(),
    )
