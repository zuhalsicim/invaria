# Copyright 2026 Zuhal Karadavut
# SPDX-License-Identifier: Apache-2.0
"""Battery and component capacity knee-point degradation drift gate."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from invaria.core.models import Finding, GateReport, Severity, Verdict
from invaria.core.registry import register_gate
from invaria.packs.physics_sim._common import (
    DOMAIN,
    _coerce_1d_float_list,
    _ols_slope_intercept,
)


@register_gate(
    name="physics.degradation_window_drift",
    domain=DOMAIN,
    description=(
        "Compares whole-history vs recent-window linear EoL extrapolation to catch "
        "knee-point degradation acceleration and optimistic RUL overestimation."
    ),
    source_repos=("battery-fade-explorer",),
)
def check_degradation_window_drift(params: dict[str, Any], _base_dir: Path) -> GateReport:
    """Detects knee-point battery/component degradation drift between history and recent window."""
    gate_name = "physics.degradation_window_drift"
    raw_cycles = params.get("cycle_indices")
    raw_caps = params.get("capacities")

    cycles_list = (
        [float(idx) for idx in range(60)]
        if raw_cycles is None
        else _coerce_1d_float_list(raw_cycles, "cycle_indices")
    )
    caps_list = (
        [2.0 - 0.004 * c for c in cycles_list]
        if raw_caps is None
        else _coerce_1d_float_list(raw_caps, "capacities")
    )

    eol_threshold = float(params.get("eol_threshold", 1.4))
    recent_window = int(params.get("recent_window", 15))
    raw_true_eol = params.get("true_eol_cycle")
    true_eol_cycle = float(raw_true_eol) if raw_true_eol is not None else None
    max_eol_divergence_cycles = float(params.get("max_eol_divergence_cycles", 25.0))

    n_pts = len(cycles_list)
    if n_pts != len(caps_list):
        finding = Finding(
            code="DEGRADATION_INPUT_MISMATCH",
            severity=Severity.ERROR,
            message=(
                f"cycle_indices (len={n_pts}) and capacities (len={len(caps_list)}) "
                f"must have identical length."
            ),
            subject="capacities",
            remediation="Pass aligned cycle_indices and capacities arrays of equal length.",
        )
        return GateReport(
            gate_name=gate_name,
            domain=DOMAIN,
            verdict=Verdict.FAIL,
            summary="Mismatched cycle_indices and capacities lengths.",
            metrics={"cycles_len": n_pts, "capacities_len": len(caps_list)},
            findings=(finding,),
        )

    if (
        not math.isfinite(eol_threshold)
        or not math.isfinite(max_eol_divergence_cycles)
        or max_eol_divergence_cycles < 0.0
        or (true_eol_cycle is not None and not math.isfinite(true_eol_cycle))
        or any(not math.isfinite(v) for v in cycles_list)
        or any(not math.isfinite(v) for v in caps_list)
    ):
        finding = Finding(
            code="DEGRADATION_INVALID_PARAMETERS",
            severity=Severity.ERROR,
            message="cycle_indices, capacities, and EoL thresholds must be finite.",
            subject="capacities",
            remediation="Remove NaN/Inf entries and set max_eol_divergence_cycles >= 0.",
        )
        return GateReport(
            gate_name=gate_name,
            domain=DOMAIN,
            verdict=Verdict.FAIL,
            summary="Non-finite or negative threshold parameters in degradation audit.",
            metrics={"num_points": n_pts},
            findings=(finding,),
        )

    if n_pts < 3 or recent_window < 2:
        finding = Finding(
            code="DEGRADATION_INSUFFICIENT_SAMPLES",
            severity=Severity.WARNING,
            message=(
                f"Need at least 3 degradation samples and recent_window >= 2 "
                f"(got n={n_pts}, recent_window={recent_window})."
            ),
            subject="cycle_indices",
            remediation="Collect >= 3 capacity measurements and set recent_window >= 2.",
        )
        return GateReport(
            gate_name=gate_name,
            domain=DOMAIN,
            verdict=Verdict.INSUFFICIENT_POWER,
            summary="Insufficient samples to compare historical and recent degradation slopes.",
            metrics={"num_points": n_pts, "recent_window": recent_window},
            findings=(finding,),
        )

    cycles_arr: NDArray[np.float64] = np.asarray(cycles_list, dtype=np.float64)
    caps_arr: NDArray[np.float64] = np.asarray(caps_list, dtype=np.float64)
    if not bool(np.all(np.diff(cycles_arr) > 0.0)):
        finding = Finding(
            code="DEGRADATION_NONMONOTONIC_CYCLES",
            severity=Severity.ERROR,
            message=(
                "cycle_indices must be strictly monotonically increasing so trailing-window "
                "slicing fits the most recent observations."
            ),
            subject="cycle_indices",
            remediation="Sort observations chronologically and deduplicate cycle timestamps.",
        )
        return GateReport(
            gate_name=gate_name,
            domain=DOMAIN,
            verdict=Verdict.FAIL,
            summary="Non-monotonic or duplicate cycle_indices detected.",
            metrics={"num_points": n_pts},
            findings=(finding,),
        )
    win = min(recent_window, n_pts)

    full_slope, full_intercept = _ols_slope_intercept(cycles_arr, caps_arr)
    recent_slope, recent_intercept = _ols_slope_intercept(cycles_arr[-win:], caps_arr[-win:])

    full_degrading = full_slope < -1.0e-12
    recent_degrading = recent_slope < -1.0e-12

    if not full_degrading and recent_degrading:
        recent_eol = float((eol_threshold - recent_intercept) / recent_slope)
        finding = Finding(
            code="DEGRADATION_KNEE_DRIFT",
            severity=Severity.ERROR,
            message=(
                f"Whole-history trend appears non-degrading (slope={full_slope:.4e}), "
                f"masking sharp recent knee-point fade (recent_slope={recent_slope:.4e}, "
                f"recent EoL={recent_eol:.1f} cycles)."
            ),
            subject="capacities",
            measured=recent_slope,
            threshold=max_eol_divergence_cycles,
            remediation=(
                "Switch RUL forecasting from whole-history linear fit to piecewise knee-aware "
                "or recent-window state estimation."
            ),
        )
        return GateReport(
            gate_name=gate_name,
            domain=DOMAIN,
            verdict=Verdict.FAIL,
            summary=(
                f"Knee-point drift detected: non-degrading full-history slope masks "
                f"recent EoL at cycle {recent_eol:.1f}."
            ),
            metrics={
                "num_points": n_pts,
                "recent_window": win,
                "full_slope": full_slope,
                "recent_slope": recent_slope,
                "recent_pred_eol_cycle": recent_eol,
                "eol_threshold": eol_threshold,
            },
            findings=(finding,),
        )

    if not full_degrading and not recent_degrading:
        if true_eol_cycle is not None:
            finding = Finding(
                code="DEGRADATION_KNEE_DRIFT",
                severity=Severity.ERROR,
                message=(
                    f"Neither whole-history (slope={full_slope:.4e}) nor recent window "
                    f"(slope={recent_slope:.4e}) captures degradation toward true_eol_cycle="
                    f"{true_eol_cycle:.1f}."
                ),
                subject="capacities",
                remediation="Inspect sensor calibration or extend observation window.",
            )
            return GateReport(
                gate_name=gate_name,
                domain=DOMAIN,
                verdict=Verdict.FAIL,
                summary="Non-degrading slope failed to capture known true EoL cycle.",
                metrics={
                    "num_points": n_pts,
                    "recent_window": win,
                    "full_slope": full_slope,
                    "recent_slope": recent_slope,
                    "true_eol_cycle": true_eol_cycle,
                },
                findings=(finding,),
            )
        return GateReport(
            gate_name=gate_name,
            domain=DOMAIN,
            verdict=Verdict.PASS,
            summary="No capacity fade toward EoL threshold detected in full or recent window.",
            metrics={
                "num_points": n_pts,
                "recent_window": win,
                "full_slope": full_slope,
                "recent_slope": recent_slope,
                "eol_threshold": eol_threshold,
            },
            findings=(),
        )

    if full_degrading and not recent_degrading:
        full_eol = float((eol_threshold - full_intercept) / full_slope)
        return GateReport(
            gate_name=gate_name,
            domain=DOMAIN,
            verdict=Verdict.PASS,
            summary=(
                f"Recent window stabilized (recent_slope={recent_slope:.3e}; "
                f"full-history EoL={full_eol:.1f} cycles)."
            ),
            metrics={
                "num_points": n_pts,
                "recent_window": win,
                "full_slope": full_slope,
                "recent_slope": recent_slope,
                "full_pred_eol_cycle": full_eol,
                "eol_threshold": eol_threshold,
            },
            findings=(),
        )

    full_pred_eol = float((eol_threshold - full_intercept) / full_slope)
    recent_pred_eol = float((eol_threshold - recent_intercept) / recent_slope)
    eol_divergence = float(abs(full_pred_eol - recent_pred_eol))
    overestimate_cycles = float(full_pred_eol - recent_pred_eol)
    slope_accel_ratio = float(recent_slope / full_slope)

    metrics: dict[str, float | int | str | bool] = {
        "num_points": n_pts,
        "recent_window": win,
        "eol_threshold": eol_threshold,
        "full_slope": full_slope,
        "recent_slope": recent_slope,
        "slope_acceleration_ratio": slope_accel_ratio,
        "full_pred_eol_cycle": full_pred_eol,
        "recent_pred_eol_cycle": recent_pred_eol,
        "eol_divergence_cycles": eol_divergence,
        "full_overestimate_cycles": overestimate_cycles,
        "max_eol_divergence_cycles": max_eol_divergence_cycles,
    }

    true_eol_error = 0.0
    if true_eol_cycle is not None:
        true_eol_error = float(abs(full_pred_eol - true_eol_cycle))
        recent_true_error = float(abs(recent_pred_eol - true_eol_cycle))
        metrics["true_eol_cycle"] = true_eol_cycle
        metrics["full_vs_true_eol_error"] = true_eol_error
        metrics["recent_vs_true_eol_error"] = recent_true_error

    if eol_divergence > max_eol_divergence_cycles or (
        true_eol_cycle is not None and true_eol_error > max_eol_divergence_cycles
    ):
        measured_drift = max(eol_divergence, true_eol_error)
        true_clause = (
            f", true_eol={true_eol_cycle:.1f} cycles" if true_eol_cycle is not None else ""
        )
        finding = Finding(
            code="DEGRADATION_KNEE_DRIFT",
            severity=Severity.ERROR,
            message=(
                f"Whole-history linear EoL extrapolation ({full_pred_eol:.1f} cycles) "
                f"diverges from recent-{win}-point EoL ({recent_pred_eol:.1f} cycles"
                f"{true_clause}) by {measured_drift:.1f} cycles > "
                f"{max_eol_divergence_cycles:.1f} (slope acceleration {slope_accel_ratio:.2f}x)."
            ),
            subject="capacities",
            measured=round(measured_drift, 4),
            threshold=max_eol_divergence_cycles,
            remediation=(
                "Replace whole-history linear extrapolation with recent-window, "
                "changepoint/knee-aware, or exponential-plus-linear RUL estimation."
            ),
        )
        return GateReport(
            gate_name=gate_name,
            domain=DOMAIN,
            verdict=Verdict.FAIL,
            summary=(
                f"Degradation knee drift: full-history EoL {full_pred_eol:.1f} vs "
                f"recent-window EoL {recent_pred_eol:.1f} ({measured_drift:.1f} cycle drift)."
            ),
            metrics=metrics,
            findings=(finding,),
        )

    return GateReport(
        gate_name=gate_name,
        domain=DOMAIN,
        verdict=Verdict.PASS,
        summary=(
            f"Degradation trend consistent across history and recent window "
            f"(EoL divergence {eol_divergence:.1f} <= {max_eol_divergence_cycles:.1f} cycles)."
        ),
        metrics=metrics,
        findings=(),
    )
