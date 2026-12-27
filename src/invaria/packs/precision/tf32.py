# Copyright 2026 Zuhal Karadavut
# SPDX-License-Identifier: Apache-2.0
"""IEEE-754 TF32 10-bit mantissa truncation audits (sheared lattice and batch-size cliffs)."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from numpy.typing import NDArray

from invaria.core.array_io import as_f64_array
from invaria.core.models import Finding, GateReport, Severity, Verdict
from invaria.packs.precision._common import _FP32_MAX, DOMAIN


def round_to_tf32_f32(arr_f32: NDArray[np.float32]) -> NDArray[np.float32]:
    """Exact IEEE-754 round-to-nearest-even float32 -> TF32 (10-bit mantissa) -> float32."""
    u32 = np.ascontiguousarray(arr_f32, dtype=np.float32).view(np.uint32)
    is_finite = np.isfinite(arr_f32)
    # TF32 keeps 1 sign + 8 exponent + 10 mantissa bits, clearing the lower 13 bits.
    lsb = (u32 >> np.uint32(13)) & np.uint32(1)
    bias = np.uint32(0x0FFF) + lsb
    rounded = np.where(is_finite, (u32 + bias) & np.uint32(0xFFFFE000), u32).astype(np.uint32)
    return rounded.view(np.float32)


def tf32_matmul(
    left: NDArray[np.float64] | Any,
    right: NDArray[np.float64] | Any,
) -> NDArray[np.float32]:
    """Simulate Ampere/Hopper/Blackwell TF32 GEMM (TF32 inputs, float32 accumulation)."""
    a_tf32 = round_to_tf32_f32(np.asarray(left, dtype=np.float32))
    b_tf32 = round_to_tf32_f32(np.asarray(right, dtype=np.float32))
    return np.asarray(a_tf32 @ b_tf32, dtype=np.float32)


def elementwise_shifts_to_cartesian_f32(
    unit_shifts: NDArray[np.float64] | Any,
    cell: NDArray[np.float64] | Any,
) -> NDArray[np.float32]:
    """IEEE float32 elementwise lattice shift contraction avoiding TF32 matmul truncation."""
    shifts32 = np.asarray(unit_shifts, dtype=np.float32)
    cell32 = np.asarray(cell, dtype=np.float32)
    return np.asarray(
        shifts32[:, 0:1] * cell32[0:1, :]
        + shifts32[:, 1:2] * cell32[1:2, :]
        + shifts32[:, 2:3] * cell32[2:3, :],
        dtype=np.float32,
    )


def audit_sheared_lattice_tf32(
    unit_shifts: Any,
    cell: Any,
    *,
    max_error_angstrom: float = 1.0e-3,
) -> GateReport:
    """Detect periodic-cell shift-to-Cartesian TF32 truncation cliffs (orb-models#185 pattern)."""
    gate_name = "precision.tf32_sheared_lattice"
    shifts64 = as_f64_array(unit_shifts)
    cell64 = as_f64_array(cell)

    if (
        shifts64.ndim != 2
        or shifts64.shape[1] != 3
        or shifts64.shape[0] == 0
        or cell64.shape != (3, 3)
        or not math.isfinite(max_error_angstrom)
        or max_error_angstrom < 0.0
        or not np.all(np.isfinite(shifts64))
        or not np.all(np.isfinite(cell64))
        or float(np.max(np.abs(shifts64))) > _FP32_MAX
        or float(np.max(np.abs(cell64))) > _FP32_MAX
    ):
        finding = Finding(
            code="TF32_INVALID_LATTICE_INPUT",
            severity=Severity.ERROR,
            message=(
                "Expected finite (N, 3) unit_shifts and (3, 3) cell matrix within float32 range."
            ),
            subject="cell",
            remediation="Provide finite non-empty (N, 3) shifts and a (3, 3) lattice matrix.",
        )
        return GateReport(
            gate_name=gate_name,
            domain=DOMAIN,
            verdict=Verdict.FAIL,
            summary="Invalid lattice inputs supplied to TF32 sheared-cell audit.",
            findings=(finding,),
        )

    exact64 = shifts64 @ cell64
    tf32_out = tf32_matmul(shifts64, cell64).astype(np.float64)
    elem32_out = elementwise_shifts_to_cartesian_f32(shifts64, cell64).astype(np.float64)

    tf32_max_err = float(np.max(np.abs(tf32_out - exact64)))
    elem32_max_err = float(np.max(np.abs(elem32_out - exact64)))
    amplification = tf32_max_err / max(elem32_max_err, 1.0e-12)

    metrics: dict[str, float | int | str | bool] = {
        "num_edges": int(shifts64.shape[0]),
        "tf32_max_abs_err": round(tf32_max_err, 9),
        "elementwise_f32_max_abs_err": round(elem32_max_err, 9),
        "tf32_over_ieee_ratio": round(amplification, 2),
        "max_error_threshold": max_error_angstrom,
    }

    if tf32_max_err > max_error_angstrom:
        finding = Finding(
            code="TF32_SHEARED_CELL_CLIFF",
            severity=Severity.ERROR,
            message=(
                f"TF32 matmul lattice shift error reached {tf32_max_err:.6g} A "
                f"({amplification:.1f}x worse than IEEE float32 "
                f"elementwise {elem32_max_err:.3e} A)."
            ),
            subject="unit_shifts @ cell",
            measured=round(tf32_max_err, 9),
            threshold=max_error_angstrom,
            remediation=(
                "Replace unit_shifts.mm(cell) with explicit 3-component elementwise multiplication "
                "or enforce float32-highest precision on periodic shift contractions."
            ),
        )
        return GateReport(
            gate_name=gate_name,
            domain=DOMAIN,
            verdict=Verdict.FAIL,
            summary=(
                f"TF32 sheared-cell cliff detected: {tf32_max_err:.6g} A exceeds "
                f"{max_error_angstrom:.3e} A threshold."
            ),
            metrics=metrics,
            findings=(finding,),
        )

    return GateReport(
        gate_name=gate_name,
        domain=DOMAIN,
        verdict=Verdict.PASS,
        summary=f"TF32 lattice shift error ({tf32_max_err:.3e} A) stays within tolerance.",
        metrics=metrics,
    )


def audit_batch_size_tf32_cliff(
    weights: Any,
    inputs: Any,
    *,
    max_cliff_ratio: float = 50.0,
) -> GateReport:
    """Audit batch=1 IEEE GEMV vs batch>=2 TF32 Tensor Core error amplification."""
    gate_name = "precision.tf32_batch_cliff"
    w64 = as_f64_array(weights)
    x64 = as_f64_array(inputs)

    if (
        w64.ndim != 2
        or x64.ndim != 2
        or x64.shape[0] < 2
        or x64.shape[1] != w64.shape[0]
        or not math.isfinite(max_cliff_ratio)
        or max_cliff_ratio <= 0.0
        or not np.all(np.isfinite(w64))
        or not np.all(np.isfinite(x64))
    ):
        finding = Finding(
            code="TF32_INVALID_BATCH_INPUT",
            severity=Severity.ERROR,
            message=(
                "Expected finite 2D inputs (B>=2, K) and weights (K, N) "
                "with positive max_cliff_ratio."
            ),
            subject="inputs",
            remediation="Provide finite 2D batch inputs with at least 2 rows matching weights.",
        )
        return GateReport(
            gate_name=gate_name,
            domain=DOMAIN,
            verdict=Verdict.FAIL,
            summary="Invalid matrix dimensions supplied to TF32 batch-cliff audit.",
            findings=(finding,),
        )

    ref_row0 = (x64[0:1] @ w64)[0]
    gemv_b1 = (x64[0:1].astype(np.float32) @ w64.astype(np.float32))[0].astype(np.float64)
    tf32_b2 = tf32_matmul(x64, w64)[0].astype(np.float64)

    err_b1 = float(np.max(np.abs(gemv_b1 - ref_row0)))
    err_b2 = float(np.max(np.abs(tf32_b2 - ref_row0)))
    b2_vs_b1 = float(np.max(np.abs(tf32_b2 - gemv_b1)))
    ratio = err_b2 / max(err_b1, 1.0e-12)
    divergent_lanes = int(np.sum(tf32_b2 != gemv_b1))

    metrics: dict[str, float | int | str | bool] = {
        "batch_size": int(x64.shape[0]),
        "output_dim": int(w64.shape[1]),
        "b1_ieee_max_abs_err": round(err_b1, 9),
        "b2_tf32_max_abs_err": round(err_b2, 9),
        "b2_vs_b1_max_abs_diff": round(b2_vs_b1, 9),
        "cliff_ratio": round(ratio, 2),
        "divergent_lanes": divergent_lanes,
    }

    if ratio > max_cliff_ratio:
        finding = Finding(
            code="TF32_BATCH_DISPATCH_CLIFF",
            severity=Severity.ERROR,
            message=(
                f"Batch=1->Batch={x64.shape[0]} TF32 transition amplified error {ratio:.1f}x "
                f"({err_b1:.3e} -> {err_b2:.3e}) across {divergent_lanes}/{w64.shape[1]} lanes."
            ),
            subject="batch_matmul",
            measured=round(ratio, 2),
            threshold=max_cliff_ratio,
            remediation=(
                "Pin torch.set_float32_matmul_precision('highest') or use float64 for "
                "batch-size-invariant physics residuals."
            ),
        )
        return GateReport(
            gate_name=gate_name,
            domain=DOMAIN,
            verdict=Verdict.FAIL,
            summary=f"TF32 batch dispatch cliff ({ratio:.1f}x) exceeds {max_cliff_ratio:.1f}x cap.",
            metrics=metrics,
            findings=(finding,),
        )

    return GateReport(
        gate_name=gate_name,
        domain=DOMAIN,
        verdict=Verdict.PASS,
        summary=f"TF32 batch transition ratio ({ratio:.1f}x) stays within {max_cliff_ratio:.1f}x.",
        metrics=metrics,
    )


__all__ = [
    "audit_batch_size_tf32_cliff",
    "audit_sheared_lattice_tf32",
    "elementwise_shifts_to_cartesian_f32",
    "round_to_tf32_f32",
    "tf32_matmul",
]
