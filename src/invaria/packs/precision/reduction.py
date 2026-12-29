# Copyright 2026 Zuhal Karadavut
# SPDX-License-Identifier: Apache-2.0
"""Float32/BFloat16 non-associative parallel reduction drift gate."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from invaria.core.array_io import as_f64_array
from invaria.core.models import Finding, GateReport, Severity, Verdict
from invaria.core.registry import register_gate
from invaria.packs.precision._common import _FP32_MAX, DOMAIN


def _round_to_bf16_f32(arr_f32: NDArray[np.float32]) -> NDArray[np.float32]:
    """Exact IEEE-754 round-to-nearest-even float32 -> bfloat16 -> float32 projection."""
    u32 = arr_f32.view(np.uint32)
    is_finite = np.isfinite(arr_f32)
    lsb = (u32 >> np.uint32(16)) & np.uint32(1)
    bias = np.uint32(0x7FFF) + lsb
    rounded = np.where(is_finite, (u32 + bias) & np.uint32(0xFFFF0000), u32).astype(np.uint32)
    return rounded.view(np.float32)


def _cast_scalar_prec(val: float | np.float32, use_bf16: bool) -> np.float32:
    f32 = np.float32(val)
    if not use_bf16:
        return f32
    arr = np.array([f32], dtype=np.float32)
    return np.float32(float(_round_to_bf16_f32(arr).item()))


def _add_prec(a: np.float32, b: np.float32, use_bf16: bool) -> np.float32:
    raw = np.float32(np.add(a, b, dtype=np.float32))
    return _cast_scalar_prec(raw, use_bf16)


def _sequential_sum_prec(vals_f32: NDArray[np.float32], use_bf16: bool) -> float:
    acc = np.float32(0.0)
    for item in vals_f32:
        acc = _add_prec(acc, item, use_bf16)
    return float(np.float64(acc))


def _pairwise_tree_sum_prec(vals_f32: NDArray[np.float32], use_bf16: bool) -> float:
    level = vals_f32.copy()
    while level.shape[0] > 1:
        n = int(level.shape[0])
        half = n // 2
        paired = np.add(level[: 2 * half : 2], level[1 : 2 * half : 2], dtype=np.float32)
        if use_bf16:
            paired = _round_to_bf16_f32(paired)
        if n % 2 == 1:
            tail = level[-1:]
            level = np.concatenate([paired, tail])
        else:
            level = paired
    return float(np.float64(level[0])) if level.shape[0] == 1 else 0.0


def _kahan_babuska_neumaier_sum_prec(vals_f32: NDArray[np.float32], use_bf16: bool) -> float:
    s = np.float32(0.0)
    c = np.float32(0.0)
    for x in vals_f32:
        t = _add_prec(s, x, use_bf16)
        if abs(float(s)) >= abs(float(x)):
            diff = _add_prec(s, np.float32(-t), use_bf16)
            err = _add_prec(diff, x, use_bf16)
        else:
            diff = _add_prec(x, np.float32(-t), use_bf16)
            err = _add_prec(diff, s, use_bf16)
        c = _add_prec(c, err, use_bf16)
        s = t
    return float(np.float64(_add_prec(s, c, use_bf16)))


@register_gate(
    name="precision.reduction_determinism",
    domain=DOMAIN,
    description=(
        "Audits float32 and bfloat16 non-associative reduction drift across sequential, "
        "reverse, pairwise binary-tree, and batch-permuted orders against Kahan-Babuska-Neumaier "
        "and float64 exact accumulation."
    ),
    source_repos=("NVIDIA/physicsnemo", "sciml-precision-audit"),
)
def check_reduction_determinism(params: dict[str, Any], _base_dir: Path) -> GateReport:
    """Detect non-associative float32/bfloat16 batch-order and tree-reduction drift."""
    gate_name = "precision.reduction_determinism"
    raw_values = params.get("values")
    dtype_name = str(params.get("dtype", "float32")).strip().lower()
    max_rel_drift = float(params.get("max_rel_drift", 1.0e-5))
    seed = int(params.get("seed", 0))

    if dtype_name not in ("float32", "bfloat16"):
        finding = Finding(
            code="REDUCTION_INVALID_INPUT",
            severity=Severity.ERROR,
            message=(
                f"Unsupported reduction dtype {dtype_name!r}; expected 'float32' or 'bfloat16'."
            ),
            subject="dtype",
            remediation="Specify dtype='float32' or dtype='bfloat16'.",
        )
        return GateReport(
            gate_name=gate_name,
            domain=DOMAIN,
            verdict=Verdict.FAIL,
            summary="Invalid precision dtype for reduction determinism check.",
            findings=(finding,),
        )

    if raw_values is None:
        arr64 = np.array([0.25, 0.5, 0.75, 1.0, -0.5, 0.125, 0.375, 0.5], dtype=np.float64)
    else:
        arr64 = as_f64_array(raw_values)

    if arr64.ndim == 0 or arr64.ndim > 2:
        finding = Finding(
            code="REDUCTION_INVALID_INPUT",
            severity=Severity.ERROR,
            message=f"values must be a 1D vector or 2D batch matrix, got shape {arr64.shape}.",
            subject="values",
            remediation="Pass a 1D summand vector or 2D (batch, terms) array.",
        )
        return GateReport(
            gate_name=gate_name,
            domain=DOMAIN,
            verdict=Verdict.FAIL,
            summary="Invalid tensor rank supplied to reduction determinism check.",
            findings=(finding,),
        )

    if arr64.size == 0:
        finding = Finding(
            code="REDUCTION_EMPTY_VALUES",
            severity=Severity.WARNING,
            message="Empty summand vector supplied to reduction determinism check.",
            subject="values",
            remediation="Provide a non-empty array of reduction summands.",
        )
        return GateReport(
            gate_name=gate_name,
            domain=DOMAIN,
            verdict=Verdict.INSUFFICIENT_POWER,
            summary="Cannot evaluate reduction order drift on an empty array.",
            metrics={"num_elements": 0, "dtype": dtype_name},
            findings=(finding,),
        )

    if (
        not math.isfinite(max_rel_drift)
        or max_rel_drift < 0.0
        or not np.all(np.isfinite(arr64))
        or float(np.max(np.abs(arr64))) > _FP32_MAX
    ):
        finding = Finding(
            code="REDUCTION_INVALID_INPUT",
            severity=Severity.ERROR,
            message="Summands and max_rel_drift must be finite and within IEEE-754 float32 range.",
            subject="values",
            remediation="Remove NaN/Inf summands and keep magnitudes <= 3.4028235e38.",
        )
        return GateReport(
            gate_name=gate_name,
            domain=DOMAIN,
            verdict=Verdict.FAIL,
            summary="Non-finite or overflowing values supplied to reduction determinism check.",
            findings=(finding,),
        )

    use_bf16 = dtype_name == "bfloat16"
    rows = arr64.reshape(1, -1) if arr64.ndim == 1 else arr64
    rng = np.random.default_rng(seed)

    worst_order_rel_spread = 0.0
    worst_max_rel_err = 0.0
    worst_kbn_rel_err = 0.0
    rep_seq_fwd = 0.0
    rep_seq_rev = 0.0
    rep_tree = 0.0
    rep_kbn = 0.0
    rep_ref64 = 0.0

    for row_idx in range(int(rows.shape[0])):
        row64: NDArray[np.float64] = np.asarray(rows[row_idx], dtype=np.float64)
        ref64 = math.fsum(float(v) for v in row64)
        abs_sum64 = math.fsum(abs(float(v)) for v in row64)
        denom = max(abs(ref64), 1.0e-12 * abs_sum64, 1.0e-30)

        row32: NDArray[np.float32] = np.asarray(row64, dtype=np.float32)
        if use_bf16:
            row32 = _round_to_bf16_f32(row32)

        seq_fwd = _sequential_sum_prec(row32, use_bf16)
        seq_rev = _sequential_sum_prec(row32[::-1], use_bf16)
        tree_sum = _pairwise_tree_sum_prec(row32, use_bf16)
        kbn_sum = _kahan_babuska_neumaier_sum_prec(row32, use_bf16)

        perm_idx = rng.permutation(int(row32.shape[0]))
        perm_sum = _sequential_sum_prec(row32[perm_idx], use_bf16)

        candidates = (seq_fwd, seq_rev, tree_sum, perm_sum)
        if any(not math.isfinite(c) for c in (*candidates, kbn_sum)):
            finding = Finding(
                code="REDUCTION_INVALID_INPUT",
                severity=Severity.ERROR,
                message=f"Intermediate {dtype_name} partial sum overflowed dynamic range.",
                subject="values",
                remediation="Rescale summands or accumulate partial reductions in float64.",
            )
            return GateReport(
                gate_name=gate_name,
                domain=DOMAIN,
                verdict=Verdict.FAIL,
                summary=f"Intermediate {dtype_name} reduction overflowed.",
                findings=(finding,),
            )

        spread = max(candidates) - min(candidates)
        rel_spread = spread / denom
        max_rel_err = max(abs(c - ref64) for c in candidates) / denom
        kbn_rel_err = abs(kbn_sum - ref64) / denom

        if row_idx == 0 or max(rel_spread, max_rel_err) > max(
            worst_order_rel_spread, worst_max_rel_err
        ):
            worst_order_rel_spread = rel_spread
            worst_max_rel_err = max_rel_err
            worst_kbn_rel_err = kbn_rel_err
            rep_seq_fwd = seq_fwd
            rep_seq_rev = seq_rev
            rep_tree = tree_sum
            rep_kbn = kbn_sum
            rep_ref64 = ref64

    metrics: dict[str, float | int | str | bool] = {
        "dtype": dtype_name,
        "num_elements": int(arr64.size),
        "fp64_reference_sum": round(rep_ref64, 10),
        "sequential_forward_sum": round(rep_seq_fwd, 10),
        "sequential_reverse_sum": round(rep_seq_rev, 10),
        "pairwise_tree_sum": round(rep_tree, 10),
        "kbn_compensated_sum": round(rep_kbn, 10),
        "order_rel_spread": round(worst_order_rel_spread, 10),
        "max_rel_error": round(worst_max_rel_err, 10),
        "kbn_rel_error": round(worst_kbn_rel_err, 10),
        "max_rel_drift": max_rel_drift,
    }

    worst_violation = max(worst_order_rel_spread, worst_max_rel_err)
    if worst_violation > max_rel_drift:
        finding = Finding(
            code="NON_ASSOCIATIVE_REDUCTION_DRIFT",
            severity=Severity.ERROR,
            message=(
                f"{dtype_name} reduction drifted across summation orders "
                f"(forward={rep_seq_fwd:.6g}, pairwise_tree={rep_tree:.6g}, "
                f"fp64_ref={rep_ref64:.6g}, max_rel_error={worst_max_rel_err:.4e}, "
                f"order_rel_spread={worst_order_rel_spread:.4e} > {max_rel_drift:.4e})."
            ),
            subject="reduction_order",
            measured=round(worst_violation, 10),
            threshold=max_rel_drift,
            remediation=(
                "Use fixed-topology pairwise tree reduction, Kahan-Babuska-Neumaier compensation, "
                "or float32/float64 widened accumulation buffers across batch permutations."
            ),
        )
        return GateReport(
            gate_name=gate_name,
            domain=DOMAIN,
            verdict=Verdict.FAIL,
            summary=(
                f"Non-associative {dtype_name} reduction drift: rel_err={worst_max_rel_err:.2e}, "
                f"order_spread={worst_order_rel_spread:.2e} (KBN={worst_kbn_rel_err:.2e})."
            ),
            metrics=metrics,
            findings=(finding,),
        )

    return GateReport(
        gate_name=gate_name,
        domain=DOMAIN,
        verdict=Verdict.PASS,
        summary=(
            f"{dtype_name} reduction deterministic within tolerance "
            f"(max_rel_error={worst_max_rel_err:.2e} <= {max_rel_drift:.2e})."
        ),
        metrics=metrics,
        findings=(),
    )
