# Copyright 2026 Zuhal Karadavut
# SPDX-License-Identifier: Apache-2.0
"""SASH zk-inference-prover BF16/FP32 ULP witness parity and Freivalds soundness audit."""

from __future__ import annotations

import math
from fractions import Fraction
from typing import Any

import numpy as np
from numpy.typing import NDArray

from invaria.core.array_io import as_f64_array
from invaria.core.models import Finding, GateReport, Severity, Verdict
from invaria.packs.precision import _round_to_bf16_f32

# BF16 has 7 mantissa bits vs FP32's 23 mantissa bits -> 1 BF16 ULP == 2^16 FP32 ULPs.
_BF16_TO_FP32_ULP_SCALE = 65536.0
_BF16_MIN_SUBNORMAL = float(2.0**-133)


def _compute_bf16_ulp_spacing(ref64: NDArray[np.float64]) -> NDArray[np.float64]:
    ref32 = ref64.astype(np.float32)
    ref_bf16 = _round_to_bf16_f32(ref32)
    fp32_ulp = np.abs(np.spacing(ref_bf16)).astype(np.float64)
    return np.maximum(_BF16_MIN_SUBNORMAL, fp32_ulp * _BF16_TO_FP32_ULP_SCALE)


def audit_prover_witness(
    ref_acts: Any,
    device_acts: Any,
    *,
    freivalds_samples: int = 64,
    max_bf16_ulp: float = 2.0,
    max_reduction_rel_err: float = 1.0e-2,
    min_freivalds_samples: int = 32,
    matmul_triple: tuple[Any, Any, Any] | None = None,
    matmul_atol: float = 1.0e-3,
    seed: int = 0,
) -> GateReport:
    """Audit prover witness activations for BF16/FP32 ULP parity and Freivalds 2^-k soundness."""
    gate_name = "adapters.fp_prover_witness"
    domain = "precision"

    if (
        isinstance(freivalds_samples, bool)
        or not isinstance(freivalds_samples, int)
        or freivalds_samples < 1
    ):
        finding = Finding(
            code="WITNESS_INVALID_FREIVALDS_COUNT",
            severity=Severity.ERROR,
            message=f"freivalds_samples ({freivalds_samples!r}) must be a positive integer >= 1.",
            subject="freivalds_samples",
            remediation="Set freivalds_samples >= 32 (default 64 gives 2^-64 soundness bound).",
        )
        return GateReport(
            gate_name=gate_name,
            domain=domain,
            verdict=Verdict.FAIL,
            summary="Invalid Freivalds random challenge sample count.",
            findings=(finding,),
        )

    ref_arr = as_f64_array(ref_acts)
    dev_arr = as_f64_array(device_acts)

    if (
        ref_arr.shape != dev_arr.shape
        or ref_arr.size == 0
        or not np.all(np.isfinite(ref_arr))
        or not np.all(np.isfinite(dev_arr))
    ):
        finding = Finding(
            code="WITNESS_SHAPE_OR_FINITENESS_MISMATCH",
            severity=Severity.ERROR,
            message=(
                f"Reference ({ref_arr.shape}) and device witness ({dev_arr.shape}) activations "
                f"must be matching finite non-empty tensors."
            ),
            subject="device_acts",
            remediation="Ensure device witness exports finite tensors matching reference shapes.",
        )
        return GateReport(
            gate_name=gate_name,
            domain=domain,
            verdict=Verdict.FAIL,
            summary="Mismatched or non-finite reference vs device witness tensors.",
            findings=(finding,),
        )

    abs_diff = np.abs(dev_arr - ref_arr)
    bf16_spacing = _compute_bf16_ulp_spacing(ref_arr)
    fp32_spacing = np.maximum(
        1.0e-45, np.abs(np.spacing(ref_arr.astype(np.float32))).astype(np.float64)
    )

    max_obs_bf16_ulp = float(np.max(abs_diff / bf16_spacing))
    max_obs_fp32_ulp = float(np.max(abs_diff / fp32_spacing))

    ref_sum = math.fsum(float(v) for v in ref_arr.ravel())
    dev_sum = math.fsum(float(v) for v in dev_arr.ravel())
    abs_sum = math.fsum(abs(float(v)) for v in ref_arr.ravel())
    red_denom = max(abs(ref_sum), 1.0e-12 * abs_sum, 1.0e-30)
    reduction_rel_err = abs(dev_sum - ref_sum) / red_denom

    soundness_exact = Fraction(1, 1 << freivalds_samples)
    soundness_float = float(soundness_exact)

    findings: list[Finding] = []
    has_fail = False
    has_insufficient_power = False

    if max_obs_bf16_ulp > max_bf16_ulp:
        has_fail = True
        findings.append(
            Finding(
                code="WITNESS_BF16_ULP_DRIFT",
                severity=Severity.ERROR,
                message=(
                    f"Device witness exceeded BF16 ULP tolerance: max={max_obs_bf16_ulp:.4f} ULPs "
                    f"> {max_bf16_ulp:.4f} ULPs (FP32 ULPs={max_obs_fp32_ulp:.2e})."
                ),
                subject="device_acts",
                measured=round(max_obs_bf16_ulp, 6),
                threshold=max_bf16_ulp,
                remediation=(
                    "Align fused MMA accumulation order and BF16 round-to-nearest-even ties."
                ),
            )
        )

    if reduction_rel_err > max_reduction_rel_err:
        has_fail = True
        findings.append(
            Finding(
                code="WITNESS_REDUCTION_PARITY_BREACH",
                severity=Severity.ERROR,
                message=(
                    f"Witness tensor reduction sum drifted by {reduction_rel_err:.4e} > "
                    f"{max_reduction_rel_err:.4e} (ref={ref_sum:.6g}, device={dev_sum:.6g})."
                ),
                subject="reduction_sum",
                measured=round(reduction_rel_err, 8),
                threshold=max_reduction_rel_err,
                remediation="Commit per-tile FP32 reduction tree transcripts in the witness trace.",
            )
        )

    freivalds_max_err = 0.0
    if matmul_triple is not None:
        a_mat = as_f64_array(matmul_triple[0])
        b_mat = as_f64_array(matmul_triple[1])
        c_mat = as_f64_array(matmul_triple[2])
        if (
            a_mat.ndim != 2
            or b_mat.ndim != 2
            or c_mat.ndim != 2
            or a_mat.shape[1] != b_mat.shape[0]
            or c_mat.shape != (a_mat.shape[0], b_mat.shape[1])
        ):
            has_fail = True
            findings.append(
                Finding(
                    code="WITNESS_FREIVALDS_SHAPE_MISMATCH",
                    severity=Severity.ERROR,
                    message="matmul_triple (A, B, C) dimensions are incompatible for A @ B == C.",
                    subject="matmul_triple",
                    remediation="Pass 2D matrices (A: m x p, B: p x n, C: m x n).",
                )
            )
        else:
            rng = np.random.default_rng(seed)
            # Binary {0, 1}^n Freivalds challenges guarantee <= 2^-k false-accept probability
            challenges = rng.integers(0, 2, size=(b_mat.shape[1], freivalds_samples)).astype(
                np.float64
            )
            lhs_proj = a_mat @ (b_mat @ challenges)
            rhs_proj = c_mat @ challenges
            freivalds_max_err = float(np.max(np.abs(lhs_proj - rhs_proj)))
            if freivalds_max_err > matmul_atol:
                has_fail = True
                findings.append(
                    Finding(
                        code="WITNESS_FREIVALDS_REJECTED",
                        severity=Severity.ERROR,
                        message=(
                            f"Freivalds randomized matmul check rejected witness: "
                            f"max |A(Br) - Cr| = {freivalds_max_err:.4e} > {matmul_atol:.4e}."
                        ),
                        subject="matmul_triple",
                        measured=round(freivalds_max_err, 8),
                        threshold=matmul_atol,
                        remediation=(
                            "Recompute tampered or overflowing GEMM tile in prover witness."
                        ),
                    )
                )

    if freivalds_samples < min_freivalds_samples:
        has_insufficient_power = True
        findings.append(
            Finding(
                code="WITNESS_INSUFFICIENT_FREIVALDS_SOUNDNESS",
                severity=Severity.WARNING,
                message=(
                    f"Freivalds challenge count k={freivalds_samples} < {min_freivalds_samples} "
                    f"(false-accept bound 2^-{freivalds_samples} = {soundness_float:.3e})."
                ),
                subject="freivalds_samples",
                measured=freivalds_samples,
                threshold=min_freivalds_samples,
                remediation=(
                    f"Use at least k >= {min_freivalds_samples} independent Freivalds vectors."
                ),
            )
        )

    verdict = (
        Verdict.FAIL
        if has_fail
        else Verdict.INSUFFICIENT_POWER
        if has_insufficient_power
        else Verdict.PASS
    )
    return GateReport(
        gate_name=gate_name,
        domain=domain,
        verdict=verdict,
        summary=(
            f"Witness parity: max_bf16_ulp={max_obs_bf16_ulp:.3f}, "
            f"reduction_rel_err={reduction_rel_err:.2e}, Freivalds_bound=2^-{freivalds_samples}."
        ),
        metrics={
            "num_elements": int(ref_arr.size),
            "max_observed_bf16_ulp": round(max_obs_bf16_ulp, 6),
            "max_observed_fp32_ulp": round(max_obs_fp32_ulp, 6),
            "reduction_rel_error": round(reduction_rel_err, 10),
            "freivalds_samples": freivalds_samples,
            "freivalds_soundness_bits": freivalds_samples,
            "freivalds_error_bound_exact": f"1/{1 << freivalds_samples}",
            "freivalds_error_bound": soundness_float,
            "freivalds_matmul_max_error": round(freivalds_max_err, 10),
        },
        findings=tuple(findings),
    )
