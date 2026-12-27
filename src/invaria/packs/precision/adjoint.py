# Copyright 2026 Zuhal Karadavut
# SPDX-License-Identifier: Apache-2.0
"""Differentiable solver adjoint-gradient precision and sign-flip horizon audits."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import numpy as np

from invaria.core.array_io import as_f64_array
from invaria.core.models import Finding, GateReport, Severity, Verdict
from invaria.packs.precision._common import DOMAIN


def _gradient_metrics(
    cand64: np.ndarray[Any, np.dtype[np.float64]],
    ref64: np.ndarray[Any, np.dtype[np.float64]],
    magnitude_floor_ratio: float,
) -> tuple[float, float, float, float, int]:
    """Compute (rel_l2_err, cosine_sim, sign_flip_frac, max_abs_err, active_coords)."""
    diff = cand64 - ref64
    ref_norm = float(np.linalg.norm(ref64))
    cand_norm = float(np.linalg.norm(cand64))
    max_abs_err = float(np.max(np.abs(diff))) if diff.size > 0 else 0.0

    if ref_norm == 0.0:
        rel_l2 = 0.0 if cand_norm == 0.0 else float("inf")
        cosine = 1.0 if cand_norm == 0.0 else 0.0
    else:
        rel_l2 = float(np.linalg.norm(diff)) / ref_norm
        if cand_norm == 0.0:
            cosine = 0.0
        else:
            cosine = float(np.dot(cand64.ravel(), ref64.ravel()) / (cand_norm * ref_norm))
            cosine = max(-1.0, min(1.0, cosine))

    peak = float(np.max(np.abs(ref64))) if ref64.size > 0 else 0.0
    floor = magnitude_floor_ratio * peak
    active = np.abs(ref64) > floor
    active_count = int(np.sum(active))
    if active_count == 0:
        sign_flip_frac = 0.0
    else:
        flips = np.sign(cand64[active]) != np.sign(ref64[active])
        sign_flip_frac = float(np.mean(flips))

    return rel_l2, cosine, sign_flip_frac, max_abs_err, active_count


def audit_adjoint_gradient(
    candidate_grad: Any,
    reference_grad: Any,
    *,
    max_rel_l2_err: float = 0.05,
    min_cosine_similarity: float = 0.98,
    max_sign_flip_frac: float = 0.05,
    magnitude_floor_ratio: float = 1.0e-6,
) -> GateReport:
    """Detect silent reverse-mode gradient corruption in reduced-precision solvers."""
    gate_name = "precision.adjoint_gradient"
    cand64 = as_f64_array(candidate_grad)
    ref64 = as_f64_array(reference_grad)

    if (
        cand64.size == 0
        or cand64.shape != ref64.shape
        or not math.isfinite(max_rel_l2_err)
        or max_rel_l2_err < 0.0
        or not math.isfinite(min_cosine_similarity)
        or not (-1.0 <= min_cosine_similarity <= 1.0)
        or not math.isfinite(max_sign_flip_frac)
        or not (0.0 <= max_sign_flip_frac <= 1.0)
        or not math.isfinite(magnitude_floor_ratio)
        or magnitude_floor_ratio < 0.0
    ):
        finding = Finding(
            code="ADJOINT_INVALID_INPUT",
            severity=Severity.ERROR,
            message="Expected non-empty matching-shape gradient arrays and valid thresholds.",
            subject="candidate_grad",
            remediation="Pass matching-shape candidate and reference gradient arrays.",
        )
        return GateReport(
            gate_name=gate_name,
            domain=DOMAIN,
            verdict=Verdict.FAIL,
            summary="Invalid inputs supplied to adjoint gradient precision audit.",
            findings=(finding,),
        )

    if not np.all(np.isfinite(cand64)) or not np.all(np.isfinite(ref64)):
        finding = Finding(
            code="ADJOINT_NON_FINITE",
            severity=Severity.ERROR,
            message="Non-finite (NaN or Inf) values encountered in adjoint gradient.",
            subject="candidate_grad",
            remediation=(
                "Inspect backward-pass scaling, loss-scale overflow, or time-step stability."
            ),
        )
        return GateReport(
            gate_name=gate_name,
            domain=DOMAIN,
            verdict=Verdict.FAIL,
            summary="Adjoint gradient contains NaN or Inf entries.",
            metrics={"all_finite": False, "num_coords": int(cand64.size)},
            findings=(finding,),
        )

    rel_l2, cosine, sign_flip_frac, max_abs_err, active_count = _gradient_metrics(
        cand64, ref64, magnitude_floor_ratio
    )

    metrics: dict[str, float | int | str | bool] = {
        "num_coords": int(cand64.size),
        "active_coords": active_count,
        "all_finite": True,
        "rel_l2_err": round(rel_l2, 9) if math.isfinite(rel_l2) else "inf",
        "cosine_similarity": round(cosine, 6),
        "sign_flip_frac": round(sign_flip_frac, 6),
        "max_abs_err": round(max_abs_err, 9),
    }

    findings: list[Finding] = []
    if sign_flip_frac > max_sign_flip_frac:
        findings.append(
            Finding(
                code="ADJOINT_SIGN_FLIP_COLLAPSE",
                severity=Severity.ERROR,
                message=(
                    f"Adjoint gradient flipped sign on {sign_flip_frac * 100.0:.1f}% of active "
                    f"coordinates (limit {max_sign_flip_frac * 100.0:.1f}%)."
                ),
                subject="candidate_grad",
                measured=round(sign_flip_frac, 6),
                threshold=max_sign_flip_frac,
                remediation=(
                    "Keep unrolled physics state and reverse-mode adjoint tape in IEEE float32 "
                    "or float64 rather than bfloat16/float16."
                ),
            )
        )
    if cosine < min_cosine_similarity:
        findings.append(
            Finding(
                code="ADJOINT_COSINE_DRIFT",
                severity=Severity.ERROR,
                message=(
                    f"Adjoint gradient cosine similarity fell to {cosine:.4f} "
                    f"(minimum {min_cosine_similarity:.4f})."
                ),
                subject="candidate_grad",
                measured=round(cosine, 6),
                threshold=min_cosine_similarity,
                remediation=(
                    "Promote adjoint accumulation to IEEE float32/float64 or shorten unrolls."
                ),
            )
        )
    if rel_l2 > max_rel_l2_err:
        findings.append(
            Finding(
                code="ADJOINT_REL_L2_EXCEEDED",
                severity=Severity.ERROR,
                message=(
                    f"Adjoint relative L2 error reached {rel_l2:.4g} "
                    f"(limit {max_rel_l2_err:.4g})."
                ),
                subject="candidate_grad",
                measured=round(rel_l2, 6) if math.isfinite(rel_l2) else 1.0e30,
                threshold=max_rel_l2_err,
                remediation=(
                    "Avoid low-mantissa dtypes across multi-step differentiable unrolls."
                ),
            )
        )

    if findings:
        return GateReport(
            gate_name=gate_name,
            domain=DOMAIN,
            verdict=Verdict.FAIL,
            summary=(
                f"Adjoint precision audit failed: rel_l2={rel_l2:.4g}, "
                f"cosine={cosine:.4f}, sign_flips={sign_flip_frac * 100.0:.1f}%."
            ),
            metrics=metrics,
            findings=tuple(findings),
        )

    return GateReport(
        gate_name=gate_name,
        domain=DOMAIN,
        verdict=Verdict.PASS,
        summary=(
            f"Adjoint gradient preserved (rel_l2={rel_l2:.3e}, "
            f"cosine={cosine:.6f}, sign_flips={sign_flip_frac * 100.0:.1f}%)."
        ),
        metrics=metrics,
    )


def audit_adjoint_horizon_curve(
    horizons: Sequence[tuple[int, Any, Any]],
    *,
    max_rel_l2_err: float = 0.05,
    min_cosine_similarity: float = 0.98,
    max_sign_flip_frac: float = 0.05,
    magnitude_floor_ratio: float = 1.0e-6,
) -> GateReport:
    """Locate the first unroll horizon T where reduced-precision adjoints lose fidelity."""
    gate_name = "precision.adjoint_horizon_curve"
    if not horizons:
        finding = Finding(
            code="ADJOINT_EMPTY_HORIZON",
            severity=Severity.ERROR,
            message="Expected at least one (steps, candidate_grad, reference_grad) tuple.",
            subject="horizons",
            remediation="Provide one or more ordered unroll horizons to audit.",
        )
        return GateReport(
            gate_name=gate_name,
            domain=DOMAIN,
            verdict=Verdict.FAIL,
            summary="No horizons provided to adjoint horizon audit.",
            findings=(finding,),
        )

    ordered = sorted(horizons, key=lambda item: int(item[0]))
    first_failing_horizon: int | None = None
    max_safe_horizon: int = 0
    worst_rel_l2 = 0.0
    worst_sign_flip = 0.0
    min_cosine = 1.0
    failing_findings: list[Finding] = []

    for steps, cand, ref in ordered:
        step_i = int(steps)
        rep = audit_adjoint_gradient(
            cand,
            ref,
            max_rel_l2_err=max_rel_l2_err,
            min_cosine_similarity=min_cosine_similarity,
            max_sign_flip_frac=max_sign_flip_frac,
            magnitude_floor_ratio=magnitude_floor_ratio,
        )
        if rep.verdict is Verdict.PASS:
            if first_failing_horizon is None:
                max_safe_horizon = step_i
        else:
            if first_failing_horizon is None:
                first_failing_horizon = step_i
                failing_findings.extend(rep.findings)
        raw_rel = rep.metrics.get("rel_l2_err", 0.0)
        if isinstance(raw_rel, (int, float)):
            worst_rel_l2 = max(worst_rel_l2, float(raw_rel))
        elif raw_rel == "inf":
            worst_rel_l2 = float("inf")
        raw_flip = rep.metrics.get("sign_flip_frac", 0.0)
        if isinstance(raw_flip, (int, float)):
            worst_sign_flip = max(worst_sign_flip, float(raw_flip))
        raw_cos = rep.metrics.get("cosine_similarity", 1.0)
        if isinstance(raw_cos, (int, float)):
            min_cosine = min(min_cosine, float(raw_cos))

    metrics: dict[str, float | int | str | bool] = {
        "num_horizons": len(ordered),
        "max_tested_horizon": int(ordered[-1][0]),
        "max_safe_horizon": max_safe_horizon,
        "first_failing_horizon": first_failing_horizon if first_failing_horizon is not None else -1,
        "worst_rel_l2_err": round(worst_rel_l2, 6) if math.isfinite(worst_rel_l2) else "inf",
        "min_cosine_similarity": round(min_cosine, 6),
        "worst_sign_flip_frac": round(worst_sign_flip, 6),
    }

    if first_failing_horizon is not None:
        return GateReport(
            gate_name=gate_name,
            domain=DOMAIN,
            verdict=Verdict.FAIL,
            summary=(
                f"Adjoint horizon broke at T={first_failing_horizon} "
                f"(worst sign flips {worst_sign_flip * 100.0:.1f}%, min cosine {min_cosine:.4f})."
            ),
            metrics=metrics,
            findings=tuple(failing_findings),
        )

    return GateReport(
        gate_name=gate_name,
        domain=DOMAIN,
        verdict=Verdict.PASS,
        summary=(
            f"All {len(ordered)} unroll horizons up to T={ordered[-1][0]} "
            "preserved adjoint fidelity."
        ),
        metrics=metrics,
    )


__all__ = [
    "audit_adjoint_gradient",
    "audit_adjoint_horizon_curve",
]
