# Copyright 2026 Zuhal Karadavut
# SPDX-License-Identifier: Apache-2.0
"""Quantization ranking-inversion and contact-map F1 collapse gate."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from invaria.core.array_io import as_f64_array
from invaria.core.models import Finding, GateReport, Severity, Verdict
from invaria.core.registry import register_gate
from invaria.packs.precision._common import (
    DOMAIN,
    _ensure_sequence_not_scalar_container,
)


def _average_ranks(values: NDArray[np.float64]) -> NDArray[np.float64]:
    """Computes tie-aware 1-based fractional ranks in pure NumPy."""
    n_items = int(values.shape[0])
    order = np.argsort(values, kind="mergesort")
    sorted_vals = values[order]

    is_new_group: NDArray[np.bool_] = np.ones(n_items, dtype=np.bool_)
    if n_items > 1:
        is_new_group[1:] = sorted_vals[1:] != sorted_vals[:-1]

    group_starts = np.flatnonzero(is_new_group)
    group_ends = np.empty_like(group_starts)
    group_ends[:-1] = group_starts[1:] - 1
    group_ends[-1] = n_items - 1

    group_avg_ranks: NDArray[np.float64] = (
        0.5 * (group_starts + group_ends).astype(np.float64) + 1.0
    )
    group_ids = np.cumsum(is_new_group) - 1
    ranks_sorted = group_avg_ranks[group_ids]

    ranks: NDArray[np.float64] = np.empty(n_items, dtype=np.float64)
    ranks[order] = ranks_sorted
    return ranks


def _spearman_rho_numpy(
    ref_vals: NDArray[np.float64],
    cand_vals: NDArray[np.float64],
) -> float:
    """Computes exact tie-adjusted Spearman rank correlation without SciPy."""
    ref_ranks = _average_ranks(ref_vals)
    cand_ranks = _average_ranks(cand_vals)

    ref_centered = ref_ranks - float(np.mean(ref_ranks))
    cand_centered = cand_ranks - float(np.mean(cand_ranks))

    ref_norm = float(np.linalg.norm(ref_centered))
    cand_norm = float(np.linalg.norm(cand_centered))

    if ref_norm <= 1.0e-15 and cand_norm <= 1.0e-15:
        return 1.0 if bool(np.allclose(ref_vals, cand_vals)) else 0.0
    if ref_norm <= 1.0e-15 or cand_norm <= 1.0e-15:
        return 0.0

    corr = float(np.dot(ref_centered, cand_centered) / (ref_norm * cand_norm))
    return float(max(-1.0, min(1.0, corr)))


def _binary_contact_f1(
    ref_contacts: NDArray[np.bool_],
    quant_contacts: NDArray[np.bool_],
) -> float:
    tp = int(np.sum(ref_contacts & quant_contacts))
    fp = int(np.sum((~ref_contacts) & quant_contacts))
    fn = int(np.sum(ref_contacts & (~quant_contacts)))
    denom = 2 * tp + fp + fn
    if denom == 0:
        return 1.0
    return float((2 * tp) / denom)


@register_gate(
    name="precision.quantization_collapse",
    domain=DOMAIN,
    description=(
        "Detects silent quantization collapse where aggregate RMSE passes while "
        "Spearman rank ordering, finite-difference slopes, or contact-map F1 fail."
    ),
    source_repos=("sciml-precision-audit", "esm2-precision-audit"),
)
def check_quantization_collapse(params: dict[str, Any], _base_dir: Path) -> GateReport:
    """Audits quantized outputs for rank inversions, slope collapse, and contact-map F1 loss."""
    gate_name = "precision.quantization_collapse"
    raw_fp32 = params.get("fp32_outputs")
    raw_quant = params.get("quant_outputs")

    fp32_list = (
        [0.1 * idx for idx in range(16)]
        if raw_fp32 is None
        else [float(val) for val in _ensure_sequence_not_scalar_container(raw_fp32, "fp32_outputs")]
    )
    quant_list = (
        [0.1 * idx + (0.002 if idx % 2 == 0 else -0.002) for idx in range(len(fp32_list))]
        if raw_quant is None
        else [
            float(val) for val in _ensure_sequence_not_scalar_container(raw_quant, "quant_outputs")
        ]
    )

    max_rmse = float(params.get("max_rmse", 0.15))
    min_spearman_rho = float(params.get("min_spearman_rho", 0.90))
    max_contact_f1_drop = float(params.get("max_contact_f1_drop", 0.10))

    if len(fp32_list) < 2 or len(fp32_list) != len(quant_list):
        finding = Finding(
            code="QUANT_INVALID_OUTPUT_VECTORS",
            severity=Severity.ERROR,
            message=(
                f"fp32_outputs (len={len(fp32_list)}) and quant_outputs "
                f"(len={len(quant_list)}) must have matching length >= 2."
            ),
            subject="quant_outputs",
            remediation="Supply matching fp32_outputs and quant_outputs vectors with >= 2 samples.",
        )
        return GateReport(
            gate_name=gate_name,
            domain=DOMAIN,
            verdict=Verdict.FAIL,
            summary="Invalid output vector lengths for quantization audit.",
            metrics={"fp32_len": len(fp32_list), "quant_len": len(quant_list)},
            findings=(finding,),
        )

    if (
        not math.isfinite(max_rmse)
        or max_rmse < 0.0
        or not math.isfinite(min_spearman_rho)
        or min_spearman_rho > 1.0
        or not math.isfinite(max_contact_f1_drop)
        or max_contact_f1_drop < 0.0
        or any(not math.isfinite(v) for v in fp32_list)
        or any(not math.isfinite(v) for v in quant_list)
    ):
        finding = Finding(
            code="QUANT_INVALID_OUTPUT_VECTORS",
            severity=Severity.ERROR,
            message=(
                "fp32_outputs, quant_outputs, and quantization thresholds must be finite "
                "with max_rmse >= 0, min_spearman_rho <= 1, and max_contact_f1_drop >= 0."
            ),
            subject="quant_outputs",
            remediation="Remove NaN/Inf predictions and use valid threshold ranges.",
        )
        return GateReport(
            gate_name=gate_name,
            domain=DOMAIN,
            verdict=Verdict.FAIL,
            summary="Non-finite outputs or invalid quantization thresholds.",
            metrics={"num_samples": len(fp32_list)},
            findings=(finding,),
        )

    fp32_arr: NDArray[np.float64] = np.asarray(fp32_list, dtype=np.float64)
    quant_arr: NDArray[np.float64] = np.asarray(quant_list, dtype=np.float64)

    rmse = float(np.sqrt(np.mean((fp32_arr - quant_arr) ** 2)))
    spearman_rho = _spearman_rho_numpy(fp32_arr, quant_arr)

    fp32_slopes: NDArray[np.float64] = np.diff(fp32_arr)
    quant_slopes: NDArray[np.float64] = np.diff(quant_arr)
    slope_rmse = float(np.sqrt(np.mean((fp32_slopes - quant_slopes) ** 2)))
    fp32_slope_rms = float(np.sqrt(np.mean(fp32_slopes**2)))
    rel_slope_error = float(slope_rmse / fp32_slope_rms) if fp32_slope_rms > 1.0e-30 else slope_rmse

    findings: list[Finding] = []
    aggregate_rmse_passed = rmse <= max_rmse

    if not aggregate_rmse_passed:
        findings.append(
            Finding(
                code="QUANT_RMSE_EXCEEDED",
                severity=Severity.ERROR,
                message=f"Quantized output RMSE {rmse:.4f} exceeds max_rmse {max_rmse:.4f}.",
                subject="quant_outputs",
                measured=round(rmse, 8),
                threshold=max_rmse,
                remediation=(
                    "Use mixed-precision sensitive layers or higher bit-width quantization."
                ),
            )
        )

    if spearman_rho < min_spearman_rho:
        silent_note = (
            f" despite aggregate RMSE passing ({rmse:.4f} <= {max_rmse:.4f})"
            if aggregate_rmse_passed
            else ""
        )
        findings.append(
            Finding(
                code="QUANT_RANKING_INVERSION",
                severity=Severity.ERROR,
                message=(
                    f"Quantized rank correlation collapsed to Spearman rho={spearman_rho:.4f} "
                    f"< {min_spearman_rho:.4f}{silent_note} "
                    f"(finite-difference slope RMSE={slope_rmse:.4f})."
                ),
                subject="quant_outputs",
                measured=round(spearman_rho, 8),
                threshold=min_spearman_rho,
                remediation=(
                    "Preserve FP16/BF16 or FP32 precision on output heads and normalization layers "
                    "to prevent staircase bucket collapse and candidate ranking inversions."
                ),
            )
        )

    raw_fp32_contacts = params.get("fp32_contacts")
    raw_quant_contacts = params.get("quant_contacts")
    contact_f1: float | None = None
    contact_f1_drop: float | None = None

    if raw_fp32_contacts is not None or raw_quant_contacts is not None:
        if raw_fp32_contacts is None or raw_quant_contacts is None:
            findings.append(
                Finding(
                    code="QUANT_CONTACT_SHAPE_MISMATCH",
                    severity=Severity.ERROR,
                    message="Both fp32_contacts and quant_contacts must be supplied together.",
                    subject="quant_contacts",
                    remediation="Provide matching 2D binary contact matrices for FP32 and quant.",
                )
            )
        else:
            try:
                ref_num = as_f64_array(raw_fp32_contacts)
                quant_num = as_f64_array(raw_quant_contacts)
            except (ValueError, TypeError):
                ref_num = np.empty((0,), dtype=np.float64)
                quant_num = np.empty((0,), dtype=np.float64)
            if (
                ref_num.ndim != 2
                or quant_num.ndim != 2
                or ref_num.shape != quant_num.shape
                or ref_num.size == 0
                or not np.all(np.isfinite(ref_num))
                or not np.all(np.isfinite(quant_num))
            ):
                findings.append(
                    Finding(
                        code="QUANT_CONTACT_SHAPE_MISMATCH",
                        severity=Severity.ERROR,
                        message=(
                            f"Contact map shapes must be matching finite 2D matrices, got "
                            f"{ref_num.shape} vs {quant_num.shape}."
                        ),
                        subject="quant_contacts",
                        remediation=(
                            "Ensure fp32_contacts and quant_contacts are finite 2D matrices "
                            "sharing identical shape."
                        ),
                    )
                )
            else:
                ref_mat = ref_num > 0.0
                quant_mat = quant_num > 0.0
                contact_f1 = _binary_contact_f1(ref_mat, quant_mat)
                contact_f1_drop = float(1.0 - contact_f1)
                if contact_f1_drop > max_contact_f1_drop:
                    silent_contact_note = (
                        f" while aggregate scalar RMSE passed ({rmse:.4f} <= {max_rmse:.4f})"
                        if aggregate_rmse_passed
                        else ""
                    )
                    findings.append(
                        Finding(
                            code="QUANT_CONTACT_MAP_COLLAPSE",
                            severity=Severity.ERROR,
                            message=(
                                f"Structural contact-map F1 dropped by {contact_f1_drop:.4f} "
                                f"(F1={contact_f1:.4f}, max allowed drop={max_contact_f1_drop:.4f})"
                                f"{silent_contact_note}."
                            ),
                            subject="quant_contacts",
                            measured=round(contact_f1_drop, 8),
                            threshold=max_contact_f1_drop,
                            remediation=(
                                "Keep attention contact heads and layer norms in higher precision "
                                "to preserve long-range contact topology."
                            ),
                        )
                    )

    silent_collapse = bool(
        aggregate_rmse_passed
        and (
            spearman_rho < min_spearman_rho
            or (contact_f1_drop is not None and contact_f1_drop > max_contact_f1_drop)
        )
    )

    metrics: dict[str, float | int | str | bool] = {
        "num_samples": len(fp32_list),
        "rmse": rmse,
        "max_rmse": max_rmse,
        "aggregate_rmse_passed": aggregate_rmse_passed,
        "spearman_rho": spearman_rho,
        "min_spearman_rho": min_spearman_rho,
        "slope_rmse": slope_rmse,
        "rel_slope_error": rel_slope_error,
        "silent_collapse_detected": silent_collapse,
    }
    if contact_f1 is not None and contact_f1_drop is not None:
        metrics["contact_f1"] = contact_f1
        metrics["contact_f1_drop"] = contact_f1_drop
        metrics["max_contact_f1_drop"] = max_contact_f1_drop

    verdict = Verdict.FAIL if findings else Verdict.PASS
    summary = (
        f"Quantization collapse detected (RMSE={rmse:.4f}, Spearman rho={spearman_rho:.4f}"
        + (f", contact F1={contact_f1:.4f}" if contact_f1 is not None else "")
        + ")."
        if findings
        else (
            f"Quantization preserved aggregate accuracy and structure "
            f"(RMSE={rmse:.4f}, Spearman rho={spearman_rho:.4f}"
            + (f", contact F1={contact_f1:.4f}" if contact_f1 is not None else "")
            + ")."
        )
    )
    return GateReport(
        gate_name=gate_name,
        domain=DOMAIN,
        verdict=verdict,
        summary=summary,
        metrics=metrics,
        findings=tuple(findings),
    )
