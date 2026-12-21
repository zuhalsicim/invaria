# Copyright 2026 Zuhal Karadavut
# SPDX-License-Identifier: Apache-2.0
"""Morozov discrepancy-principle tomographic sinogram consistency gate."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np

from invaria.core.models import Finding, GateReport, Severity, Verdict
from invaria.core.registry import register_gate
from invaria.packs.bio_imaging._common import (
    _DOMAIN,
    _MOROZOV_OVERFIT_FLOOR,
    _safe_float_array,
)


@register_gate(
    name="bio.morozov_tomography",
    domain=_DOMAIN,
    description=(
        "Audits tomographic inverse reconstructions against Morozov's discrepancy "
        "principle to detect forward-model underfitting/hallucinations and noise overfitting."
    ),
    source_repos=("sparse-tomography-lab", "differentiable-optics"),
)
def gate_morozov_tomography(params: dict[str, Any], base_dir: Path) -> GateReport:
    """Verify forward-projected sinogram residual ratio against Morozov discrepancy bounds."""
    del base_dir
    findings: list[Finding] = []

    default_a = [
        [1.0, 0.0, 0.5],
        [0.0, 1.0, 0.5],
        [1.0, 1.0, 0.0],
        [0.5, 0.5, 1.0],
    ]
    default_x = [1.0, 0.5, 0.8]
    noise_sigma = float(params.get("noise_sigma", 0.02))
    tau = float(params.get("tau", 1.25))

    a_opt = _safe_float_array(params.get("forward_matrix", default_a))
    x_opt = _safe_float_array(params.get("reconstruction", default_x))
    a_mat = a_opt if a_opt is not None else np.empty((0, 0), dtype=np.float64)
    x_hat = x_opt if x_opt is not None else np.empty((0,), dtype=np.float64)

    if "sinogram_measured" in params:
        y_opt = _safe_float_array(params["sinogram_measured"])
        y_meas = y_opt if y_opt is not None else np.empty((0,), dtype=np.float64)
    elif a_mat.ndim == 2 and x_hat.ndim == 1 and a_mat.shape[1] == x_hat.shape[0]:
        base_proj = a_mat @ x_hat
        perturbation = np.full(base_proj.shape, 0.75 * noise_sigma, dtype=np.float64)
        y_meas = base_proj + perturbation
    else:
        y_meas = np.empty((0,), dtype=np.float64)

    if (
        a_mat.ndim != 2
        or y_meas.ndim != 1
        or x_hat.ndim != 1
        or a_mat.shape[0] == 0
        or a_mat.shape[0] != y_meas.shape[0]
        or a_mat.shape[1] != x_hat.shape[0]
        or noise_sigma <= 0.0
        or not math.isfinite(noise_sigma)
        or not math.isfinite(tau)
        or tau <= _MOROZOV_OVERFIT_FLOOR
        or not np.all(np.isfinite(a_mat))
        or not np.all(np.isfinite(y_meas))
        or not np.all(np.isfinite(x_hat))
    ):
        findings.append(
            Finding(
                code="MOROZOV_UNDERFIT_HALLUCINATION",
                severity=Severity.ERROR,
                message=(
                    f"Invalid tomographic linear system dimensions, noise_sigma, or tau: "
                    f"A={a_mat.shape}, x_hat={x_hat.shape}, y={y_meas.shape}, "
                    f"sigma={noise_sigma}, tau={tau}."
                ),
                subject="forward_projection",
                remediation=(
                    f"Supply finite A (m, n), x_hat (n,), y (m,), noise_sigma > 0, "
                    f"and tau > {_MOROZOV_OVERFIT_FLOOR:.2f}."
                ),
            )
        )
        return GateReport(
            gate_name="bio.morozov_tomography",
            domain=_DOMAIN,
            verdict=Verdict.FAIL,
            summary="Invalid forward projection inputs for Morozov discrepancy check.",
            metrics={
                "discrepancy_ratio": -1.0,
                "tau": tau if math.isfinite(tau) else -1.0,
                "noise_sigma": noise_sigma if math.isfinite(noise_sigma) else -1.0,
            },
            findings=tuple(findings),
        )

    m_rays = int(a_mat.shape[0])
    residual_vec = (a_mat @ x_hat) - y_meas
    residual_l2 = float(np.linalg.norm(residual_vec))
    expected_noise_l2 = math.sqrt(m_rays) * noise_sigma
    discrepancy_ratio = residual_l2 / expected_noise_l2

    verdict = Verdict.PASS
    if discrepancy_ratio > tau:
        verdict = Verdict.FAIL
        findings.append(
            Finding(
                code="MOROZOV_UNDERFIT_HALLUCINATION",
                severity=Severity.ERROR,
                message=(
                    f"Morozov discrepancy ratio {discrepancy_ratio:.4f} exceeds tau={tau:.4f}; "
                    f"reconstruction violates measured sinogram data consistency."
                ),
                subject="||A x_hat - y||_2 / (sqrt(m) * sigma)",
                measured=round(discrepancy_ratio, 6),
                threshold=tau,
                remediation=(
                    "Enforce sinogram data-consistency projection or reduce regularization weight."
                ),
            )
        )
    elif discrepancy_ratio < _MOROZOV_OVERFIT_FLOOR:
        verdict = Verdict.HOLD
        findings.append(
            Finding(
                code="MOROZOV_NOISE_OVERFIT",
                severity=Severity.WARNING,
                message=(
                    f"Morozov discrepancy ratio {discrepancy_ratio:.4f} < "
                    f"{_MOROZOV_OVERFIT_FLOOR:.2f}; reconstruction overfits measurement noise."
                ),
                subject="||A x_hat - y||_2 / (sqrt(m) * sigma)",
                measured=round(discrepancy_ratio, 6),
                threshold=_MOROZOV_OVERFIT_FLOOR,
                remediation=(
                    "Increase regularization or apply early stopping at Morozov's noise floor."
                ),
            )
        )

    return GateReport(
        gate_name="bio.morozov_tomography",
        domain=_DOMAIN,
        verdict=verdict,
        summary=(
            f"Morozov discrepancy ratio = {discrepancy_ratio:.4f} "
            f"(target band [{_MOROZOV_OVERFIT_FLOOR:.2f}, {tau:.2f}])."
        ),
        metrics={
            "num_measurements": m_rays,
            "num_voxels": int(a_mat.shape[1]),
            "residual_l2": round(residual_l2, 6),
            "expected_noise_l2": round(expected_noise_l2, 6),
            "discrepancy_ratio": round(discrepancy_ratio, 6),
            "noise_sigma": noise_sigma,
            "tau": tau,
        },
        findings=tuple(findings),
    )
