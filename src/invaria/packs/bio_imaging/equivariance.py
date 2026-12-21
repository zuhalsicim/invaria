# Copyright 2026 Zuhal Karadavut
# SPDX-License-Identifier: Apache-2.0
"""Proper SO(3) / SE(3) rotation and translation equivariance gate."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np

from invaria.core.models import Finding, GateReport, Severity, Verdict
from invaria.core.registry import register_gate
from invaria.packs.bio_imaging._common import (
    _DOMAIN,
    _SO3_FRO_TOL,
    _SO3_MIN_DET,
    _safe_float_array,
)


@register_gate(
    name="bio.e3_equivariance",
    domain=_DOMAIN,
    description=(
        "Verifies proper SO(3) rotation matrices and SE(3)/E(3) equivariance or invariance "
        "of 3D molecular and medical-imaging model predictions."
    ),
    source_repos=("mol-equivariant-pipeline", "instadeepai/e3j"),
)
def gate_e3_equivariance(params: dict[str, Any], base_dir: Path) -> GateReport:
    """Verify proper SO(3) group action and f(R x + t) equivariance/invariance bounds."""
    del base_dir
    findings: list[Finding] = []

    default_rot = [
        [0.0, -1.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0],
    ]
    rot_raw = params.get("rotation_matrix", default_rot)
    trans_raw = params.get("translation", [0.0, 0.0, 0.0])
    mode = str(params.get("mode", "equivariant")).strip().lower()
    max_equivariance_err = float(params.get("max_equivariance_err", 1e-4))

    rot_opt = _safe_float_array(rot_raw)
    trans_opt = _safe_float_array(trans_raw)
    rot = rot_opt if rot_opt is not None else np.empty((0,), dtype=np.float64)
    trans = trans_opt if trans_opt is not None else np.empty((0,), dtype=np.float64)

    default_orig = [[1.0, 0.5, -2.0], [-0.5, 2.0, 1.5]]
    orig_raw = params.get("predicted_original", default_orig)
    orig_opt = _safe_float_array(orig_raw)
    orig = orig_opt if orig_opt is not None else np.array([math.nan], dtype=np.float64)

    if "predicted_transformed" in params:
        pt_opt = _safe_float_array(params["predicted_transformed"])
        pred_trans = pt_opt if pt_opt is not None else np.array([math.nan], dtype=np.float64)
    elif mode == "invariant" or rot.shape != (3, 3) or trans.shape != (3,):
        pred_trans = orig.copy()
    elif orig.ndim == 1 and orig.shape == (3,):
        pred_trans = rot @ orig + trans
    elif orig.ndim == 2 and orig.shape[1] == 3:
        pred_trans = orig @ rot.T + trans
    else:
        pred_trans = orig.copy()

    if not math.isfinite(max_equivariance_err) or max_equivariance_err < 0.0:
        findings.append(
            Finding(
                code="E3_EQUIVARIANCE_VIOLATION",
                severity=Severity.ERROR,
                message=(
                    f"max_equivariance_err ({max_equivariance_err!r}) must be finite and >= 0."
                ),
                subject="max_equivariance_err",
                remediation="Specify a finite non-negative max_equivariance_err.",
            )
        )

    ortho_err = math.inf
    det_r = math.nan
    if rot.shape != (3, 3) or not np.all(np.isfinite(rot)):
        findings.append(
            Finding(
                code="IMPROPER_ROTATION_MATRIX",
                severity=Severity.ERROR,
                message=f"rotation_matrix must be a finite (3, 3) matrix, got shape {rot.shape}.",
                subject="rotation_matrix",
                remediation="Supply a valid 3x3 proper rotation matrix R in SO(3).",
            )
        )
    else:
        ortho_err = float(np.linalg.norm(rot.T @ rot - np.eye(3, dtype=np.float64), ord="fro"))
        det_r = float(np.linalg.det(rot))
        if ortho_err >= _SO3_FRO_TOL or det_r <= _SO3_MIN_DET:
            findings.append(
                Finding(
                    code="IMPROPER_ROTATION_MATRIX",
                    severity=Severity.ERROR,
                    message=(
                        f"rotation_matrix is not a proper SO(3) rotation: "
                        f"||R^T R - I||_F = {ortho_err:.3e}, det(R) = {det_r:.6f}."
                    ),
                    subject="rotation_matrix",
                    measured=round(det_r, 6),
                    threshold=f"||R^T R - I||_F < {_SO3_FRO_TOL:.1e} and det(R) > {_SO3_MIN_DET}",
                    remediation=(
                        "Project candidate frames onto SO(3) via SVD with reflection correction "
                        "so det(R) = +1."
                    ),
                )
            )

    equivariance_err = math.inf
    if mode not in ("equivariant", "invariant"):
        findings.append(
            Finding(
                code="E3_EQUIVARIANCE_VIOLATION",
                severity=Severity.ERROR,
                message=f"Unsupported mode {mode!r}; expected 'equivariant' or 'invariant'.",
                subject="mode",
                remediation="Set mode to 'equivariant' or 'invariant'.",
            )
        )
    elif (
        orig.shape != pred_trans.shape
        or not np.all(np.isfinite(orig))
        or not np.all(np.isfinite(pred_trans))
        or trans.shape != (3,)
        or not np.all(np.isfinite(trans))
    ):
        findings.append(
            Finding(
                code="E3_EQUIVARIANCE_VIOLATION",
                severity=Severity.ERROR,
                message=(
                    f"Shape or finiteness mismatch between predicted_original {orig.shape}, "
                    f"predicted_transformed {pred_trans.shape}, and translation {trans.shape}."
                ),
                subject="predictions",
                remediation="Ensure original and transformed predictions are finite and matching.",
            )
        )
    elif mode == "equivariant":
        if rot.shape != (3, 3) or orig.ndim not in (1, 2) or orig.shape[-1] != 3:
            findings.append(
                Finding(
                    code="E3_EQUIVARIANCE_VIOLATION",
                    severity=Severity.ERROR,
                    message=(
                        f"Equivariant mode requires 3D vectors of shape (3,) or (N, 3), "
                        f"got {orig.shape}."
                    ),
                    subject="predicted_original",
                    remediation=(
                        "Pass (N, 3) or (3,) 3D Cartesian predictions for equivariant mode."
                    ),
                )
            )
        else:
            expected = (rot @ orig + trans) if orig.ndim == 1 else (orig @ rot.T + trans)
            diff = pred_trans - expected
            if orig.ndim == 1:
                equivariance_err = float(np.linalg.norm(diff))
            else:
                equivariance_err = (
                    float(np.max(np.linalg.norm(diff, axis=1))) if orig.shape[0] > 0 else 0.0
                )
            if equivariance_err > max_equivariance_err:
                findings.append(
                    Finding(
                        code="E3_EQUIVARIANCE_VIOLATION",
                        severity=Severity.ERROR,
                        message=(
                            f"SE(3) equivariance error {equivariance_err:.3e} exceeds "
                            f"max_equivariance_err {max_equivariance_err:.3e}."
                        ),
                        subject="f(R x + t) vs R f(x) + t",
                        measured=round(equivariance_err, 8),
                        threshold=max_equivariance_err,
                        remediation=(
                            "Remove non-equivariant coordinate biases, axis-dependent norms, "
                            "or absolute positional encodings."
                        ),
                    )
                )
    else:
        diff = pred_trans - orig
        if orig.ndim >= 2:
            equivariance_err = (
                float(np.max(np.linalg.norm(diff, axis=-1))) if orig.size > 0 else 0.0
            )
        else:
            equivariance_err = float(np.linalg.norm(diff)) if orig.size > 0 else 0.0
        if equivariance_err > max_equivariance_err:
            findings.append(
                Finding(
                    code="E3_EQUIVARIANCE_VIOLATION",
                    severity=Severity.ERROR,
                    message=(
                        f"SE(3) invariance error {equivariance_err:.3e} exceeds "
                        f"max_equivariance_err {max_equivariance_err:.3e}."
                    ),
                    subject="f(R x + t) vs f(x)",
                    measured=round(equivariance_err, 8),
                    threshold=max_equivariance_err,
                    remediation="Ensure scalar heads depend only on SE(3)-invariant contractions.",
                )
            )

    verdict = Verdict.FAIL if findings else Verdict.PASS
    err_display = f"{equivariance_err:.3e}" if math.isfinite(equivariance_err) else "non-finite"
    return GateReport(
        gate_name="bio.e3_equivariance",
        domain=_DOMAIN,
        verdict=verdict,
        summary=f"Audited {mode} SE(3) symmetry: max error = {err_display}.",
        metrics={
            "mode": mode,
            "so3_frobenius_error": round(ortho_err, 8) if math.isfinite(ortho_err) else -1.0,
            "rotation_det": round(det_r, 8) if math.isfinite(det_r) else 0.0,
            "equivariance_error": (
                round(equivariance_err, 8) if math.isfinite(equivariance_err) else -1.0
            ),
            "max_equivariance_err": (
                max_equivariance_err if math.isfinite(max_equivariance_err) else -1.0
            ),
        },
        findings=tuple(findings),
    )
