# Copyright 2026 Zuhal Karadavut
# SPDX-License-Identifier: Apache-2.0
"""Mixed-precision Conjugate Gradient residual stagnation and defect-correction gate."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from invaria.core.models import Finding, GateReport, Severity, Verdict
from invaria.core.registry import register_gate
from invaria.packs.precision._common import (
    _FP32_MAX,
    DOMAIN,
    _ensure_sequence_not_scalar_container,
)


def _tridiag_matvec32(
    diag: NDArray[np.float32],
    off: np.float32,
    vec: NDArray[np.float32],
) -> NDArray[np.float32]:
    out: NDArray[np.float32] = np.multiply(diag, vec, dtype=np.float32)
    if vec.shape[0] > 1:
        lower = np.multiply(off, vec[:-1], dtype=np.float32)
        upper = np.multiply(off, vec[1:], dtype=np.float32)
        out[1:] = np.add(out[1:], lower, dtype=np.float32)
        out[:-1] = np.add(out[:-1], upper, dtype=np.float32)
    return out


def _tridiag_matvec64(
    diag: NDArray[np.float64],
    off: float,
    vec: NDArray[np.float64],
) -> NDArray[np.float64]:
    out: NDArray[np.float64] = diag * vec
    if vec.shape[0] > 1:
        out[1:] = out[1:] + off * vec[:-1]
        out[:-1] = out[:-1] + off * vec[1:]
    return out


def _cg_solve_float32(
    diag32: NDArray[np.float32],
    off32: np.float32,
    rhs32: NDArray[np.float32],
    x0_32: NDArray[np.float32],
    max_iter: int,
    rel_tol: float,
) -> tuple[NDArray[np.float32], int]:
    x: NDArray[np.float32] = x0_32.copy()
    rhs_norm = float(np.linalg.norm(rhs32.astype(np.float64)))
    tol_sq = float((max(rhs_norm, 1.0e-30) * rel_tol) ** 2)

    iters = 0
    with np.errstate(over="ignore", invalid="ignore"):
        r: NDArray[np.float32] = np.subtract(
            rhs32,
            _tridiag_matvec32(diag32, off32, x),
            dtype=np.float32,
        )
        p: NDArray[np.float32] = r.copy()
        rs_old = np.float32(np.dot(r, r))
        for step in range(max_iter):
            if not np.isfinite(rs_old) or float(rs_old) <= tol_sq:
                break
            ap = _tridiag_matvec32(diag32, off32, p)
            p_ap = np.float32(np.dot(p, ap))
            if not np.isfinite(p_ap) or float(p_ap) <= 1.0e-35:
                break
            alpha = np.float32(np.divide(rs_old, p_ap, dtype=np.float32))
            if not np.isfinite(alpha):
                break
            x = np.add(x, np.multiply(alpha, p, dtype=np.float32), dtype=np.float32)
            r = np.subtract(r, np.multiply(alpha, ap, dtype=np.float32), dtype=np.float32)
            rs_new = np.float32(np.dot(r, r))
            iters = step + 1
            if not np.isfinite(rs_new) or float(rs_new) <= tol_sq:
                break
            beta = np.float32(np.divide(rs_new, rs_old, dtype=np.float32))
            if not np.isfinite(beta):
                break
            p = np.add(r, np.multiply(beta, p, dtype=np.float32), dtype=np.float32)
            rs_old = rs_new

    return x, iters


@register_gate(
    name="precision.krylov_defect",
    domain=DOMAIN,
    description=(
        "Evaluates pure-float32 Conjugate Gradient residual stagnation on a large background "
        "field against one mixed-precision float64/float32 defect-correction step."
    ),
    source_repos=("warp-mixed-precision", "Scientia-finita/physics"),
)
def check_krylov_defect(params: dict[str, Any], _base_dir: Path) -> GateReport:
    """Audits float32 CG residual drift on large background guesses vs defect correction."""
    gate_name = "precision.krylov_defect"
    raw_diag = params.get("matrix_diag")
    raw_rhs = params.get("rhs")
    off_diag = float(params.get("off_diag", -1.0))
    base_background = float(params.get("base_background", 1000.0))
    max_rel_residual = float(params.get("max_rel_residual", 1.0e-5))

    if raw_diag is None and raw_rhs is None:
        diag_list = [4.0] * 24
        rhs_list = [1.0] * 24
    elif raw_diag is None and raw_rhs is not None:
        rhs_list = [float(val) for val in _ensure_sequence_not_scalar_container(raw_rhs, "rhs")]
        diag_list = [4.0] * len(rhs_list)
    elif raw_rhs is None and raw_diag is not None:
        diag_list = [
            float(val) for val in _ensure_sequence_not_scalar_container(raw_diag, "matrix_diag")
        ]
        rhs_list = [1.0] * len(diag_list)
    else:
        assert raw_diag is not None and raw_rhs is not None
        diag_list = [
            float(val) for val in _ensure_sequence_not_scalar_container(raw_diag, "matrix_diag")
        ]
        rhs_list = [float(val) for val in _ensure_sequence_not_scalar_container(raw_rhs, "rhs")]

    n_dim = len(diag_list)
    if n_dim == 0 or len(rhs_list) != n_dim:
        finding = Finding(
            code="KRYLOV_INVALID_SYSTEM",
            severity=Severity.ERROR,
            message=(
                f"Invalid tridiagonal linear system dimensions: "
                f"len(matrix_diag)={n_dim}, len(rhs)={len(rhs_list)}."
            ),
            subject="matrix_diag",
            remediation="Provide non-empty matrix_diag and rhs lists of identical length.",
        )
        return GateReport(
            gate_name=gate_name,
            domain=DOMAIN,
            verdict=Verdict.FAIL,
            summary="Krylov system dimensions are empty or mismatched.",
            metrics={"dimension": n_dim, "rhs_length": len(rhs_list)},
            findings=(finding,),
        )

    max_iter = int(params.get("max_iter", max(4 * n_dim, 64)))
    cg_tol = float(params.get("cg_tol", 1.0e-7))

    if (
        not math.isfinite(off_diag)
        or abs(off_diag) > _FP32_MAX
        or not math.isfinite(base_background)
        or abs(base_background) > _FP32_MAX
        or not math.isfinite(max_rel_residual)
        or max_rel_residual <= 0.0
        or not math.isfinite(cg_tol)
        or cg_tol <= 0.0
        or max_iter <= 0
        or any(not math.isfinite(v) or abs(v) > _FP32_MAX for v in diag_list)
        or any(not math.isfinite(v) or abs(v) > _FP32_MAX for v in rhs_list)
    ):
        finding = Finding(
            code="KRYLOV_INVALID_SYSTEM",
            severity=Severity.ERROR,
            message=(
                "Krylov system entries, background guess, and tolerances must be finite, "
                "strictly positive where required, and representable in IEEE-754 float32."
            ),
            subject="matrix_diag",
            remediation="Pass finite float32-range matrix/RHS values and positive tolerances.",
        )
        return GateReport(
            gate_name=gate_name,
            domain=DOMAIN,
            verdict=Verdict.FAIL,
            summary="Non-finite, overflowing, or non-positive Krylov solver parameters.",
            metrics={"dimension": n_dim},
            findings=(finding,),
        )

    diag64: NDArray[np.float64] = np.asarray(diag_list, dtype=np.float64)
    rhs64: NDArray[np.float64] = np.asarray(rhs_list, dtype=np.float64)

    dense64: NDArray[np.float64] = np.diag(diag64)
    if n_dim > 1:
        off_vec: NDArray[np.float64] = np.full(n_dim - 1, off_diag, dtype=np.float64)
        dense64 = dense64 + np.diag(off_vec, k=1) + np.diag(off_vec, k=-1)
    eigvals: NDArray[np.float64] = np.linalg.eigvalsh(dense64).astype(np.float64)
    min_eig = float(eigvals[0])
    if min_eig <= 0.0:
        finding = Finding(
            code="KRYLOV_NON_SPD_MATRIX",
            severity=Severity.ERROR,
            message=(
                f"Tridiagonal operator is not symmetric positive-definite "
                f"(minimum eigenvalue {min_eig:.4e} <= 0)."
            ),
            subject="matrix_diag",
            measured=min_eig,
            threshold=0.0,
            remediation="Ensure diagonal dominance or positive eigenvalues before running CG.",
        )
        return GateReport(
            gate_name=gate_name,
            domain=DOMAIN,
            verdict=Verdict.FAIL,
            summary=f"Matrix is not SPD (min eigenvalue {min_eig:.3e}).",
            metrics={"dimension": n_dim, "min_eigenvalue": min_eig},
            findings=(finding,),
        )

    diag32: NDArray[np.float32] = diag64.astype(np.float32)
    off32 = np.float32(off_diag)
    rhs32: NDArray[np.float32] = rhs64.astype(np.float32)
    x0_32: NDArray[np.float32] = np.full(n_dim, base_background, dtype=np.float32)

    x32, cg_iters = _cg_solve_float32(
        diag32=diag32,
        off32=off32,
        rhs32=rhs32,
        x0_32=x0_32,
        max_iter=max_iter,
        rel_tol=cg_tol,
    )

    x32_as_64: NDArray[np.float64] = x32.astype(np.float64)
    if not np.all(np.isfinite(x32_as_64)):
        finding = Finding(
            code="FLOAT32_KRYLOV_RESIDUAL_STALL",
            severity=Severity.ERROR,
            message=(
                f"Float32 CG inner products overflowed IEEE-754 float32 dynamic range from "
                f"background x0={base_background:g}."
            ),
            subject="krylov_cg_solver",
            remediation=(
                "Shift out the large background guess before solving in float32 or accumulate "
                "CG inner products in float64."
            ),
        )
        return GateReport(
            gate_name=gate_name,
            domain=DOMAIN,
            verdict=Verdict.FAIL,
            summary="Float32 CG inner products overflowed IEEE-754 float32 range.",
            metrics={"dimension": n_dim, "min_eigenvalue": min_eig, "cg_iterations": cg_iters},
            findings=(finding,),
        )

    residual_fp32_true64 = rhs64 - _tridiag_matvec64(diag64, off_diag, x32_as_64)

    d0_32: NDArray[np.float32] = np.zeros(n_dim, dtype=np.float32)
    res_as_32: NDArray[np.float32] = residual_fp32_true64.astype(np.float32)
    if np.all(np.isfinite(res_as_32)):
        d32, defect_iters = _cg_solve_float32(
            diag32=diag32,
            off32=off32,
            rhs32=res_as_32,
            x0_32=d0_32,
            max_iter=max_iter,
            rel_tol=cg_tol,
        )
        d64 = d32.astype(np.float64)
        x_corr64: NDArray[np.float64] = x32_as_64 + d64 if np.all(np.isfinite(d64)) else x32_as_64
    else:
        defect_iters = 0
        x_corr64 = x32_as_64
    residual_corr64 = rhs64 - _tridiag_matvec64(diag64, off_diag, x_corr64)

    rhs_norm64 = max(float(np.linalg.norm(rhs64)), 1.0e-30)
    fp32_rel_residual = float(np.linalg.norm(residual_fp32_true64) / rhs_norm64)
    defect_corrected_rel_residual = float(np.linalg.norm(residual_corr64) / rhs_norm64)
    improvement_factor = float(fp32_rel_residual / max(defect_corrected_rel_residual, 1.0e-30))

    metrics: dict[str, float | int | str | bool] = {
        "dimension": n_dim,
        "base_background": base_background,
        "min_eigenvalue": min_eig,
        "cg_iterations": cg_iters,
        "defect_cg_iterations": defect_iters,
        "fp32_rel_residual": fp32_rel_residual,
        "defect_corrected_rel_residual": defect_corrected_rel_residual,
        "residual_improvement_factor": improvement_factor,
        "max_rel_residual": max_rel_residual,
    }

    if fp32_rel_residual > max_rel_residual:
        finding = Finding(
            code="FLOAT32_KRYLOV_RESIDUAL_STALL",
            severity=Severity.ERROR,
            message=(
                f"Unrefined float32 CG stalled at true relative residual "
                f"{fp32_rel_residual:.4e} > {max_rel_residual:.4e} from background "
                f"x0={base_background:g}; 1 mixed-precision defect-correction step "
                f"reduced residual to {defect_corrected_rel_residual:.4e}."
            ),
            subject="krylov_cg_solver",
            measured=fp32_rel_residual,
            threshold=max_rel_residual,
            remediation=(
                "Wrap the float32 inner Krylov solver in at least one float64 outer "
                "defect-correction step (r = b - A x in float64, A d = r in float32)."
            ),
        )
        return GateReport(
            gate_name=gate_name,
            domain=DOMAIN,
            verdict=Verdict.FAIL,
            summary=(
                f"Float32 CG stalled at relative residual {fp32_rel_residual:.2e} "
                f"(defect-corrected: {defect_corrected_rel_residual:.2e})."
            ),
            metrics=metrics,
            findings=(finding,),
        )

    return GateReport(
        gate_name=gate_name,
        domain=DOMAIN,
        verdict=Verdict.PASS,
        summary=(
            f"Float32 CG converged within threshold ({fp32_rel_residual:.2e} <= "
            f"{max_rel_residual:.2e}; defect-corrected: {defect_corrected_rel_residual:.2e})."
        ),
        metrics=metrics,
        findings=(),
    )
