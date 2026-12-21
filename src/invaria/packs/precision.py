"""Numerical precision, Krylov residual stagnation, and quantization collapse verification gates."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from invaria.core.array_io import as_f64_array
from invaria.core.models import Finding, GateReport, Severity, Verdict
from invaria.core.registry import register_gate

DOMAIN = "precision"
_FP32_MAX = float(np.finfo(np.float32).max)


def _ensure_sequence_not_scalar_container(raw: Any, field_name: str) -> list[float]:
    arr = as_f64_array(raw)
    if arr.ndim != 1:
        raise ValueError(
            f"Parameter '{field_name}' must be a 1D sequence of numbers, got shape {arr.shape}."
        )
    return [float(val) for val in arr]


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
    return np.float32(_round_to_bf16_f32(arr)[0])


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
        row64 = rows[row_idx]
        ref64 = math.fsum(float(v) for v in row64)
        abs_sum64 = math.fsum(abs(float(v)) for v in row64)
        denom = max(abs(ref64), 1.0e-12 * abs_sum64, 1.0e-30)

        row32 = row64.astype(np.float32)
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
