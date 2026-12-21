"""Physical conservation, 2000 Hz soft-body Verlet/FFB stability, and degradation drift gates."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict

from invaria.core.array_io import as_f64_array
from invaria.core.models import Finding, GateReport, Severity, Verdict
from invaria.core.registry import register_gate

DOMAIN = "physics_sim"


def _ensure_sequence_not_scalar_container(raw: Any, field_name: str) -> list[Any]:
    if isinstance(raw, (str, bytes, bytearray, dict)):
        raise ValueError(f"Parameter '{field_name}' must be a sequence, not {type(raw).__name__}.")
    return list(raw)


def _coerce_1d_float_list(raw: Any, field_name: str) -> list[float]:
    arr = as_f64_array(raw)
    if arr.ndim != 1:
        raise ValueError(
            f"Parameter '{field_name}' must be a 1D array or sequence, got shape {arr.shape}."
        )
    return [float(val) for val in arr]


def compute_grid_refinement_order(
    error_coarse: float,
    error_fine: float,
    h_coarse: float,
    h_fine: float,
) -> float:
    """Computes observed PDE grid-refinement order `p = log(e_1 / e_2) / log(h_1 / h_2)`.

    Guards against non-finite inputs, zero/negative error or mesh spacing, and `h_1 == h_2`.
    Returns `+inf` when `error_fine == 0.0` with `error_coarse > 0.0` and `h_coarse > h_fine > 0.0`.
    """
    for label, val in (
        ("error_coarse", error_coarse),
        ("error_fine", error_fine),
        ("h_coarse", h_coarse),
        ("h_fine", h_fine),
    ):
        if not math.isfinite(val):
            raise ValueError(f"{label} must be finite, got {val!r}.")
    if h_coarse <= 0.0 or h_fine <= 0.0:
        raise ValueError(
            f"Grid spacings must be strictly positive, got h_coarse={h_coarse}, h_fine={h_fine}."
        )
    h_ratio = h_coarse / h_fine
    if abs(h_ratio - 1.0) <= 1.0e-15:
        raise ValueError("h_coarse and h_fine must be distinct to estimate convergence order.")
    if error_coarse < 0.0 or error_fine < 0.0:
        raise ValueError(
            f"Error norms must be non-negative, got e1={error_coarse}, e2={error_fine}."
        )
    if error_coarse == 0.0 and error_fine == 0.0:
        return 0.0
    if error_fine == 0.0:
        return math.inf if h_ratio > 1.0 else -math.inf
    if error_coarse == 0.0:
        return -math.inf if h_ratio > 1.0 else math.inf
    return float(math.log(error_coarse / error_fine) / math.log(h_ratio))


def compare_hamiltonian_integrator_drift(
    *,
    omega: float = 2.0,
    dt_s: float = 0.25,
    steps: int = 2000,
    q0: float = 1.0,
    p0: float = 0.0,
) -> dict[str, float]:
    """Compares symplectic velocity-Verlet vs explicit RK4 energy drift on a harmonic Hamiltonian.

    Evaluates `H(q, p) = 0.5 * p^2 + 0.5 * omega^2 * q^2` where velocity-Verlet preserves a
    modified shadow Hamiltonian for `omega * dt_s < 2` while RK4 exhibits secular energy decay.
    """
    if (
        not math.isfinite(omega)
        or omega <= 0.0
        or not math.isfinite(dt_s)
        or dt_s <= 0.0
        or steps <= 0
        or not math.isfinite(q0)
        or not math.isfinite(p0)
    ):
        raise ValueError(
            "omega > 0, dt_s > 0, steps > 0, and initial state (q0, p0) must be valid."
        )
    if omega * dt_s >= 2.0:
        raise ValueError(f"Velocity-Verlet requires omega * dt_s < 2.0, got {omega * dt_s:.4f}.")

    omega_sq = omega * omega
    h0 = 0.5 * (p0 * p0 + omega_sq * q0 * q0)
    denom = max(h0, 1.0e-30)

    # Symplectic velocity-Verlet (leapfrog)
    qv, pv = q0, p0
    verlet_max_drift = 0.0
    for _ in range(steps):
        p_half = pv - 0.5 * dt_s * omega_sq * qv
        qv = qv + dt_s * p_half
        pv = p_half - 0.5 * dt_s * omega_sq * qv
        hv = 0.5 * (pv * pv + omega_sq * qv * qv)
        verlet_max_drift = max(verlet_max_drift, abs(hv - h0) / denom)
    verlet_final_drift = abs(0.5 * (pv * pv + omega_sq * qv * qv) - h0) / denom

    # Classical 4th-order Runge-Kutta
    qr, pr = q0, p0
    rk4_max_drift = 0.0
    for _ in range(steps):
        k1_q, k1_p = pr, -omega_sq * qr
        k2_q = pr + 0.5 * dt_s * k1_p
        k2_p = -omega_sq * (qr + 0.5 * dt_s * k1_q)
        k3_q = pr + 0.5 * dt_s * k2_p
        k3_p = -omega_sq * (qr + 0.5 * dt_s * k2_q)
        k4_q = pr + dt_s * k3_p
        k4_p = -omega_sq * (qr + dt_s * k3_q)
        qr += (dt_s / 6.0) * (k1_q + 2.0 * k2_q + 2.0 * k3_q + k4_q)
        pr += (dt_s / 6.0) * (k1_p + 2.0 * k2_p + 2.0 * k3_p + k4_p)
        hr = 0.5 * (pr * pr + omega_sq * qr * qr)
        rk4_max_drift = max(rk4_max_drift, abs(hr - h0) / denom)
    rk4_final_drift = abs(0.5 * (pr * pr + omega_sq * qr * qr) - h0) / denom

    return {
        "initial_energy": h0,
        "verlet_final_rel_drift": verlet_final_drift,
        "verlet_max_rel_drift": verlet_max_drift,
        "rk4_final_rel_drift": rk4_final_drift,
        "rk4_max_rel_drift": rk4_max_drift,
    }


class CertifiedThermalResult(BaseModel):
    """Result returned to direct Python and MCP callers of `certified_thermal_predict`."""

    model_config = ConfigDict(frozen=True)

    temperatures: tuple[float, ...]
    fallback_triggered: bool
    global_energy_imbalance_rel: float
    max_cell_residual: float
    exact_solver_max_residual: float | None = None
    report: GateReport


def _thermal_operator_lhs(
    temps: NDArray[np.float64],
    conductivity: float,
    dx: float,
    t_left: float,
    t_right: float,
) -> NDArray[np.float64]:
    """Evaluates `-k * (T_{i-1} - 2*T_i + T_{i+1}) / dx^2` with Dirichlet boundaries."""
    n_cells = int(temps.shape[0])
    padded: NDArray[np.float64] = np.empty(n_cells + 2, dtype=np.float64)
    padded[0] = t_left
    padded[1:-1] = temps
    padded[-1] = t_right
    laplacian = padded[:-2] - 2.0 * padded[1:-1] + padded[2:]
    return (-conductivity / (dx * dx)) * laplacian


def _solve_exact_thermal_1d(
    source_watts: NDArray[np.float64],
    conductivity: float,
    dx: float,
    t_left: float,
    t_right: float,
) -> NDArray[np.float64]:
    """Solves the exact 1D finite-volume steady-state tridiagonal heat system via `linalg.solve`."""
    n_cells = int(source_watts.shape[0])
    coeff = conductivity / (dx * dx)
    mat: NDArray[np.float64] = np.diag(np.full(n_cells, 2.0 * coeff, dtype=np.float64))
    if n_cells > 1:
        off = np.full(n_cells - 1, -coeff, dtype=np.float64)
        mat = mat + np.diag(off, k=1) + np.diag(off, k=-1)
    rhs: NDArray[np.float64] = source_watts.copy()
    rhs[0] += coeff * t_left
    rhs[-1] += coeff * t_right
    solved: NDArray[np.float64] = np.linalg.solve(mat, rhs).astype(np.float64)
    return solved


def _evaluate_thermal_conservation(
    params: dict[str, Any],
) -> tuple[GateReport, tuple[float, ...], bool, float, float, float | None]:
    gate_name = "physics.thermal_conservation"
    conductivity = float(params.get("conductivity", 1.0))
    dx = float(params.get("dx", 1.0))
    t_left = float(params.get("t_left", 300.0))
    t_right = float(params.get("t_right", 300.0))
    max_energy_imbalance_rel = float(params.get("max_energy_imbalance_rel", 0.02))
    fallback_to_exact = bool(params.get("fallback_to_exact", True))

    if (
        not math.isfinite(conductivity)
        or conductivity <= 0.0
        or not math.isfinite(dx)
        or dx <= 0.0
        or not math.isfinite(t_left)
        or not math.isfinite(t_right)
        or not math.isfinite(max_energy_imbalance_rel)
        or max_energy_imbalance_rel < 0.0
    ):
        finding = Finding(
            code="THERMAL_INVALID_PARAMETERS",
            severity=Severity.ERROR,
            message=(
                f"Thermal conductivity ({conductivity:g}), grid spacing dx ({dx:g}), boundary "
                f"temperatures, and tolerance must be finite with conductivity > 0, dx > 0, "
                f"and max_energy_imbalance_rel >= 0."
            ),
            subject="conductivity",
            remediation="Specify finite parameters with conductivity > 0 and dx > 0.",
        )
        err_report = GateReport(
            gate_name=gate_name,
            domain=DOMAIN,
            verdict=Verdict.FAIL,
            summary="Invalid or non-finite thermal parameters.",
            metrics={
                "conductivity": conductivity if math.isfinite(conductivity) else -1.0,
                "dx": dx if math.isfinite(dx) else -1.0,
            },
            findings=(finding,),
        )
        return err_report, (), False, 0.0, 0.0, None

    raw_sources = params.get("source_watts")
    raw_temps = params.get("temperatures")

    if raw_sources is None and raw_temps is None:
        sources_list = [10.0, 20.0, 30.0, 20.0, 10.0]
        default_exact = _solve_exact_thermal_1d(
            np.asarray(sources_list, dtype=np.float64),
            conductivity=conductivity,
            dx=dx,
            t_left=t_left,
            t_right=t_right,
        )
        temps_list = [float(val) for val in default_exact]
    elif raw_sources is None and raw_temps is not None:
        temps_list = _coerce_1d_float_list(raw_temps, "temperatures")
        sources_list = [10.0] * len(temps_list)
    elif raw_temps is None and raw_sources is not None:
        sources_list = _coerce_1d_float_list(raw_sources, "source_watts")
        if any(not math.isfinite(v) for v in sources_list):
            temps_list = [math.nan] * len(sources_list)
        else:
            default_exact = (
                _solve_exact_thermal_1d(
                    np.asarray(sources_list, dtype=np.float64),
                    conductivity=conductivity,
                    dx=dx,
                    t_left=t_left,
                    t_right=t_right,
                )
                if sources_list
                else np.empty(0, dtype=np.float64)
            )
            temps_list = [float(val) for val in default_exact]
    else:
        assert raw_temps is not None and raw_sources is not None
        temps_list = _coerce_1d_float_list(raw_temps, "temperatures")
        sources_list = _coerce_1d_float_list(raw_sources, "source_watts")

    n_cells = len(temps_list)
    if n_cells == 0 or len(sources_list) != n_cells:
        finding = Finding(
            code="THERMAL_GRID_MISMATCH",
            severity=Severity.ERROR,
            message=(
                f"temperatures (len={n_cells}) and source_watts "
                f"(len={len(sources_list)}) must be non-empty and match in length."
            ),
            subject="temperatures",
            remediation="Pass non-empty temperatures and source_watts arrays of equal length.",
        )
        err_report = GateReport(
            gate_name=gate_name,
            domain=DOMAIN,
            verdict=Verdict.FAIL,
            summary="Mismatched or empty thermal field vectors.",
            metrics={"num_cells": n_cells, "source_len": len(sources_list)},
            findings=(finding,),
        )
        return err_report, tuple(temps_list), False, 0.0, 0.0, None

    if any(not math.isfinite(v) for v in temps_list) or any(
        not math.isfinite(v) for v in sources_list
    ):
        finding = Finding(
            code="THERMAL_NONFINITE_FIELD",
            severity=Severity.ERROR,
            message="Thermal field temperatures and source_watts must contain only finite floats.",
            subject="temperatures",
            remediation="Replace NaN or Inf values in temperatures and source_watts.",
        )
        err_report = GateReport(
            gate_name=gate_name,
            domain=DOMAIN,
            verdict=Verdict.FAIL,
            summary="Non-finite NaN or Inf values detected in thermal field vectors.",
            metrics={"num_cells": n_cells},
            findings=(finding,),
        )
        return err_report, (), False, 0.0, 0.0, None

    temps_arr: NDArray[np.float64] = np.asarray(temps_list, dtype=np.float64)
    sources_arr: NDArray[np.float64] = np.asarray(sources_list, dtype=np.float64)

    flux_out_left = float(conductivity * (temps_arr[0] - t_left) / dx)
    flux_out_right = float(conductivity * (temps_arr[-1] - t_right) / dx)
    total_boundary_flux_out = flux_out_left + flux_out_right
    total_internal_heat = float(np.sum(sources_arr) * dx)

    conductive_flux_scale = abs(conductivity * (t_right - t_left) / ((n_cells + 1) * dx))
    energy_scale = max(
        abs(total_internal_heat),
        float(np.sum(np.abs(sources_arr)) * dx),
        conductive_flux_scale,
        1.0e-12,
    )
    global_imbalance_rel = float(abs(total_boundary_flux_out - total_internal_heat) / energy_scale)

    lhs = _thermal_operator_lhs(
        temps_arr,
        conductivity=conductivity,
        dx=dx,
        t_left=t_left,
        t_right=t_right,
    )
    cell_residuals = np.abs(lhs - sources_arr)
    max_cell_residual = float(np.max(cell_residuals))
    cell_scale = max(
        float(np.max(np.abs(sources_arr))),
        float(np.max(np.abs(lhs))),
        conductive_flux_scale / dx,
        1.0e-12,
    )
    max_cell_residual_rel = float(max_cell_residual / cell_scale)

    violated = (
        global_imbalance_rel > max_energy_imbalance_rel
        or max_cell_residual_rel > max_energy_imbalance_rel
    )

    metrics: dict[str, float | int | str | bool] = {
        "num_cells": n_cells,
        "conductivity": conductivity,
        "dx": dx,
        "total_boundary_flux_out": total_boundary_flux_out,
        "total_internal_heat": total_internal_heat,
        "global_energy_imbalance_rel": global_imbalance_rel,
        "max_cell_residual": max_cell_residual,
        "max_cell_residual_rel": max_cell_residual_rel,
        "max_energy_imbalance_rel": max_energy_imbalance_rel,
        "fallback_triggered": False,
    }

    if not violated:
        report = GateReport(
            gate_name=gate_name,
            domain=DOMAIN,
            verdict=Verdict.PASS,
            summary=(
                f"1D thermal conservation satisfied (global imbalance {global_imbalance_rel:.2e}, "
                f"max cell residual {max_cell_residual:.2e})."
            ),
            metrics=metrics,
            findings=(),
        )
        return (
            report,
            tuple(float(val) for val in temps_arr),
            False,
            global_imbalance_rel,
            max_cell_residual,
            None,
        )

    worst_metric = max(global_imbalance_rel, max_cell_residual_rel)
    if fallback_to_exact:
        exact_temps = _solve_exact_thermal_1d(
            sources_arr,
            conductivity=conductivity,
            dx=dx,
            t_left=t_left,
            t_right=t_right,
        )
        exact_lhs = _thermal_operator_lhs(
            exact_temps,
            conductivity=conductivity,
            dx=dx,
            t_left=t_left,
            t_right=t_right,
        )
        exact_max_res = float(np.max(np.abs(exact_lhs - sources_arr)))
        metrics["fallback_triggered"] = True
        metrics["exact_solver_max_residual"] = exact_max_res

        finding = Finding(
            code="THERMAL_CONSERVATION_BREACH",
            severity=Severity.WARNING,
            message=(
                f"Surrogate thermal profile violated steady-state conservation "
                f"(global relative imbalance={global_imbalance_rel:.4f}, "
                f"max relative cell residual={max_cell_residual_rel:.4f} > "
                f"{max_energy_imbalance_rel:.4f}); rescued via exact tridiagonal solver "
                f"(exact max residual={exact_max_res:.3e})."
            ),
            subject="temperatures",
            measured=round(worst_metric, 8),
            threshold=max_energy_imbalance_rel,
            remediation=(
                "Route out-of-distribution inputs to the exact finite-volume solver or "
                "retrain the thermal surrogate with a conservation-law penalty."
            ),
        )
        report = GateReport(
            gate_name=gate_name,
            domain=DOMAIN,
            verdict=Verdict.HOLD,
            summary=(
                f"Thermal conservation breached ({worst_metric:.2%} > "
                f"{max_energy_imbalance_rel:.2%}); exact finite-volume fallback triggered."
            ),
            metrics=metrics,
            findings=(finding,),
        )
        return (
            report,
            tuple(float(val) for val in exact_temps),
            True,
            global_imbalance_rel,
            max_cell_residual,
            exact_max_res,
        )

    finding = Finding(
        code="THERMAL_CONSERVATION_BREACH",
        severity=Severity.ERROR,
        message=(
            f"Thermal profile violated steady-state heat conservation "
            f"(global relative imbalance={global_imbalance_rel:.4f}, "
            f"max relative cell residual={max_cell_residual_rel:.4f} > "
            f"{max_energy_imbalance_rel:.4f}) with exact fallback disabled."
        ),
        subject="temperatures",
        measured=round(worst_metric, 8),
        threshold=max_energy_imbalance_rel,
        remediation=(
            "Enable fallback_to_exact=True or enforce flux-conserving finite-volume layers."
        ),
    )
    report = GateReport(
        gate_name=gate_name,
        domain=DOMAIN,
        verdict=Verdict.FAIL,
        summary=(
            f"Thermal conservation breached ({worst_metric:.2%} > "
            f"{max_energy_imbalance_rel:.2%}) without exact fallback."
        ),
        metrics=metrics,
        findings=(finding,),
    )
    return (
        report,
        tuple(float(val) for val in temps_arr),
        False,
        global_imbalance_rel,
        max_cell_residual,
        None,
    )


def certified_thermal_predict(
    temperatures: list[float] | tuple[float, ...],
    source_watts: list[float] | tuple[float, ...],
    *,
    conductivity: float = 1.0,
    dx: float = 1.0,
    t_left: float = 300.0,
    t_right: float = 300.0,
    max_energy_imbalance_rel: float = 0.02,
    fallback_to_exact: bool = True,
) -> CertifiedThermalResult:
    """Certifies a 1D steady-state thermal prediction and substitutes exact solve on breach."""
    report, cert_temps, used_fallback, global_rel, max_cell_res, exact_res = (
        _evaluate_thermal_conservation(
            {
                "temperatures": list(temperatures),
                "source_watts": list(source_watts),
                "conductivity": conductivity,
                "dx": dx,
                "t_left": t_left,
                "t_right": t_right,
                "max_energy_imbalance_rel": max_energy_imbalance_rel,
                "fallback_to_exact": fallback_to_exact,
            }
        )
    )
    return CertifiedThermalResult(
        temperatures=cert_temps,
        fallback_triggered=used_fallback,
        global_energy_imbalance_rel=global_rel,
        max_cell_residual=max_cell_res,
        exact_solver_max_residual=exact_res,
        report=report,
    )


@register_gate(
    name="physics.thermal_conservation",
    domain=DOMAIN,
    description=(
        "Verifies 1D finite-volume steady-state heat conservation across boundary flux "
        "and cell PDE residuals, with optional exact tridiagonal fallback."
    ),
    source_repos=("cooling-surrogate", "thermal-conservation-env", "sim-tools-mcp"),
)
def check_thermal_conservation(params: dict[str, Any], _base_dir: Path) -> GateReport:
    """Runs the 1D steady-state thermal conservation gate."""
    report, _, _, _, _, _ = _evaluate_thermal_conservation(params)
    return report


def _default_jbeam_nodes() -> list[dict[str, Any]]:
    return [
        {"id": "n0", "mass_kg": 25.0, "pos": [0.0, 0.0, 0.0]},
        {"id": "n1", "mass_kg": 25.0, "pos": [1.0, 0.0, 0.0]},
        {"id": "n2", "mass_kg": 25.0, "pos": [0.0, 1.0, 0.0]},
        {"id": "n3", "mass_kg": 25.0, "pos": [0.0, 0.0, 1.0]},
    ]


def _default_jbeam_beams() -> list[dict[str, Any]]:
    return [
        {"n1": "n0", "n2": "n1", "spring": 50000.0, "damp": 250.0},
        {"n1": "n0", "n2": "n2", "spring": 50000.0, "damp": 250.0},
        {"n1": "n0", "n2": "n3", "spring": 50000.0, "damp": 250.0},
        {"n1": "n1", "n2": "n2", "spring": 50000.0, "damp": 250.0},
        {"n1": "n1", "n2": "n3", "spring": 50000.0, "damp": 250.0},
        {"n1": "n2", "n2": "n3", "spring": 50000.0, "damp": 250.0},
    ]


def _ffb_rattle_energy_ratio(
    torque: NDArray[np.float64],
    sample_rate_hz: float,
    cutoff_hz: float = 35.0,
) -> float:
    n_samples = int(torque.shape[0])
    if n_samples < 4 or sample_rate_hz <= 2.0 * cutoff_hz:
        return 0.0
    window: NDArray[np.float64] = np.hanning(n_samples).astype(np.float64)
    spectrum = np.fft.rfft(torque * window)
    power: NDArray[np.float64] = (np.abs(spectrum) ** 2).astype(np.float64)
    if n_samples % 2 == 0:
        if power.shape[0] > 2:
            power[1:-1] *= 2.0
    elif power.shape[0] > 1:
        power[1:] *= 2.0

    total_power = float(np.sum(power))
    if total_power <= 1.0e-30:
        return 0.0
    freqs: NDArray[np.float64] = np.fft.rfftfreq(n_samples, d=1.0 / sample_rate_hz).astype(
        np.float64
    )
    hf_power = float(np.sum(power[freqs > cutoff_hz]))
    return float(hf_power / total_power)


@register_gate(
    name="physics.jbeam_2000hz_stability",
    domain=DOMAIN,
    description=(
        "Audits soft-body mass-spring-damper graph integrity, 2000 Hz explicit Verlet "
        "and nodal Gershgorin stability bounds, and FFB clipping/rattle spectra."
    ),
    source_repos=("beamng-jbeam-stability-verifier",),
)
def check_jbeam_2000hz_stability(params: dict[str, Any], _base_dir: Path) -> GateReport:
    """Checks explicit 2000 Hz mass-spring-damper stability and sim-racing FFB quality."""
    gate_name = "physics.jbeam_2000hz_stability"
    raw_nodes = params.get("nodes")
    raw_beams = params.get("beams")
    nodes_list: list[Any] = (
        _default_jbeam_nodes()
        if raw_nodes is None
        else _ensure_sequence_not_scalar_container(raw_nodes, "nodes")
    )
    beams_list: list[Any] = (
        _default_jbeam_beams()
        if raw_beams is None
        else _ensure_sequence_not_scalar_container(raw_beams, "beams")
    )

    dt_s = float(params.get("dt_s", 0.0005))
    ffb_clip_limit_nm = float(params.get("ffb_clip_limit_nm", 8.0))
    sample_rate_hz = float(params.get("sample_rate_hz", 500.0))
    max_clip_ratio = float(params.get("max_clip_ratio", 0.10))
    max_hf_rattle_ratio = float(params.get("max_hf_rattle_ratio", 0.20))

    findings: list[Finding] = []
    if (
        not math.isfinite(dt_s)
        or dt_s <= 0.0
        or not math.isfinite(ffb_clip_limit_nm)
        or not math.isfinite(sample_rate_hz)
        or not math.isfinite(max_clip_ratio)
        or max_clip_ratio < 0.0
        or not math.isfinite(max_hf_rattle_ratio)
        or max_hf_rattle_ratio < 0.0
    ):
        findings.append(
            Finding(
                code="JBEAM_INVALID_TIMESTEP",
                severity=Severity.ERROR,
                message=(
                    f"Integration timestep dt_s ({dt_s:g}) must be finite and strictly positive, "
                    f"and FFB thresholds must be finite and non-negative."
                ),
                subject="dt_s",
                measured=dt_s if math.isfinite(dt_s) else "non-finite",
                threshold=0.0,
                remediation=(
                    "Set finite dt_s > 0 (for example 0.0005 for 2000 Hz explicit physics)."
                ),
            )
        )
        return GateReport(
            gate_name=gate_name,
            domain=DOMAIN,
            verdict=Verdict.FAIL,
            summary="Invalid or non-finite physics timestep or FFB parameters.",
            metrics={"dt_s": dt_s if math.isfinite(dt_s) else -1.0},
            findings=tuple(findings),
        )

    if not nodes_list:
        findings.append(
            Finding(
                code="JBEAM_EMPTY_GRAPH",
                severity=Severity.ERROR,
                message="JBeam structure contains zero nodes.",
                subject="nodes",
                remediation="Provide at least one mass node and connecting beams.",
            )
        )
        return GateReport(
            gate_name=gate_name,
            domain=DOMAIN,
            verdict=Verdict.FAIL,
            summary="Empty JBeam node graph.",
            metrics={"num_nodes": 0, "num_beams": len(beams_list)},
            findings=tuple(findings),
        )

    node_masses: dict[str, float] = {}
    node_degree: dict[str, int] = {}
    nodal_stiffness_sum: dict[str, float] = {}

    for node_idx, node in enumerate(nodes_list):
        if not isinstance(node, dict):
            findings.append(
                Finding(
                    code="JBEAM_MALFORMED_NODE",
                    severity=Severity.ERROR,
                    message=f"Node entry at index {node_idx} must be a JSON object/dict.",
                    subject=f"nodes[{node_idx}]",
                    remediation="Represent each JBeam node as a dict with 'id' and 'mass_kg'.",
                )
            )
            continue
        node_id = str(node.get("id", "")).strip()
        mass_kg = float(node.get("mass_kg", 0.0))
        if not node_id:
            findings.append(
                Finding(
                    code="JBEAM_MISSING_NODE_ID",
                    severity=Severity.ERROR,
                    message="Encountered node definition with an empty identifier.",
                    subject="nodes",
                    remediation="Assign a unique non-empty string id to every node.",
                )
            )
            continue
        if node_id in node_masses:
            findings.append(
                Finding(
                    code="JBEAM_DUPLICATE_NODE_ID",
                    severity=Severity.ERROR,
                    message=f"Duplicate node id '{node_id}' in JBeam structure.",
                    subject=node_id,
                    remediation="Deduplicate node declarations so each id appears once.",
                )
            )
            continue
        if not math.isfinite(mass_kg) or mass_kg <= 0.0:
            findings.append(
                Finding(
                    code="JBEAM_NONPOSITIVE_NODE_MASS",
                    severity=Severity.ERROR,
                    message=f"Node '{node_id}' has non-positive mass_kg={mass_kg:g}.",
                    subject=node_id,
                    measured=mass_kg if math.isfinite(mass_kg) else "non-finite",
                    threshold=0.0,
                    remediation="Assign strictly positive nodal mass_kg > 0.",
                )
            )
        node_masses[node_id] = mass_kg if math.isfinite(mass_kg) else 0.0
        node_degree[node_id] = 0
        nodal_stiffness_sum[node_id] = 0.0

    seen_beams: set[tuple[str, str]] = set()
    max_pairwise_omega_dt = 0.0
    max_coupled_bound = 0.0

    for idx, beam in enumerate(beams_list):
        if not isinstance(beam, dict):
            findings.append(
                Finding(
                    code="JBEAM_MALFORMED_BEAM",
                    severity=Severity.ERROR,
                    message=f"Beam entry at index {idx} must be a JSON object/dict.",
                    subject=f"beams[{idx}]",
                    remediation=(
                        "Represent each JBeam beam as a dict with 'n1', 'n2', 'spring', 'damp'."
                    ),
                )
            )
            continue
        n1 = str(beam.get("n1", "")).strip()
        n2 = str(beam.get("n2", "")).strip()
        spring = float(beam.get("spring", 0.0))
        damp = float(beam.get("damp", 0.0))
        beam_label = f"beam[{idx}]({n1}-{n2})"

        if n1 == n2:
            findings.append(
                Finding(
                    code="JBEAM_SELF_LOOP_BEAM",
                    severity=Severity.ERROR,
                    message=f"Self-loop beam '{beam_label}' connects node '{n1}' to itself.",
                    subject=beam_label,
                    remediation="Remove self-loop beams where n1 == n2.",
                )
            )
            continue

        if n1 not in node_masses or n2 not in node_masses:
            missing = n1 if n1 not in node_masses else n2
            findings.append(
                Finding(
                    code="JBEAM_DANGLING_BEAM_ENDPOINT",
                    severity=Severity.ERROR,
                    message=(f"Beam '{beam_label}' references undefined node '{missing}'."),
                    subject=beam_label,
                    remediation="Declare all referenced endpoint nodes or remove broken beams.",
                )
            )
            continue

        pair_key = (n1, n2) if n1 < n2 else (n2, n1)
        if pair_key in seen_beams:
            findings.append(
                Finding(
                    code="JBEAM_DUPLICATE_BEAM",
                    severity=Severity.ERROR,
                    message=f"Duplicate parallel beam between '{pair_key[0]}' and '{pair_key[1]}'.",
                    subject=beam_label,
                    remediation="Merge duplicate beams into a single spring-damper element.",
                )
            )
            continue
        seen_beams.add(pair_key)

        node_degree[n1] += 1
        node_degree[n2] += 1

        if not math.isfinite(spring) or not math.isfinite(damp) or spring < 0.0 or damp < 0.0:
            findings.append(
                Finding(
                    code="JBEAM_NEGATIVE_BEAM_PARAM",
                    severity=Severity.ERROR,
                    message=(
                        f"Beam '{beam_label}' has non-finite or negative "
                        f"spring={spring:g} or damp={damp:g}."
                    ),
                    subject=beam_label,
                    remediation="Use finite non-negative spring stiffness and viscous damping.",
                )
            )
            continue

        nodal_stiffness_sum[n1] += spring
        nodal_stiffness_sum[n2] += spring

        m1 = node_masses[n1]
        m2 = node_masses[n2]
        if m1 <= 0.0 or m2 <= 0.0:
            continue

        m_eff = (m1 * m2) / (m1 + m2)
        omega_n = math.sqrt(spring / m_eff)
        omega_dt = omega_n * dt_s
        coupled_val = (omega_dt * omega_dt) + 2.0 * (damp / m_eff) * dt_s

        max_pairwise_omega_dt = max(max_pairwise_omega_dt, omega_dt)
        max_coupled_bound = max(max_coupled_bound, coupled_val)

        if omega_dt >= 2.0:
            max_safe_k = (4.0 / (dt_s * dt_s)) * m_eff
            findings.append(
                Finding(
                    code="JBEAM_VERLET_PAIRWISE_UNSTABLE",
                    severity=Severity.ERROR,
                    message=(
                        f"Beam '{beam_label}' exceeds explicit Verlet limit: "
                        f"omega_n*dt={omega_dt:.4f} >= 2.0 (m_eff={m_eff:.3f} kg)."
                    ),
                    subject=beam_label,
                    measured=round(omega_dt, 6),
                    threshold=2.0,
                    remediation=(
                        f"Lower beamSpring below {max_safe_k:.1f} N/m or increase endpoint mass."
                    ),
                )
            )

        if coupled_val >= 4.0:
            max_safe_c = max(0.0, (4.0 - omega_dt * omega_dt) * m_eff / (2.0 * dt_s))
            findings.append(
                Finding(
                    code="JBEAM_COUPLED_DAMPER_UNSTABLE",
                    severity=Severity.ERROR,
                    message=(
                        f"Beam '{beam_label}' violates coupled spring-damper explicit stability: "
                        f"(omega_n*dt)^2 + 2*(c/m_eff)*dt = {coupled_val:.4f} >= 4.0."
                    ),
                    subject=beam_label,
                    measured=round(coupled_val, 6),
                    threshold=4.0,
                    remediation=(
                        f"Reduce beamDamp below {max_safe_c:.1f} N*s/m or lower beamSpring."
                    ),
                )
            )

    if len(node_masses) > 1 or len(beams_list) == 0:
        for node_id, deg in node_degree.items():
            if deg == 0:
                findings.append(
                    Finding(
                        code="JBEAM_DANGLING_NODE",
                        severity=Severity.ERROR,
                        message=f"Node '{node_id}' is isolated with zero connected beams.",
                        subject=node_id,
                        measured=0,
                        threshold=1,
                        remediation="Connect isolated node to chassis beams or remove it.",
                    )
                )

    max_gershgorin_omega_dt = 0.0
    for node_id, mass_kg in node_masses.items():
        if mass_kg <= 0.0:
            continue
        k_sum = nodal_stiffness_sum[node_id]
        gershgorin_omega_dt = math.sqrt(2.0 * k_sum / mass_kg) * dt_s
        max_gershgorin_omega_dt = max(max_gershgorin_omega_dt, gershgorin_omega_dt)
        if gershgorin_omega_dt >= 2.0:
            min_safe_mass = (0.5 * k_sum * dt_s * dt_s) * 1.05
            findings.append(
                Finding(
                    code="JBEAM_GERSHGORIN_NODAL_UNSTABLE",
                    severity=Severity.ERROR,
                    message=(
                        f"Node '{node_id}' violates multi-beam nodal Gershgorin bound: "
                        f"sqrt(2*sum(k_ij)/m_i)*dt = {gershgorin_omega_dt:.4f} >= 2.0 "
                        f"(incident sum_k={k_sum:.1f} N/m, mass={mass_kg:.3f} kg)."
                    ),
                    subject=node_id,
                    measured=round(gershgorin_omega_dt, 6),
                    threshold=2.0,
                    remediation=(
                        f"Increase node '{node_id}' mass above {min_safe_mass:.3f} kg "
                        f"or soften incident spoke springs."
                    ),
                )
            )

    metrics: dict[str, float | int | str | bool] = {
        "num_nodes": len(node_masses),
        "num_beams": len(beams_list),
        "dt_s": dt_s,
        "physics_rate_hz": round(1.0 / dt_s, 3),
        "max_pairwise_omega_dt": max_pairwise_omega_dt,
        "max_coupled_bound": max_coupled_bound,
        "max_gershgorin_omega_dt": max_gershgorin_omega_dt,
    }

    raw_ffb = params.get("ffb_torque_nm")
    if raw_ffb is not None:
        torque_arr: NDArray[np.float64] = np.asarray(
            _coerce_1d_float_list(raw_ffb, "ffb_torque_nm"),
            dtype=np.float64,
        )
        if not np.all(np.isfinite(torque_arr)) or sample_rate_hz <= 0.0:
            findings.append(
                Finding(
                    code="JBEAM_NONFINITE_FFB",
                    severity=Severity.ERROR,
                    message=("Steering FFB torque trace must be finite and sample_rate_hz > 0."),
                    subject="ffb_torque_nm",
                    remediation=(
                        "Remove NaN/Inf samples from ffb_torque_nm and set sample_rate_hz > 0."
                    ),
                )
            )
        elif torque_arr.size > 0 and ffb_clip_limit_nm > 0.0:
            clip_ratio = float(np.mean(np.abs(torque_arr) >= ffb_clip_limit_nm))
            hf_rattle_ratio = _ffb_rattle_energy_ratio(
                torque_arr,
                sample_rate_hz=sample_rate_hz,
                cutoff_hz=35.0,
            )
            metrics["ffb_samples"] = int(torque_arr.size)
            metrics["ffb_clip_ratio"] = clip_ratio
            metrics["ffb_hf_rattle_ratio"] = hf_rattle_ratio

            if clip_ratio > max_clip_ratio:
                findings.append(
                    Finding(
                        code="JBEAM_FFB_CLIPPING_EXCESS",
                        severity=Severity.ERROR,
                        message=(
                            f"Steering FFB torque clipped on {clip_ratio:.2%} of samples "
                            f"(>= {ffb_clip_limit_nm:g} Nm), exceeding {max_clip_ratio:.2%}."
                        ),
                        subject="ffb_torque_nm",
                        measured=round(clip_ratio, 6),
                        threshold=max_clip_ratio,
                        remediation=(
                            "Reduce FFB gain or steering rack arm amplification so cornering "
                            "detail stays inside wheel base torque limits."
                        ),
                    )
                )

            if hf_rattle_ratio > max_hf_rattle_ratio:
                findings.append(
                    Finding(
                        code="JBEAM_FFB_HIGH_FREQ_RATTLE",
                        severity=Severity.ERROR,
                        message=(
                            f"High-frequency (>35 Hz) wheel-rattle spectral energy ratio "
                            f"{hf_rattle_ratio:.2%} exceeds max_hf_rattle_ratio "
                            f"{max_hf_rattle_ratio:.2%}."
                        ),
                        subject="ffb_torque_nm",
                        measured=round(hf_rattle_ratio, 6),
                        threshold=max_hf_rattle_ratio,
                        remediation=(
                            "Add tie-rod damping or low-pass FFB filtering and check steering "
                            "subframe nodal Gershgorin margin."
                        ),
                    )
                )

    verdict = Verdict.FAIL if findings else Verdict.PASS
    summary = (
        f"JBeam 2000 Hz verification failed with {len(findings)} violation(s) "
        f"(max Gershgorin={max_gershgorin_omega_dt:.3f}, max Verlet={max_pairwise_omega_dt:.3f})."
        if findings
        else (
            f"JBeam graph stable at {1.0 / dt_s:.0f} Hz "
            f"(max Gershgorin={max_gershgorin_omega_dt:.3f} < 2.0, "
            f"max coupled={max_coupled_bound:.3f} < 4.0)."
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


def _ols_slope_intercept(
    x_vals: NDArray[np.float64],
    y_vals: NDArray[np.float64],
) -> tuple[float, float]:
    """Computes centered ordinary least squares `(slope, intercept)`."""
    x_mean = float(np.mean(x_vals))
    y_mean = float(np.mean(y_vals))
    dx = x_vals - x_mean
    denom = float(np.dot(dx, dx))
    if denom <= 1.0e-30:
        return 0.0, y_mean
    slope = float(np.dot(dx, y_vals - y_mean) / denom)
    intercept = float(y_mean - slope * x_mean)
    return slope, intercept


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


def _default_symplectic_energies() -> list[float]:
    return [float(1.0 + 0.002 * math.sin(0.5 * idx)) for idx in range(64)]


@register_gate(
    name="physics.symplectic_energy",
    domain=DOMAIN,
    description=(
        "Separates bounded symplectic shadow-Hamiltonian energy oscillation from "
        "secular Hamiltonian energy injection or dissipation across long rollouts."
    ),
    source_repos=("Genesis-World", "PhiFlow", "diffrax"),
)
def check_symplectic_energy(params: dict[str, Any], _base_dir: Path) -> GateReport:
    """Audit Hamiltonian energy trace for secular linear drift slope and relative excursion."""
    gate_name = "physics.symplectic_energy"
    raw_energies = params.get("energies")
    dt = float(params.get("dt", 0.01))
    max_rel_drift = float(params.get("max_rel_drift", 0.02))
    max_secular_slope_per_step = float(params.get("max_secular_slope_per_step", 1.0e-4))

    energies_list = (
        _default_symplectic_energies()
        if raw_energies is None
        else _coerce_1d_float_list(raw_energies, "energies")
    )

    if (
        not math.isfinite(dt)
        or dt <= 0.0
        or not math.isfinite(max_rel_drift)
        or max_rel_drift < 0.0
        or not math.isfinite(max_secular_slope_per_step)
        or max_secular_slope_per_step < 0.0
        or any(not math.isfinite(val) for val in energies_list)
    ):
        finding = Finding(
            code="SYMPLECTIC_INVALID_PARAMETERS",
            severity=Severity.ERROR,
            message="Hamiltonian energies and thresholds must be finite with dt > 0.",
            subject="energies",
            remediation="Pass finite rollout energies, dt > 0, and non-negative drift limits.",
        )
        return GateReport(
            gate_name=gate_name,
            domain=DOMAIN,
            verdict=Verdict.FAIL,
            summary="Non-finite Hamiltonian energy trace or invalid timestep/thresholds.",
            metrics={"num_steps": len(energies_list)},
            findings=(finding,),
        )

    n_steps = len(energies_list)
    if n_steps < 4:
        finding = Finding(
            code="SYMPLECTIC_SHORT_TRACE",
            severity=Severity.WARNING,
            message=(
                f"Need at least 4 rollout energy steps to separate secular slope (got {n_steps})."
            ),
            subject="energies",
            measured=n_steps,
            threshold=4,
            remediation="Record >= 4 Hamiltonian energy samples along the trajectory.",
        )
        return GateReport(
            gate_name=gate_name,
            domain=DOMAIN,
            verdict=Verdict.INSUFFICIENT_POWER,
            summary=(
                f"Rollout trace length {n_steps} is too short to estimate secular energy slope."
            ),
            metrics={"num_steps": n_steps, "dt": dt},
            findings=(finding,),
        )

    e_arr = np.asarray(energies_list, dtype=np.float64)
    e0 = float(e_arr[0])
    e_final = float(e_arr[-1])
    energy_scale = max(abs(e0), float(np.sqrt(np.mean(e_arr * e_arr))), 1.0e-12)

    step_idx = np.arange(n_steps, dtype=np.float64)
    raw_slope, raw_intercept = _ols_slope_intercept(step_idx, e_arr)
    secular_slope_per_step = float(raw_slope / energy_scale)
    secular_slope_per_sec = float(secular_slope_per_step / dt)
    secular_total_rel_shift = float(abs(raw_slope * (n_steps - 1)) / energy_scale)

    fitted = raw_intercept + raw_slope * step_idx
    oscillatory_rms_rel = float(np.sqrt(np.mean((e_arr - fitted) ** 2)) / energy_scale)
    observed_max_rel_drift = float(np.max(np.abs(e_arr - e0)) / energy_scale)

    metrics: dict[str, float | int | str | bool] = {
        "num_steps": n_steps,
        "dt": dt,
        "initial_energy": round(e0, 10),
        "final_energy": round(e_final, 10),
        "observed_max_rel_drift": round(observed_max_rel_drift, 10),
        "secular_slope_per_step": round(secular_slope_per_step, 10),
        "secular_slope_per_sec": round(secular_slope_per_sec, 10),
        "secular_total_rel_shift": round(secular_total_rel_shift, 10),
        "oscillatory_rms_rel": round(oscillatory_rms_rel, 10),
        "max_rel_drift": max_rel_drift,
        "max_secular_slope_per_step": max_secular_slope_per_step,
    }

    findings: list[Finding] = []
    if abs(secular_slope_per_step) > max_secular_slope_per_step:
        findings.append(
            Finding(
                code="SYMPLECTIC_SECULAR_ENERGY_DRIFT",
                severity=Severity.ERROR,
                message=(
                    f"Secular Hamiltonian energy slope {secular_slope_per_step:+.4e}/step "
                    f"exceeds +/-{max_secular_slope_per_step:.4e}/step "
                    f"(net linear shift={secular_total_rel_shift:.4f}, "
                    f"oscillatory RMS={oscillatory_rms_rel:.4e})."
                ),
                subject="energies",
                measured=round(abs(secular_slope_per_step), 10),
                threshold=max_secular_slope_per_step,
                remediation=(
                    "Switch from non-symplectic explicit Euler/RK updates or stiff penalty "
                    "impulses to velocity-Verlet, Stormer-Verlet, or implicit midpoint integration."
                ),
            )
        )

    if observed_max_rel_drift > max_rel_drift:
        findings.append(
            Finding(
                code="SYMPLECTIC_ENERGY_EXCURSION_EXCEEDED",
                severity=Severity.ERROR,
                message=(
                    f"Peak relative Hamiltonian excursion {observed_max_rel_drift:.4f} exceeds "
                    f"max_rel_drift {max_rel_drift:.4f}."
                ),
                subject="energies",
                measured=round(observed_max_rel_drift, 10),
                threshold=max_rel_drift,
                remediation="Reduce integration timestep dt or resolve stiff contact penetrations.",
            )
        )

    verdict = Verdict.FAIL if findings else Verdict.PASS
    return GateReport(
        gate_name=gate_name,
        domain=DOMAIN,
        verdict=verdict,
        summary=(
            f"Hamiltonian trace ({n_steps} steps): max_rel_drift={observed_max_rel_drift:.3e}, "
            f"secular_slope={secular_slope_per_step:+.3e}/step."
        ),
        metrics=metrics,
        findings=tuple(findings),
    )
