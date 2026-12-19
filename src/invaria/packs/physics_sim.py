"""Physical conservation, 2000 Hz soft-body Verlet/FFB stability, and degradation drift gates."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict

from invaria.core.models import Finding, GateReport, Severity, Verdict
from invaria.core.registry import register_gate

DOMAIN = "physics_sim"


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

    if conductivity <= 0.0 or dx <= 0.0:
        finding = Finding(
            code="THERMAL_INVALID_PARAMETERS",
            severity=Severity.ERROR,
            message=(
                f"Thermal conductivity ({conductivity:g}) and grid spacing dx ({dx:g}) "
                f"must both be strictly positive."
            ),
            subject="conductivity",
            remediation="Specify conductivity > 0 and dx > 0.",
        )
        err_report = GateReport(
            gate_name=gate_name,
            domain=DOMAIN,
            verdict=Verdict.FAIL,
            summary="Invalid non-positive thermal conductivity or grid spacing.",
            metrics={"conductivity": conductivity, "dx": dx},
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
        temps_list = [float(val) for val in raw_temps]
        sources_list = [10.0] * len(temps_list)
    elif raw_temps is None and raw_sources is not None:
        sources_list = [float(val) for val in raw_sources]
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
        temps_list = [float(val) for val in raw_temps]
        sources_list = [float(val) for val in raw_sources]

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
    nodes_list: list[dict[str, Any]] = (
        _default_jbeam_nodes() if raw_nodes is None else list(raw_nodes)
    )
    beams_list: list[dict[str, Any]] = (
        _default_jbeam_beams() if raw_beams is None else list(raw_beams)
    )

    dt_s = float(params.get("dt_s", 0.0005))
    ffb_clip_limit_nm = float(params.get("ffb_clip_limit_nm", 8.0))
    sample_rate_hz = float(params.get("sample_rate_hz", 500.0))
    max_clip_ratio = float(params.get("max_clip_ratio", 0.10))
    max_hf_rattle_ratio = float(params.get("max_hf_rattle_ratio", 0.20))

    findings: list[Finding] = []
    if dt_s <= 0.0:
        findings.append(
            Finding(
                code="JBEAM_INVALID_TIMESTEP",
                severity=Severity.ERROR,
                message=f"Integration timestep dt_s ({dt_s:g}) must be strictly positive.",
                subject="dt_s",
                measured=dt_s,
                threshold=0.0,
                remediation="Set dt_s > 0 (for example 0.0005 for 2000 Hz explicit physics).",
            )
        )
        return GateReport(
            gate_name=gate_name,
            domain=DOMAIN,
            verdict=Verdict.FAIL,
            summary="Invalid non-positive physics timestep.",
            metrics={"dt_s": dt_s},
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

    for node in nodes_list:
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
                    measured=mass_kg,
                    threshold=0.0,
                    remediation="Assign strictly positive nodal mass_kg > 0.",
                )
            )
        node_masses[node_id] = mass_kg
        node_degree[node_id] = 0
        nodal_stiffness_sum[node_id] = 0.0

    seen_beams: set[tuple[str, str]] = set()
    max_pairwise_omega_dt = 0.0
    max_coupled_bound = 0.0

    for idx, beam in enumerate(beams_list):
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

        if spring < 0.0 or damp < 0.0:
            findings.append(
                Finding(
                    code="JBEAM_NEGATIVE_BEAM_PARAM",
                    severity=Severity.ERROR,
                    message=(
                        f"Beam '{beam_label}' has negative spring={spring:g} or damp={damp:g}."
                    ),
                    subject=beam_label,
                    remediation="Use non-negative spring stiffness and viscous damping.",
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
            [float(val) for val in raw_ffb],
            dtype=np.float64,
        )
        if torque_arr.size > 0 and ffb_clip_limit_nm > 0.0:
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
        else [float(val) for val in raw_cycles]
    )
    caps_list = (
        [2.0 - 0.004 * c for c in cycles_list]
        if raw_caps is None
        else [float(val) for val in raw_caps]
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
