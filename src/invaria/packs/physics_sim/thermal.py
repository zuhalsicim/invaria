# Copyright 2026 Zuhal Karadavut
# SPDX-License-Identifier: Apache-2.0
"""1D steady-state heat conservation gate and certified exact solver fallback."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict

from invaria.core.models import Finding, GateReport, Severity, Verdict
from invaria.core.registry import register_gate
from invaria.packs.physics_sim._common import DOMAIN, _coerce_1d_float_list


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
