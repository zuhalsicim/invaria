# Copyright 2026 Zuhal Karadavut
# SPDX-License-Identifier: Apache-2.0
"""Symplectic shadow-Hamiltonian energy drift and PDE refinement helpers."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np

from invaria.core.models import Finding, GateReport, Severity, Verdict
from invaria.core.registry import register_gate
from invaria.packs.physics_sim._common import (
    DOMAIN,
    _coerce_1d_float_list,
    _ols_slope_intercept,
)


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
