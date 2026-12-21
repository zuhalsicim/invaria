# Copyright 2026 Zuhal Karadavut
# SPDX-License-Identifier: Apache-2.0
"""Genesis AI physics rollout verifier (symplectic energy, mesh tunneling, and contact adjoints)."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np

from invaria.core.array_io import as_f64_array
from invaria.core.models import Finding, GateReport, Severity, Verdict
from invaria.packs.physics_sim import check_symplectic_energy


def audit_rollout(
    energies: Any,
    positions: Any,
    *,
    dt: float = 0.002,
    jvp_dot_u: float | Any | None = None,
    v_dot_vjp: float | Any | None = None,
    min_z: float | None = None,
    max_energy_drift: float = 0.02,
    max_secular_slope: float = 1.0e-4,
    max_step_displacement: float | None = None,
    adj_rtol: float = 1.0e-4,
) -> GateReport:
    """Audit Genesis rollouts for energy drift, mesh tunneling, and contact adjoint duality."""
    gate_name = "adapters.genesis_rollout"
    domain = "physics_sim"

    e_arr = as_f64_array(energies)
    pos_arr = as_f64_array(positions)

    if (
        e_arr.ndim != 1
        or pos_arr.ndim < 2
        or pos_arr.shape[0] != e_arr.shape[0]
        or pos_arr.shape[-1] != 3
        or not np.all(np.isfinite(pos_arr))
    ):
        finding = Finding(
            code="GENESIS_INVALID_TRAJECTORY",
            severity=Severity.ERROR,
            message=(
                f"Expected finite 1D energies (T,) and 3D positions (T, ..., 3); got "
                f"energies={e_arr.shape}, positions={pos_arr.shape}."
            ),
            subject="positions",
            remediation=(
                "Pass aligned (T,) Hamiltonian energies and finite (T, ..., 3) coordinates."
            ),
        )
        return GateReport(
            gate_name=gate_name,
            domain=domain,
            verdict=Verdict.FAIL,
            summary="Invalid or non-finite Genesis trajectory shapes.",
            findings=(finding,),
        )

    symp_rep = check_symplectic_energy(
        {
            "energies": e_arr,
            "dt": dt,
            "max_rel_drift": max_energy_drift,
            "max_secular_slope_per_step": max_secular_slope,
        },
        Path.cwd(),
    )

    findings = list(symp_rep.findings)
    verdicts = [symp_rep.verdict]
    metrics = dict(symp_rep.metrics)

    # 2. Single-precision ground/mesh tunneling & CCD step-jump audit (#4120)
    z_coords = pos_arr[..., 2]
    obs_min_z = float(np.min(z_coords))
    metrics["min_observed_z"] = round(obs_min_z, 8)

    if min_z is not None and obs_min_z < float(min_z) - 1.0e-6:
        penetration = float(min_z) - obs_min_z
        verdicts.append(Verdict.FAIL)
        findings.append(
            Finding(
                code="GENESIS_MESH_TUNNELING_DETECTED",
                severity=Severity.ERROR,
                message=(
                    f"Trajectory tunneled below collision plane min_z={min_z:.5f} "
                    f"(min_observed_z={obs_min_z:.5f}, penetration={penetration:.5e})."
                ),
                subject="positions[..., 2]",
                measured=round(obs_min_z, 8),
                threshold=min_z,
                remediation=(
                    "Enable swept continuous collision detection (CCD) or double-precision "
                    "triangle intersection predicates for thin/fast contacts."
                ),
            )
        )

    max_obs_step = 0.0
    if pos_arr.shape[0] >= 2:
        step_vecs = np.diff(pos_arr, axis=0)
        step_dists = np.linalg.norm(step_vecs, axis=-1)
        max_obs_step = float(np.max(step_dists))
        if max_step_displacement is not None and max_obs_step > max_step_displacement:
            verdicts.append(Verdict.FAIL)
            findings.append(
                Finding(
                    code="GENESIS_STEP_TELEPORT_SPIKE",
                    severity=Severity.ERROR,
                    message=(
                        f"Single-step displacement {max_obs_step:.5f} exceeds "
                        f"max_step_displacement {max_step_displacement:.5f}."
                    ),
                    subject="positions",
                    measured=round(max_obs_step, 8),
                    threshold=max_step_displacement,
                    remediation="Clamp penalty contact recovery velocity and reduce dt.",
                )
            )
    metrics["max_step_displacement_observed"] = round(max_obs_step, 8)

    # 3. Contact solver forward/backward adjoint duality (#3896)
    if (jvp_dot_u is None) != (v_dot_vjp is None):
        verdicts.append(Verdict.FAIL)
        findings.append(
            Finding(
                code="GENESIS_CONTACT_ADJOINT_MISMATCH",
                severity=Severity.ERROR,
                message="Both jvp_dot_u and v_dot_vjp must be provided together for adjoint check.",
                subject="contact_adjoints",
                remediation="Pass matching scalar inner products <JVP(v), u> and <v, VJP(u)>.",
            )
        )
    elif jvp_dot_u is not None and v_dot_vjp is not None:
        lhs_arr = as_f64_array(jvp_dot_u)
        rhs_arr = as_f64_array(v_dot_vjp)
        lhs_val = float(np.sum(lhs_arr))
        rhs_val = float(np.sum(rhs_arr))
        adj_denom = max(abs(lhs_val), abs(rhs_val), 1.0e-12)
        adj_rel = (
            abs(lhs_val - rhs_val) / adj_denom
            if (math.isfinite(lhs_val) and math.isfinite(rhs_val))
            else math.inf
        )
        metrics["contact_adjoint_rel_error"] = (
            round(adj_rel, 10) if math.isfinite(adj_rel) else -1.0
        )
        if not math.isfinite(adj_rel) or adj_rel > adj_rtol:
            verdicts.append(Verdict.FAIL)
            findings.append(
                Finding(
                    code="GENESIS_CONTACT_ADJOINT_MISMATCH",
                    severity=Severity.ERROR,
                    message=(
                        f"Differentiable contact JVP/VJP inner products diverged: "
                        f"<JVP(v), u>={lhs_val:.6e} vs <v, VJP(u)>={rhs_val:.6e} "
                        f"(rel_err={adj_rel:.3e} > {adj_rtol:.3e})."
                    ),
                    subject="contact_adjoints",
                    measured=round(adj_rel, 10) if math.isfinite(adj_rel) else "non-finite",
                    threshold=adj_rtol,
                    remediation=(
                        "Include implicit contact normal/friction Jacobian terms in backward "
                        "custom VJP solver."
                    ),
                )
            )

    final_verdict = (
        Verdict.FAIL
        if Verdict.FAIL in verdicts
        else Verdict.HOLD
        if Verdict.HOLD in verdicts
        else Verdict.INSUFFICIENT_POWER
        if Verdict.INSUFFICIENT_POWER in verdicts
        else Verdict.PASS
    )
    return GateReport(
        gate_name=gate_name,
        domain=domain,
        verdict=final_verdict,
        summary=(
            f"Genesis rollout ({e_arr.shape[0]} steps): verdict={final_verdict.value}, "
            f"min_z={obs_min_z:.4f}, findings={len(findings)}."
        ),
        metrics=metrics,
        findings=tuple(findings),
    )
