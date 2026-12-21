# Copyright 2026 Zuhal Karadavut
# SPDX-License-Identifier: Apache-2.0
"""2000 Hz explicit-Verlet JBeam structural and Gershgorin nodal stability gate."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from invaria.core.models import Finding, GateReport, Severity, Verdict
from invaria.core.registry import register_gate
from invaria.packs.physics_sim._common import (
    DOMAIN,
    _coerce_1d_float_list,
    _ensure_sequence_not_scalar_container,
)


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
