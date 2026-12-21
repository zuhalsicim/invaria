# Copyright 2026 Zuhal Karadavut
# SPDX-License-Identifier: Apache-2.0
"""Unit and conservation-law tests for `invaria.packs.physics_sim`."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

import invaria
from invaria.core.models import Severity, Verdict
from invaria.core.registry import _REGISTRY, ensure_builtin_packs_loaded
from invaria.packs import physics_sim

ensure_builtin_packs_loaded()
physics_mod = physics_sim


def test_physics_sim_gates_registered_metadata() -> None:
    expected = {
        "physics.thermal_conservation": (
            "cooling-surrogate",
            "thermal-conservation-env",
            "sim-tools-mcp",
        ),
        "physics.jbeam_2000hz_stability": ("beamng-jbeam-stability-verifier",),
        "physics.degradation_window_drift": ("battery-fade-explorer",),
    }
    for gate_name, repos in expected.items():
        assert gate_name in _REGISTRY
        spec = _REGISTRY[gate_name]
        assert spec.domain == "physics_sim"
        assert spec.source_repos == repos


def test_thermal_conservation_passes_exact_steady_state(tmp_path: Path) -> None:
    default_report = physics_mod.check_thermal_conservation({}, tmp_path)
    assert default_report.verdict == Verdict.PASS
    assert default_report.findings == ()
    assert default_report.metrics["fallback_triggered"] is False

    # Explicit 3-cell steady-state solution for -1*(T_{i-1} - 2*T_i + T_{i+1}) = q_i
    # With t_left=300, t_right=300, T=[315, 325, 315]:
    # cell 0: -(300 - 630 + 325) = 5; cell 1: -(315 - 650 + 315) = 20; cell 2: 5
    report = physics_mod.check_thermal_conservation(
        {
            "temperatures": [315.0, 325.0, 315.0],
            "source_watts": [5.0, 20.0, 5.0],
            "conductivity": 1.0,
            "dx": 1.0,
            "t_left": 300.0,
            "t_right": 300.0,
            "max_energy_imbalance_rel": 0.02,
        },
        tmp_path,
    )
    assert report.verdict == Verdict.PASS
    assert report.findings == ()
    assert float(report.metrics["global_energy_imbalance_rel"]) < 1.0e-12
    assert float(report.metrics["max_cell_residual"]) < 1.0e-12


def test_thermal_conservation_breach_triggers_exact_fallback_hold(tmp_path: Path) -> None:
    # Quantized/corrupted surrogate under-predicts boundary gradient -> 20% flux deficit
    report = physics_mod.check_thermal_conservation(
        {
            "temperatures": [312.0, 320.0, 312.0],
            "source_watts": [5.0, 20.0, 5.0],
            "conductivity": 1.0,
            "dx": 1.0,
            "t_left": 300.0,
            "t_right": 300.0,
            "max_energy_imbalance_rel": 0.02,
            "fallback_to_exact": True,
        },
        tmp_path,
    )
    assert report.verdict == Verdict.HOLD
    assert report.metrics["fallback_triggered"] is True
    assert float(report.metrics["exact_solver_max_residual"]) < 1.0e-11
    assert len(report.findings) == 1
    assert report.findings[0].code == "THERMAL_CONSERVATION_BREACH"
    assert report.findings[0].severity == Severity.WARNING


def test_thermal_conservation_breach_fails_when_fallback_disabled(tmp_path: Path) -> None:
    report = physics_mod.check_thermal_conservation(
        {
            "temperatures": [312.0, 320.0, 312.0],
            "source_watts": [5.0, 20.0, 5.0],
            "conductivity": 1.0,
            "dx": 1.0,
            "t_left": 300.0,
            "t_right": 300.0,
            "max_energy_imbalance_rel": 0.02,
            "fallback_to_exact": False,
        },
        tmp_path,
    )
    assert report.verdict == Verdict.FAIL
    assert report.metrics["fallback_triggered"] is False
    assert report.findings[0].code == "THERMAL_CONSERVATION_BREACH"
    assert report.findings[0].severity == Severity.ERROR


def test_certified_thermal_predict_helper_rescues_unphysical_surrogate() -> None:
    rescued = physics_mod.certified_thermal_predict(
        temperatures=[310.0, 318.0, 310.0],
        source_watts=[5.0, 20.0, 5.0],
        conductivity=1.0,
        dx=1.0,
        t_left=300.0,
        t_right=300.0,
        max_energy_imbalance_rel=0.02,
        fallback_to_exact=True,
    )
    assert rescued.fallback_triggered is True
    assert rescued.report.verdict == Verdict.HOLD
    assert rescued.exact_solver_max_residual is not None
    assert rescued.exact_solver_max_residual < 1.0e-11
    assert rescued.temperatures == pytest.approx((315.0, 325.0, 315.0), abs=1.0e-9)

    clean = physics_mod.certified_thermal_predict(
        temperatures=[315.0, 325.0, 315.0],
        source_watts=[5.0, 20.0, 5.0],
    )
    assert clean.fallback_triggered is False
    assert clean.report.verdict == Verdict.PASS
    assert clean.temperatures == pytest.approx((315.0, 325.0, 315.0))


def test_jbeam_2000hz_stability_passes_clean_chassis_and_smooth_ffb(tmp_path: Path) -> None:
    sample_rate = 500.0
    ffb = [4.0 * math.sin(2.0 * math.pi * 3.0 * (idx / sample_rate)) for idx in range(500)]
    report = physics_mod.check_jbeam_2000hz_stability(
        {
            "ffb_torque_nm": ffb,
            "ffb_clip_limit_nm": 8.0,
            "sample_rate_hz": sample_rate,
        },
        tmp_path,
    )
    assert report.verdict == Verdict.PASS
    assert report.findings == ()
    assert report.metrics["ffb_clip_ratio"] == 0.0
    assert float(report.metrics["ffb_hf_rattle_ratio"]) < 0.01


def test_jbeam_2000hz_catches_structural_graph_defects(tmp_path: Path) -> None:
    nodes = [
        {"id": "a", "mass_kg": 10.0, "pos": [0.0, 0.0, 0.0]},
        {"id": "b", "mass_kg": 0.0, "pos": [1.0, 0.0, 0.0]},
        {"id": "isolated", "mass_kg": 5.0, "pos": [2.0, 0.0, 0.0]},
    ]
    beams = [
        {"n1": "a", "n2": "a", "spring": 1000.0, "damp": 10.0},
        {"n1": "a", "n2": "b", "spring": 1000.0, "damp": 10.0},
        {"n1": "b", "n2": "a", "spring": 1000.0, "damp": 10.0},
        {"n1": "a", "n2": "ghost", "spring": 1000.0, "damp": 10.0},
    ]
    report = physics_mod.check_jbeam_2000hz_stability(
        {"nodes": nodes, "beams": beams},
        tmp_path,
    )
    assert report.verdict == Verdict.FAIL
    codes = {f.code for f in report.findings}
    assert "JBEAM_NONPOSITIVE_NODE_MASS" in codes
    assert "JBEAM_SELF_LOOP_BEAM" in codes
    assert "JBEAM_DUPLICATE_BEAM" in codes
    assert "JBEAM_DANGLING_BEAM_ENDPOINT" in codes
    assert "JBEAM_DANGLING_NODE" in codes


def test_jbeam_2000hz_catches_nodal_gershgorin_hub_instability_when_pairwise_passes(
    tmp_path: Path,
) -> None:
    # 1 kg hub connected to 8 heavy 100 kg rim nodes with k = 1.2e6 N/m:
    # Pairwise omega_n * dt ~ 0.55 < 2.0 (passes), yet nodal Gershgorin at hub ~ 2.19 >= 2.0
    nodes = [{"id": "hub", "mass_kg": 1.0, "pos": [0.0, 0.0, 0.0]}] + [
        {"id": f"rim_{idx}", "mass_kg": 100.0, "pos": [1.0, float(idx), 0.0]} for idx in range(8)
    ]
    beams = [{"n1": "hub", "n2": f"rim_{idx}", "spring": 1.2e6, "damp": 0.0} for idx in range(8)]
    report = physics_mod.check_jbeam_2000hz_stability(
        {"nodes": nodes, "beams": beams, "dt_s": 0.0005},
        tmp_path,
    )
    assert report.verdict == Verdict.FAIL
    assert float(report.metrics["max_pairwise_omega_dt"]) < 2.0
    assert float(report.metrics["max_gershgorin_omega_dt"]) >= 2.0
    codes = {f.code for f in report.findings}
    assert "JBEAM_GERSHGORIN_NODAL_UNSTABLE" in codes
    assert "JBEAM_VERLET_PAIRWISE_UNSTABLE" not in codes


def test_jbeam_2000hz_catches_verlet_overdamped_and_ffb_clipping_rattle(tmp_path: Path) -> None:
    nodes = [
        {"id": "n1", "mass_kg": 1.0, "pos": [0.0, 0.0, 0.0]},
        {"id": "n2", "mass_kg": 1.0, "pos": [0.5, 0.0, 0.0]},
    ]
    # m_eff = 0.5 kg; k = 1.2e7 -> omega_n*dt = sqrt(2.4e7)*0.0005 = 2.449 >= 2.0
    # damp = 3000 -> coupled bound >> 4.0
    beams = [{"n1": "n1", "n2": "n2", "spring": 1.2e7, "damp": 3000.0}]
    sample_rate = 500.0
    # 95 Hz wheel rattle saturating at +/- 8.5 Nm (> 8.0 Nm clip limit)
    ffb = [8.5 * math.sin(2.0 * math.pi * 95.0 * (idx / sample_rate)) for idx in range(500)]
    report = physics_mod.check_jbeam_2000hz_stability(
        {
            "nodes": nodes,
            "beams": beams,
            "dt_s": 0.0005,
            "ffb_torque_nm": ffb,
            "ffb_clip_limit_nm": 8.0,
            "sample_rate_hz": sample_rate,
            "max_clip_ratio": 0.10,
            "max_hf_rattle_ratio": 0.20,
        },
        tmp_path,
    )
    assert report.verdict == Verdict.FAIL
    codes = {f.code for f in report.findings}
    assert "JBEAM_VERLET_PAIRWISE_UNSTABLE" in codes
    assert "JBEAM_COUPLED_DAMPER_UNSTABLE" in codes
    assert "JBEAM_FFB_CLIPPING_EXCESS" in codes
    assert "JBEAM_FFB_HIGH_FREQ_RATTLE" in codes


def test_degradation_window_drift_passes_consistent_linear_fade(tmp_path: Path) -> None:
    cycles = [float(idx) for idx in range(60)]
    capacities = [2.0 - 0.004 * c for c in cycles]
    report = physics_mod.check_degradation_window_drift(
        {
            "cycle_indices": cycles,
            "capacities": capacities,
            "eol_threshold": 1.4,
            "recent_window": 15,
            "true_eol_cycle": 150.0,
            "max_eol_divergence_cycles": 25.0,
        },
        tmp_path,
    )
    assert report.verdict == Verdict.PASS
    assert report.findings == ()
    assert float(report.metrics["eol_divergence_cycles"]) == pytest.approx(0.0, abs=1.0e-9)


def test_degradation_window_drift_catches_knee_point_acceleration(tmp_path: Path) -> None:
    # Cycles 0..80: slow fade (-0.0025 Ah/cycle, 2.0 -> 1.80 Ah)
    # Cycles 81..100: sharp knee-point fade (-0.015 Ah/cycle, 1.80 -> 1.50 Ah)
    # Recent-window EoL (at 1.40 Ah) is ~106.7 cycles, whereas full-history linear fit > 150 cycles.
    cycles = [float(idx) for idx in range(101)]
    capacities = [(2.0 - 0.0025 * c) if c <= 80.0 else (1.80 - 0.015 * (c - 80.0)) for c in cycles]
    report = physics_mod.check_degradation_window_drift(
        {
            "cycle_indices": cycles,
            "capacities": capacities,
            "eol_threshold": 1.4,
            "recent_window": 15,
            "true_eol_cycle": 106.67,
            "max_eol_divergence_cycles": 25.0,
        },
        tmp_path,
    )
    assert report.verdict == Verdict.FAIL
    assert len(report.findings) == 1
    assert report.findings[0].code == "DEGRADATION_KNEE_DRIFT"
    assert float(report.metrics["full_overestimate_cycles"]) > 40.0
    assert float(report.metrics["recent_pred_eol_cycle"]) == pytest.approx(106.6667, rel=1.0e-3)


def test_gate_physics_symplectic_energy_verlet_vs_secular_euler() -> None:
    oscillating = [1.0 + 0.003 * math.sin(0.6 * k) for k in range(80)]
    pass_rep = invaria.check(
        "physics.symplectic_energy",
        energies=oscillating,
        dt=0.005,
        max_rel_drift=0.01,
        max_secular_slope_per_step=1.0e-4,
    )
    assert pass_rep.verdict == Verdict.PASS

    # Monotonic explicit-Euler secular energy injection (0.04% per step -> 1.56% over 40 steps:
    # peak drift < 0.02 naive band, yet secular slope 4e-4 > 1e-4 catches it)
    secular = [1.0 * (1.0 + 4.0e-4 * k) for k in range(40)]
    fail_rep = invaria.check(
        "physics.symplectic_energy",
        energies=secular,
        dt=0.005,
        max_rel_drift=0.02,
        max_secular_slope_per_step=1.0e-4,
    )
    assert fail_rep.verdict == Verdict.FAIL
    assert any(f.code == "SYMPLECTIC_SECULAR_ENERGY_DRIFT" for f in fail_rep.findings)

    short_rep = invaria.check("physics.symplectic_energy", energies=[1.0, 1.0, 1.0])
    assert short_rep.verdict == Verdict.INSUFFICIENT_POWER


def test_pack2_gershgorin_bound_hamiltonian_drift_pde_order_and_nan_guards(
    tmp_path: Path,
) -> None:
    # Verify nodal Gershgorin bound strictly upper-bounds true max eigenvalue of M^{-1} K.
    masses = np.array([1.2, 35.0, 42.0, 28.0, 50.0], dtype=np.float64)
    edges = [(0, 1, 8.0e5), (0, 2, 9.5e5), (0, 3, 7.0e5), (0, 4, 6.5e5), (1, 2, 3.0e5)]
    n_nodes = len(masses)
    k_mat = np.zeros((n_nodes, n_nodes), dtype=np.float64)
    for i, j, k_val in edges:
        k_mat[i, i] += k_val
        k_mat[j, j] += k_val
        k_mat[i, j] -= k_val
        k_mat[j, i] -= k_val
    dyn_mat = np.diag(1.0 / masses) @ k_mat
    true_omega_max = math.sqrt(float(np.max(np.linalg.eigvals(dyn_mat).real)))

    dt_s = 0.0005
    nodes = [{"id": f"n{idx}", "mass_kg": float(m)} for idx, m in enumerate(masses)]
    beams = [{"n1": f"n{i}", "n2": f"n{j}", "spring": k_val, "damp": 0.0} for i, j, k_val in edges]
    jbeam_rep = physics_sim.check_jbeam_2000hz_stability(
        {"nodes": nodes, "beams": beams, "dt_s": dt_s},
        tmp_path,
    )
    gershgorin_omega = float(jbeam_rep.metrics["max_gershgorin_omega_dt"]) / dt_s
    assert gershgorin_omega >= true_omega_max - 1.0e-9

    # Symplectic velocity-Verlet preserves bounded shadow Hamiltonian while RK4 drifts secularly.
    drift_short = physics_sim.compare_hamiltonian_integrator_drift(omega=2.0, dt_s=0.15, steps=100)
    drift_long = physics_sim.compare_hamiltonian_integrator_drift(
        omega=2.0, dt_s=0.15, steps=20_000
    )
    assert drift_long["verlet_max_rel_drift"] < 0.03
    assert drift_long["verlet_max_rel_drift"] == pytest.approx(
        drift_short["verlet_max_rel_drift"], rel=0.05
    )
    assert drift_long["rk4_final_rel_drift"] > 5.0 * drift_long["verlet_max_rel_drift"]

    # PDE grid-refinement order p = log(e1/e2) / log(h1/h2) and edge cases.
    assert physics_sim.compute_grid_refinement_order(0.04, 0.01, 0.2, 0.1) == pytest.approx(2.0)
    assert physics_sim.compute_grid_refinement_order(0.0, 0.0, 0.2, 0.1) == 0.0
    assert math.isinf(physics_sim.compute_grid_refinement_order(0.04, 0.0, 0.2, 0.1))
    for bad_args in (
        (0.04, -0.01, 0.2, 0.1),
        (0.04, 0.01, 0.2, 0.2),
        (0.04, 0.01, 0.0, 0.1),
        (float("nan"), 0.01, 0.2, 0.1),
    ):
        with pytest.raises(ValueError):
            physics_sim.compute_grid_refinement_order(*bad_args)

    # NaN guards and non-monotonic cycle_indices rejection.
    assert (
        physics_sim.check_thermal_conservation(
            {"temperatures": [float("nan"), 310.0], "source_watts": [10.0, 10.0]},
            tmp_path,
        ).verdict
        == Verdict.FAIL
    )
    assert (
        physics_sim.check_jbeam_2000hz_stability(
            {
                "nodes": [{"id": "a", "mass_kg": 10.0}, {"id": "b", "mass_kg": 10.0}],
                "beams": [{"n1": "a", "n2": "b", "spring": float("nan"), "damp": 0.0}],
            },
            tmp_path,
        ).verdict
        == Verdict.FAIL
    )
    rev_deg = physics_sim.check_degradation_window_drift(
        {
            "cycle_indices": [30.0, 20.0, 10.0, 0.0],
            "capacities": [1.80, 1.85, 1.90, 1.95],
        },
        tmp_path,
    )
    assert rev_deg.verdict == Verdict.FAIL
    assert any(f.code == "DEGRADATION_NONMONOTONIC_CYCLES" for f in rev_deg.findings)
