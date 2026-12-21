# Copyright 2026 Zuhal Karadavut
# SPDX-License-Identifier: Apache-2.0
"""Catalog entries for the Physics & Simulation domain pack."""

from __future__ import annotations

from invaria.core.catalog.types import GateCatalogEntry

PHYSICS_CATALOG: dict[str, GateCatalogEntry] = {
    "physics.thermal_conservation": GateCatalogEntry(
        gate_name="physics.thermal_conservation",
        domain="physics_sim",
        domain_label="Physics & Simulation",
        plain_title="Steady-State Thermal Energy Conservation",
        plain_why=(
            "Neural and quantized thermal surrogates often post low interior temperature MAE "
            "while mispredicting wall gradients, creating or destroying net heat flux. Pointwise "
            "accuracy metrics miss conservation breaches unless boundary flux and cell PDE "
            "residuals are audited directly against heat sources."
        ),
        key_params=(
            (
                "temperatures",
                "list[float]",
                "Predicted steady-state cell-center temperatures.",
            ),
            (
                "source_watts",
                "list[float]",
                "Internal heat generation per cell.",
            ),
            (
                "conductivity",
                "float = 1.0",
                "Thermal conductivity k > 0.",
            ),
            (
                "dx",
                "float = 1.0",
                "Finite-volume cell spacing dx > 0.",
            ),
            (
                "t_left / t_right",
                "float = 300.0",
                "Dirichlet boundary temperatures at left and right domain walls.",
            ),
            (
                "max_energy_imbalance_rel",
                "float = 0.02",
                "Maximum allowed relative global energy imbalance and cell residual.",
            ),
            (
                "fallback_to_exact",
                "bool = True",
                "Route conservation breaches to the exact tridiagonal solver (HOLD verdict).",
            ),
        ),
        passing_example={
            "conductivity": 1.0,
            "dx": 1.0,
            "t_left": 300.0,
            "t_right": 300.0,
            "source_watts": [10.0, 20.0, 30.0, 20.0, 10.0],
            "temperatures": [345.0, 380.0, 395.0, 380.0, 345.0],
            "max_energy_imbalance_rel": 0.02,
            "fallback_to_exact": True,
        },
        failing_example={
            "conductivity": 1.0,
            "dx": 1.0,
            "t_left": 300.0,
            "t_right": 300.0,
            "source_watts": [10.0, 20.0, 30.0, 20.0, 10.0],
            "temperatures": [338.0, 376.0, 393.0, 376.0, 338.0],
            "max_energy_imbalance_rel": 0.02,
            "fallback_to_exact": False,
        },
    ),
    "physics.jbeam_2000hz_stability": GateCatalogEntry(
        gate_name="physics.jbeam_2000hz_stability",
        domain="physics_sim",
        domain_label="Physics & Simulation",
        plain_title="2000 Hz Explicit Verlet & Gershgorin Graph Stability",
        plain_why=(
            "In 2000 Hz explicit soft-body physics, every individual beam can satisfy a pairwise "
            "spring-mass limit while a light hub connected to multiple stiff spokes exceeds the "
            "coupled nodal Gershgorin bound and blows up at runtime. Pairwise tests also miss "
            "high-frequency (>35 Hz) force-feedback wheel rattle."
        ),
        key_params=(
            (
                "dt_s",
                "float = 0.0005",
                "Explicit physics timestep in seconds (0.0005 s corresponds to 2000 Hz).",
            ),
            (
                "nodes",
                "list[dict]",
                "Mass nodes containing id, mass_kg, and 3D pos coordinates.",
            ),
            (
                "beams",
                "list[dict]",
                "Spring-damper edges with n1, n2, spring (N/m), and damp (N*s/m).",
            ),
            (
                "ffb_torque_nm",
                "list[float] | None",
                "Optional steering torque trace checked for saturation and >35 Hz rattle.",
            ),
        ),
        passing_example={
            "dt_s": 0.0005,
            "nodes": [
                {"id": "n0", "mass_kg": 28.0, "pos": [0.0, 0.0, 0.0]},
                {"id": "n1", "mass_kg": 28.0, "pos": [1.0, 0.0, 0.0]},
                {"id": "n2", "mass_kg": 28.0, "pos": [0.0, 1.0, 0.0]},
            ],
            "beams": [
                {"n1": "n0", "n2": "n1", "spring": 45000.0, "damp": 220.0},
                {"n1": "n1", "n2": "n2", "spring": 45000.0, "damp": 220.0},
                {"n1": "n0", "n2": "n2", "spring": 45000.0, "damp": 220.0},
            ],
        },
        failing_example={
            "dt_s": 0.0005,
            "nodes": [
                {"id": "hub", "mass_kg": 1.0, "pos": [0.0, 0.0, 0.0]},
                {"id": "rim_0", "mass_kg": 100.0, "pos": [1.0, 0.0, 0.0]},
                {"id": "rim_1", "mass_kg": 100.0, "pos": [0.0, 1.0, 0.0]},
                {"id": "rim_2", "mass_kg": 100.0, "pos": [-1.0, 0.0, 0.0]},
                {"id": "rim_3", "mass_kg": 100.0, "pos": [0.0, -1.0, 0.0]},
            ],
            "beams": [
                {"n1": "hub", "n2": "rim_0", "spring": 2400000.0, "damp": 0.0},
                {"n1": "hub", "n2": "rim_1", "spring": 2400000.0, "damp": 0.0},
                {"n1": "hub", "n2": "rim_2", "spring": 2400000.0, "damp": 0.0},
                {"n1": "hub", "n2": "rim_3", "spring": 2400000.0, "damp": 0.0},
            ],
        },
    ),
    "physics.degradation_window_drift": GateCatalogEntry(
        gate_name="physics.degradation_window_drift",
        domain="physics_sim",
        domain_label="Physics & Simulation",
        plain_title="Knee-Point Degradation Window Drift",
        plain_why=(
            "Batteries and hardware components often fade gently for many cycles before entering "
            "a steep knee-point drop. A whole-history linear trend averages away the recent "
            "acceleration and overestimates remaining useful life despite low historical fit error."
        ),
        key_params=(
            (
                "cycle_indices",
                "list[float]",
                "Monotonic cycle numbers or operating hours.",
            ),
            (
                "capacities",
                "list[float]",
                "Measured capacity or health series matching cycle_indices.",
            ),
            (
                "eol_threshold",
                "float = 1.4",
                "End-of-life capacity threshold.",
            ),
            (
                "recent_window",
                "int = 15",
                "Trailing observation count used to fit recent degradation slope.",
            ),
            (
                "max_eol_divergence_cycles",
                "float = 25.0",
                "Maximum allowed gap between full-history and recent-window EoL forecasts.",
            ),
        ),
        passing_example={
            "cycle_indices": [0.0, 10.0, 20.0, 30.0, 40.0, 50.0, 60.0],
            "capacities": [2.00, 1.96, 1.92, 1.88, 1.84, 1.80, 1.76],
            "eol_threshold": 1.40,
            "recent_window": 4,
            "max_eol_divergence_cycles": 10.0,
        },
        failing_example={
            "cycle_indices": [0.0, 20.0, 40.0, 60.0, 80.0, 90.0, 100.0],
            "capacities": [2.00, 1.95, 1.90, 1.85, 1.80, 1.65, 1.50],
            "eol_threshold": 1.40,
            "recent_window": 3,
            "max_eol_divergence_cycles": 15.0,
        },
    ),
    "physics.symplectic_energy": GateCatalogEntry(
        gate_name="physics.symplectic_energy",
        domain="physics_sim",
        domain_label="Physics & Simulation",
        plain_title="Symplectic Shadow-Hamiltonian vs Secular Energy Drift",
        plain_why=(
            "A symplectic integrator oscillates within a bounded shadow-Hamiltonian band over "
            "thousands of steps, whereas a non-symplectic update or broken contact impulse injects "
            "monotonic secular energy slope that passes short rollout bounds before exploding."
        ),
        key_params=(
            (
                "energies",
                "list[float] | array",
                "Total Hamiltonian energy series H(t_k) sampled along a rollout.",
            ),
            (
                "dt",
                "float = 0.01",
                "Integration timestep in seconds.",
            ),
            (
                "max_rel_drift",
                "float = 0.02",
                "Maximum allowed peak relative excursion from initial energy H(t_0).",
            ),
            (
                "max_secular_slope_per_step",
                "float = 1e-4",
                "Maximum allowed normalized linear energy drift rate per integration step.",
            ),
        ),
        passing_example={
            "energies": [1.002, 1.000, 0.998, 1.000, 1.002, 1.000, 0.998, 1.000, 1.002],
            "dt": 0.01,
            "max_rel_drift": 0.01,
            "max_secular_slope_per_step": 1.0e-4,
        },
        failing_example={
            "energies": [1.000, 1.003, 1.006, 1.009, 1.012, 1.015, 1.018, 1.021],
            "dt": 0.01,
            "max_rel_drift": 0.05,
            "max_secular_slope_per_step": 1.0e-4,
        },
    ),
}
