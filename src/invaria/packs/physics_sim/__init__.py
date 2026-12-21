# Copyright 2026 Zuhal Karadavut
# SPDX-License-Identifier: Apache-2.0
"""Physics and simulation pack: thermal balance, JBeam Verlet, degradation, symplectic."""

from invaria.packs.physics_sim import degradation, jbeam, symplectic, thermal
from invaria.packs.physics_sim._common import DOMAIN
from invaria.packs.physics_sim.degradation import check_degradation_window_drift
from invaria.packs.physics_sim.jbeam import check_jbeam_2000hz_stability
from invaria.packs.physics_sim.symplectic import (
    check_symplectic_energy,
    compare_hamiltonian_integrator_drift,
    compute_grid_refinement_order,
)
from invaria.packs.physics_sim.thermal import (
    CertifiedThermalResult,
    certified_thermal_predict,
    check_thermal_conservation,
)

__all__ = [
    "CertifiedThermalResult",
    "DOMAIN",
    "certified_thermal_predict",
    "check_degradation_window_drift",
    "check_jbeam_2000hz_stability",
    "check_symplectic_energy",
    "check_thermal_conservation",
    "compare_hamiltonian_integrator_drift",
    "compute_grid_refinement_order",
    "degradation",
    "jbeam",
    "symplectic",
    "thermal",
]
