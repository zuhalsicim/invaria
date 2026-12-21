# Copyright 2026 Zuhal Karadavut
# SPDX-License-Identifier: Apache-2.0
"""Domain taxonomy and catalog entry schema for Invaria checks."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

DOMAIN_LABELS: dict[str, str] = {
    "precision": "Precision",
    "physics_sim": "Physics & Simulation",
    "geometry_quantum": "Geometry, Optics & Quantum",
    "bio_imaging": "Biomolecular Geometry",
    "stats_eval": "Statistical Power",
    "agent_data_safety": "Sandbox & SQL Parity",
}

DOMAIN_ORDER: tuple[str, ...] = (
    "precision",
    "physics_sim",
    "geometry_quantum",
    "bio_imaging",
    "stats_eval",
    "agent_data_safety",
)

MINIMAL_PRESET_GATES: tuple[str, ...] = (
    "precision.float32_stagnation",
    "physics.thermal_conservation",
    "geometry.manifold_watertight",
    "bio.structure_stereochemistry",
    "stats.paired_release_gate",
    "safety.python_sandbox_diff",
)


@dataclass(frozen=True)
class GateCatalogEntry:
    """Plain-English metadata, parameter documentation, and runnable fixtures for a gate."""

    gate_name: str
    domain: str
    domain_label: str
    plain_title: str
    plain_why: str
    key_params: tuple[tuple[str, str, str], ...]
    passing_example: dict[str, Any]
    failing_example: dict[str, Any]
