# Copyright 2026 Zuhal Karadavut
# SPDX-License-Identifier: Apache-2.0
"""Geometry, wave-optics, and quantum CPTP verification pack."""

from invaria.packs.geometry_quantum import manifold, obb_clearance, optics, quantum
from invaria.packs.geometry_quantum.manifold import DOMAIN, check_manifold_watertight
from invaria.packs.geometry_quantum.obb_clearance import check_oriented_aabb_clearance
from invaria.packs.geometry_quantum.optics import check_nyquist_propagation
from invaria.packs.geometry_quantum.quantum import check_cptp_trace_positivity

__all__ = [
    "DOMAIN",
    "check_cptp_trace_positivity",
    "check_manifold_watertight",
    "check_nyquist_propagation",
    "check_oriented_aabb_clearance",
    "manifold",
    "obb_clearance",
    "optics",
    "quantum",
]
