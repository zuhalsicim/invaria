# Copyright 2026 Zuhal Karadavut
# SPDX-License-Identifier: Apache-2.0
"""Unit tests for CAD manifold topology, OBB/Whitney clearance, wave optics, and quantum CPTP."""

from __future__ import annotations

import numpy as np
import pytest

import invaria
from invaria.core.models import Verdict
from invaria.packs import geometry_optics_quantum, geometry_quantum


def test_gate_geometry_manifold_watertight_topology_volume_and_submesh_drops() -> None:
    verts = [
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
    ]
    faces_outward = [
        [0, 2, 1],
        [0, 1, 3],
        [0, 3, 2],
        [1, 2, 3],
    ]
    ok = invaria.check(
        "geometry.manifold_watertight",
        vertices=verts,
        faces=faces_outward,
        expected_components=1,
        expected_euler=2,
    )
    assert ok.verdict == Verdict.PASS
    assert ok.metrics["euler_characteristic"] == 2
    assert float(ok.metrics["signed_volume"]) == pytest.approx(1.0 / 6.0, rel=1e-6)

    # Silent sub-mesh drop (expected 2 solids, only 1 exported)
    submesh_drop = invaria.check(
        "geometry.manifold_watertight",
        vertices=verts,
        faces=faces_outward,
        expected_components=2,
    )
    assert submesh_drop.verdict == Verdict.FAIL
    assert any(f.code == "SILENT_SUBMESH_COMPONENT_MISMATCH" for f in submesh_drop.findings)

    # Inverted face normals -> negative signed volume
    inverted_faces = [[f[0], f[2], f[1]] for f in faces_outward]
    inv_rep = invaria.check("geometry.manifold_watertight", vertices=verts, faces=inverted_faces)
    assert inv_rep.verdict == Verdict.FAIL
    assert any(f.code == "MESH_NONPOSITIVE_SIGNED_VOLUME" for f in inv_rep.findings)


def test_gate_geometry_oriented_aabb_clearance_and_whitney_peg_jamming() -> None:
    ok = invaria.check(
        "geometry.oriented_aabb_clearance",
        center=[0.0, 0.0, 0.0],
        half_extents=[0.03, 0.01, 0.02],
        rotation_matrix=[[0.8, -0.6, 0.0], [0.6, 0.8, 0.0], [0.0, 0.0, 1.0]],
        obstacle_center=[0.06, 0.06, 0.0],
        obstacle_half_extents=[0.02, 0.02, 0.02],
        min_clearance_m=0.005,
    )
    assert ok.verdict == Verdict.PASS

    # Rotated long bar overlaps obstacle in 15-axis OBB SAT + high tilt moment jams Whitney peg
    jammed = invaria.check(
        "geometry.oriented_aabb_clearance",
        center=[0.0, 0.0, 0.0],
        half_extents=[0.08, 0.01, 0.02],
        rotation_matrix=[[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]],
        obstacle_center=[0.0, 0.07, 0.0],
        obstacle_half_extents=[0.02, 0.02, 0.02],
        min_clearance_m=0.002,
        mu=0.4,
        f1_n=15.0,
        f2_n=1.0,
        moment_nm=0.05,
        peg_radius_m=0.005,
        insertion_force_z_n=10.0,
    )
    assert jammed.verdict == Verdict.FAIL
    codes = {f.code for f in jammed.findings}
    assert "OBB_CLEARANCE_VIOLATION" in codes
    assert "WHITNEY_CONTACT_JAMMING_RISK" in codes


def test_gate_optics_nyquist_propagation_transfer_impulse_and_phase_mask() -> None:
    ok = invaria.check(
        "optics.nyquist_propagation",
        wavelength_m=500.0e-9,
        dx_m=5.0e-6,
        grid_size=256,
        propagation_z_m=0.005,
    )
    assert ok.verdict == Verdict.PASS

    aliased = invaria.check(
        "optics.nyquist_propagation",
        wavelength_m=500.0e-9,
        dx_m=5.0e-6,
        grid_size=256,
        propagation_z_m=0.050,
    )
    assert aliased.verdict == Verdict.FAIL
    assert any(f.code == "NYQUIST_PHASE_ALIASING" for f in aliased.findings)

    # Zero-padding by 4x expands effective aperture L_eff and restores Nyquist compliance
    padded = invaria.check(
        "optics.nyquist_propagation",
        wavelength_m=500.0e-9,
        dx_m=5.0e-6,
        grid_size=256,
        propagation_z_m=0.050,
        pad_factor=4.0,
    )
    assert padded.verdict == Verdict.PASS

    # Direct unwrapped phase_field jump > pi
    mask_alias = invaria.check(
        "optics.nyquist_propagation",
        wavelength_m=500.0e-9,
        dx_m=5.0e-6,
        grid_size=256,
        propagation_z_m=0.005,
        phase_field=[0.0, 1.2, 4.9],
    )
    assert mask_alias.verdict == Verdict.FAIL
    assert any(f.code == "PHASE_MASK_GRADIENT_ALIASING" for f in mask_alias.findings)


def test_gate_quantum_cptp_trace_positivity() -> None:
    ok = invaria.check(
        "quantum.cptp_trace_positivity",
        rho=np.array([[0.7, 0.2j], [-0.2j, 0.3]], dtype=np.complex128),
    )
    assert ok.verdict == Verdict.PASS

    # Trace = 1.0 and Hermitian, yet off-diagonal coherence 0.6 > sqrt(0.5*0.5) -> lambda_min = -0.1
    neg_eig = invaria.check(
        "quantum.cptp_trace_positivity",
        rho_real=[[0.5, 0.6], [0.6, 0.5]],
    )
    assert neg_eig.verdict == Verdict.FAIL
    codes = {f.code for f in neg_eig.findings}
    assert "QUANTUM_NEGATIVE_EIGENVALUE" in codes
    assert "QUANTUM_UNPHYSICAL_PURITY" in codes


def test_geometry_optics_quantum_subpackage_alias_parity() -> None:
    assert (
        geometry_optics_quantum.check_manifold_watertight
        is geometry_quantum.check_manifold_watertight
    )
    assert (
        geometry_optics_quantum.check_nyquist_propagation
        is geometry_quantum.check_nyquist_propagation
    )
