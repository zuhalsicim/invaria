# Copyright 2026 Zuhal Karadavut
# SPDX-License-Identifier: Apache-2.0
"""Catalog entries for the Geometry, Optics & Quantum domain pack."""

from __future__ import annotations

from invaria.core.catalog.types import GateCatalogEntry

GEOMETRY_CATALOG: dict[str, GateCatalogEntry] = {
    "geometry.manifold_watertight": GateCatalogEntry(
        gate_name="geometry.manifold_watertight",
        domain="geometry_quantum",
        domain_label="Geometry, Optics & Quantum",
        plain_title="Watertight 2-Manifold CAD Mesh, Sub-Mesh & Signed Volume Audit",
        plain_why=(
            "CAD tessellators and boolean exporters can silently drop secondary solid components, "
            "leave unpaired boundary cracks, flip face normals to negative enclosed volume, or "
            "violate Euler characteristic chi = V - E + F while rendering plausible wireframes."
        ),
        key_params=(
            (
                "vertices",
                "list[list[float]] | array",
                "3D vertex coordinates of shape (V, 3).",
            ),
            (
                "faces",
                "list[list[int]] | array",
                "0-based triangle vertex index triples of shape (F, 3).",
            ),
            (
                "expected_components",
                "int | None",
                "Optional expected connected shell count to catch silent multi-body drops.",
            ),
            (
                "min_signed_volume",
                "float = 1e-12",
                "Minimum required positive outward-oriented enclosed volume.",
            ),
        ),
        passing_example={
            "vertices": [
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, 0.0, 1.0],
            ],
            "faces": [
                [0, 2, 1],
                [0, 1, 3],
                [0, 3, 2],
                [1, 2, 3],
            ],
            "expected_components": 1,
        },
        failing_example={
            "vertices": [
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, 0.0, 1.0],
            ],
            "faces": [
                [0, 2, 1],
                [0, 1, 3],
                [0, 3, 2],
                [0, 2, 3],
            ],
            "expected_components": 2,
        },
    ),
    "geometry.oriented_aabb_clearance": GateCatalogEntry(
        gate_name="geometry.oriented_aabb_clearance",
        domain="geometry_quantum",
        domain_label="Geometry, Optics & Quantum",
        plain_title="Oriented Box SAT Clearance & Whitney Peg-Insertion Jamming Margin",
        plain_why=(
            "Checking collision clearance with unrotated world extents misses rotated OBB "
            "collisions, while inflated world AABBs trigger phantom overlaps. During robotic "
            "peg insertion, lateral tilt moments also cause two-point Whitney frictional jamming "
            "even when geometric clearance exists."
        ),
        key_params=(
            (
                "center / half_extents",
                "list[float]",
                "3D center and positive local half-extents of the manipulated body.",
            ),
            (
                "rotation_matrix",
                "list[list[float]]",
                "3x3 proper SO(3) pose matrix of the manipulated body.",
            ),
            (
                "obstacle_center / obstacle_half_extents",
                "list[float]",
                "3D center and positive half-extents of the obstacle or socket wall.",
            ),
            (
                "mu / f1_n / f2_n / moment_nm / peg_radius_m / insertion_force_z_n",
                "float",
                "Whitney contact-jamming parameters checking |mu*(F1 - F2) + M/r| < F_z.",
            ),
        ),
        passing_example={
            "center": [0.0, 0.0, 0.0],
            "half_extents": [0.03, 0.01, 0.02],
            "rotation_matrix": [[0.8, -0.6, 0.0], [0.6, 0.8, 0.0], [0.0, 0.0, 1.0]],
            "obstacle_center": [0.06, 0.06, 0.0],
            "obstacle_half_extents": [0.02, 0.02, 0.02],
            "min_clearance_m": 0.005,
            "mu": 0.15,
            "f1_n": 4.0,
            "f2_n": 3.5,
            "moment_nm": 0.01,
            "peg_radius_m": 0.005,
            "insertion_force_z_n": 10.0,
        },
        failing_example={
            "center": [0.0, 0.0, 0.0],
            "half_extents": [0.05, 0.01, 0.02],
            "rotation_matrix": [[0.8, -0.6, 0.0], [0.6, 0.8, 0.0], [0.0, 0.0, 1.0]],
            "obstacle_center": [0.045, 0.035, 0.0],
            "obstacle_half_extents": [0.02, 0.02, 0.02],
            "min_clearance_m": 0.002,
            "mu": 0.35,
            "f1_n": 12.0,
            "f2_n": 2.0,
            "moment_nm": 0.04,
            "peg_radius_m": 0.005,
            "insertion_force_z_n": 8.0,
        },
    ),
    "optics.nyquist_propagation": GateCatalogEntry(
        gate_name="optics.nyquist_propagation",
        domain="geometry_quantum",
        domain_label="Geometry, Optics & Quantum",
        plain_title="Angular-Spectrum & Fresnel Wave-Optics Nyquist Aliasing Gate",
        plain_why=(
            "FFT angular-spectrum propagation beyond z_critical undersamples high-frequency "
            "transfer-function phase chirps (|dphi| > pi), wrapping diffracted energy across "
            "periodic boundaries into sharp ghost fringes while total intensity still sums to 1."
        ),
        key_params=(
            (
                "wavelength_m",
                "float = 532e-9",
                "Optical wavelength lambda in meters.",
            ),
            (
                "dx_m",
                "float = 5e-6",
                "Spatial grid pitch dx in meters.",
            ),
            (
                "grid_size",
                "int = 256",
                "Number of pixels N along aperture width L = N * dx_m.",
            ),
            (
                "propagation_z_m",
                "float = 0.006",
                "Propagation distance z in meters audited against z_critical.",
            ),
            (
                "pad_factor",
                "float = 1.0",
                "Zero-padding factor >= 1.0 expanding effective FFT window L_eff.",
            ),
        ),
        passing_example={
            "wavelength_m": 532.0e-9,
            "dx_m": 5.0e-6,
            "grid_size": 256,
            "propagation_z_m": 0.006,
            "pad_factor": 1.0,
            "propagator": "angular_spectrum",
        },
        failing_example={
            "wavelength_m": 532.0e-9,
            "dx_m": 5.0e-6,
            "grid_size": 256,
            "propagation_z_m": 0.045,
            "pad_factor": 1.0,
            "propagator": "angular_spectrum",
        },
    ),
    "quantum.cptp_trace_positivity": GateCatalogEntry(
        gate_name="quantum.cptp_trace_positivity",
        domain="geometry_quantum",
        domain_label="Geometry, Optics & Quantum",
        plain_title="Quantum Density Matrix CPTP Positivity, Hermiticity & Purity",
        plain_why=(
            "Fixed-step Lindblad master-equation solvers and noisy tomography reconstructions can "
            "preserve Tr(rho) = 1.0 and Hermiticity while overshooting coherences into negative "
            "eigenvalues (lambda_min < 0) and unphysical purity Tr(rho^2) > 1."
        ),
        key_params=(
            (
                "rho_real / rho_imag",
                "list[list[float]] | array",
                "Real and optional imaginary parts of the d x d density matrix (or complex `rho`).",
            ),
            (
                "tol",
                "float = 1e-6",
                (
                    "Numerical tolerance for Hermiticity, unit trace, eigenvalue positivity, "
                    "and purity."
                ),
            ),
        ),
        passing_example={
            "rho_real": [[0.65, 0.25], [0.25, 0.35]],
            "rho_imag": [[0.0, -0.10], [0.10, 0.0]],
            "tol": 1.0e-6,
        },
        failing_example={
            "rho_real": [[0.50, 0.60], [0.60, 0.50]],
            "rho_imag": [[0.0, 0.0], [0.0, 0.0]],
            "tol": 1.0e-6,
        },
    ),
}
