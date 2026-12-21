# Copyright 2026 Zuhal Karadavut
# SPDX-License-Identifier: Apache-2.0
"""3D 15-axis Separating Axis Theorem OBB clearance and Whitney peg-jamming gate."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from invaria.core.array_io import as_f64_array
from invaria.core.models import Finding, GateReport, Severity, Verdict
from invaria.core.registry import register_gate
from invaria.packs.geometry_quantum.manifold import DOMAIN


def _obb_sat_signed_clearance(
    c_a: NDArray[np.float64],
    h_a: NDArray[np.float64],
    r_a: NDArray[np.float64],
    c_b: NDArray[np.float64],
    h_b: NDArray[np.float64],
    r_b: NDArray[np.float64],
) -> float:
    """Compute exact 15-axis Separating Axis Theorem signed gap (>0 separated, <=0 overlap)."""
    delta = c_b - c_a
    axes: list[NDArray[np.float64]] = []
    for col in range(3):
        axes.append(r_a[:, col])
        axes.append(r_b[:, col])
    for i in range(3):
        for j in range(3):
            cross_ax = np.cross(r_a[:, i], r_b[:, j])
            norm = float(np.linalg.norm(cross_ax))
            if norm > 1.0e-9:
                axes.append(cross_ax / norm)

    # If separated, clearance >= max_axis (|delta . L| - r_A(L) - r_B(L)).
    # If overlapping on all 15 axes, signed clearance is max_axis (< 0), negative min penetration.
    best_gap = -math.inf
    for axis in axes:
        proj_dist = abs(float(np.dot(delta, axis)))
        rad_a = float(np.sum(h_a * np.abs(r_a.T @ axis)))
        rad_b = float(np.sum(h_b * np.abs(r_b.T @ axis)))
        gap = proj_dist - (rad_a + rad_b)
        if gap > best_gap:
            best_gap = gap
    return float(best_gap)


def _aabb_signed_clearance(
    c_a: NDArray[np.float64],
    ext_a: NDArray[np.float64],
    c_b: NDArray[np.float64],
    ext_b: NDArray[np.float64],
) -> float:
    gaps = np.abs(c_b - c_a) - (ext_a + ext_b)
    return float(np.max(gaps))


@register_gate(
    name="geometry.oriented_aabb_clearance",
    domain=DOMAIN,
    description=(
        "Checks rotated 3D OBB Separating-Axis clearance against inflated world-AABB "
        "bounds and verifies Whitney peg-insertion contact-jamming safety margins."
    ),
    source_repos=("cad-peg-residual-rl", "Genesis-World"),
)
def check_oriented_aabb_clearance(params: dict[str, Any], _base_dir: Path) -> GateReport:
    """Audit rotated OBB vs world-AABB collision clearance and Whitney peg jamming inequality."""
    gate_name = "geometry.oriented_aabb_clearance"
    s45 = math.sqrt(0.5)
    default_rot = [
        [s45, -s45, 0.0],
        [s45, s45, 0.0],
        [0.0, 0.0, 1.0],
    ]

    try:
        center_a = as_f64_array(params.get("center", [0.0, 0.0, 0.0]))
        half_a = as_f64_array(params.get("half_extents", [0.04, 0.01, 0.02]))
        rot_a = as_f64_array(params.get("rotation_matrix", default_rot))
        center_b = as_f64_array(params.get("obstacle_center", [0.05, 0.05, 0.0]))
        half_b = as_f64_array(params.get("obstacle_half_extents", [0.02, 0.02, 0.02]))
        rot_b = as_f64_array(params.get("obstacle_rotation_matrix", np.eye(3, dtype=np.float64)))
    except (ValueError, TypeError) as exc:
        finding = Finding(
            code="CLEARANCE_INVALID_GEOMETRY",
            severity=Severity.ERROR,
            message=f"Oriented box geometry parameters could not be parsed: {exc}",
            subject="rotation_matrix",
            remediation="Provide finite 3D center, half_extents, and 3x3 rotation_matrix arrays.",
        )
        return GateReport(
            gate_name=gate_name,
            domain=DOMAIN,
            verdict=Verdict.FAIL,
            summary="Malformed oriented bounding-box geometry inputs.",
            findings=(finding,),
        )

    min_clearance_m = float(params.get("min_clearance_m", 0.002))
    mu = float(params.get("mu", 0.15))
    f1_n = float(params.get("f1_n", 4.0))
    f2_n = float(params.get("f2_n", 3.5))
    moment_nm = float(params.get("moment_nm", 0.01))
    peg_radius_m = float(params.get("peg_radius_m", 0.005))
    insertion_force_z_n = float(params.get("insertion_force_z_n", 10.0))
    max_jamming_ratio = float(params.get("max_jamming_ratio", 0.95))

    if (
        center_a.shape != (3,)
        or half_a.shape != (3,)
        or rot_a.shape != (3, 3)
        or center_b.shape != (3,)
        or half_b.shape != (3,)
        or rot_b.shape != (3, 3)
        or not np.all(np.isfinite(center_a))
        or not np.all(np.isfinite(half_a))
        or not np.all(np.isfinite(rot_a))
        or not np.all(np.isfinite(center_b))
        or not np.all(np.isfinite(half_b))
        or not np.all(np.isfinite(rot_b))
        or bool(np.any(half_a <= 0.0))
        or bool(np.any(half_b <= 0.0))
        or not all(
            math.isfinite(v)
            for v in (
                min_clearance_m,
                mu,
                f1_n,
                f2_n,
                moment_nm,
                peg_radius_m,
                insertion_force_z_n,
                max_jamming_ratio,
            )
        )
        or mu < 0.0
        or peg_radius_m <= 0.0
        or insertion_force_z_n <= 0.0
        or not (0.0 < max_jamming_ratio <= 1.0)
    ):
        finding = Finding(
            code="CLEARANCE_INVALID_GEOMETRY",
            severity=Severity.ERROR,
            message=(
                "Oriented box extents, peg radius, and insertion_force_z_n must be finite and "
                "strictly positive with mu >= 0 and max_jamming_ratio in (0, 1]."
            ),
            subject="half_extents",
            remediation=(
                "Pass positive 3D half_extents, peg_radius_m > 0, and insertion_force_z_n > 0."
            ),
        )
        return GateReport(
            gate_name=gate_name,
            domain=DOMAIN,
            verdict=Verdict.FAIL,
            summary="Invalid or non-positive geometry or contact-force parameters.",
            findings=(finding,),
        )

    findings: list[Finding] = []
    for label, r_mat in (("rotation_matrix", rot_a), ("obstacle_rotation_matrix", rot_b)):
        ortho_err = float(np.linalg.norm(r_mat.T @ r_mat - np.eye(3), ord="fro"))
        det_val = float(np.linalg.det(r_mat))
        if ortho_err > 1.0e-3 or abs(det_val - 1.0) > 1.0e-3:
            findings.append(
                Finding(
                    code="CLEARANCE_IMPROPER_ROTATION",
                    severity=Severity.ERROR,
                    message=(
                        f"{label} is not a proper SO(3) rotation (||R^T R - I||_F={ortho_err:.3e}, "
                        f"det={det_val:.5f})."
                    ),
                    subject=label,
                    measured=round(det_val, 6),
                    threshold=1.0,
                    remediation=(
                        "Orthonormalize body pose matrices onto SO(3) before clearance checks."
                    ),
                )
            )

    exact_obb_clearance = _obb_sat_signed_clearance(
        center_a, half_a, rot_a, center_b, half_b, rot_b
    )
    inflated_ext_a = np.abs(rot_a) @ half_a
    inflated_ext_b = np.abs(rot_b) @ half_b
    world_aabb_clearance = _aabb_signed_clearance(
        center_a, inflated_ext_a, center_b, inflated_ext_b
    )
    unrotated_aabb_clearance = _aabb_signed_clearance(center_a, half_a, center_b, half_b)
    aabb_phantom_collision = (
        exact_obb_clearance >= min_clearance_m and world_aabb_clearance < min_clearance_m
    )

    if exact_obb_clearance < min_clearance_m:
        unrotated_mask_note = (
            f" (unrotated local-extents AABB falsely reported {unrotated_aabb_clearance:.5f} m)"
            if unrotated_aabb_clearance >= min_clearance_m
            else ""
        )
        findings.append(
            Finding(
                code="OBB_CLEARANCE_VIOLATION",
                severity=Severity.ERROR,
                message=(
                    f"Exact oriented-box SAT clearance {exact_obb_clearance:.5f} m < "
                    f"min_clearance_m {min_clearance_m:.5f} m{unrotated_mask_note}."
                ),
                subject="oriented_box",
                measured=round(exact_obb_clearance, 6),
                threshold=min_clearance_m,
                remediation=(
                    "Evaluate collision clearance in the rotated local OBB frame (15-axis SAT) "
                    "rather than unrotated world-axis extents."
                ),
            )
        )

    # Whitney (1982) two-point peg-in-hole contact jamming condition:
    # No-jamming requires |mu * (F_1 - F_2) + M / r| < F_z.
    jamming_lhs_n = abs(mu * (f1_n - f2_n) + (moment_nm / peg_radius_m))
    jamming_ratio = jamming_lhs_n / insertion_force_z_n
    jamming_margin_n = insertion_force_z_n - jamming_lhs_n

    if jamming_ratio >= max_jamming_ratio:
        findings.append(
            Finding(
                code="WHITNEY_CONTACT_JAMMING_RISK",
                severity=Severity.ERROR,
                message=(
                    f"Whitney peg-insertion jamming ratio {jamming_ratio:.4f} >= "
                    f"{max_jamming_ratio:.4f} (|mu*(F1-F2) + M/r| = {jamming_lhs_n:.3f} N vs "
                    f"F_z = {insertion_force_z_n:.3f} N)."
                ),
                subject="contact_forces",
                measured=round(jamming_ratio, 6),
                threshold=max_jamming_ratio,
                remediation=(
                    "Reduce angular tilt moment M via remote-center-of-compliance (RCC) wrist "
                    "control or lower friction before increasing axial insertion force."
                ),
            )
        )

    verdict = Verdict.FAIL if findings else Verdict.PASS
    return GateReport(
        gate_name=gate_name,
        domain=DOMAIN,
        verdict=verdict,
        summary=(
            f"OBB SAT clearance={exact_obb_clearance:.4f} m "
            f"(world AABB={world_aabb_clearance:.4f} m), "
            f"Whitney jamming ratio={jamming_ratio:.3f}."
        ),
        metrics={
            "exact_obb_clearance_m": round(exact_obb_clearance, 6),
            "world_aabb_clearance_m": round(world_aabb_clearance, 6),
            "unrotated_aabb_clearance_m": round(unrotated_aabb_clearance, 6),
            "aabb_phantom_overlap": aabb_phantom_collision,
            "min_clearance_m": min_clearance_m,
            "whitney_jamming_lhs_n": round(jamming_lhs_n, 6),
            "insertion_force_z_n": insertion_force_z_n,
            "whitney_jamming_ratio": round(jamming_ratio, 6),
            "whitney_jamming_margin_n": round(jamming_margin_n, 6),
            "max_jamming_ratio": max_jamming_ratio,
        },
        findings=tuple(findings),
    )
