"""3D manifold CAD mesh topology, OBB/Whitney clearance, Nyquist optics, and CPTP quantum gates."""

from __future__ import annotations

import math
from collections import Counter, deque
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from invaria.core.array_io import as_complex128_array, as_f64_array, as_int64_array
from invaria.core.models import Finding, GateReport, Severity, Verdict
from invaria.core.registry import register_gate

DOMAIN = "geometry_quantum"


def _default_tetrahedron() -> tuple[list[list[float]], list[list[int]]]:
    """Outward-oriented regular-like tetrahedron in R^3 (V=4, E=6, F=4, chi=2, volume=1/6)."""
    verts = [
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
    ]
    # Check outward orientation:
    # Face (0, 2, 1): normal (0, 0, -1) pointing -z away from v3=(0,0,1)
    # Face (0, 1, 3): normal (0, -1, 0) pointing -y away from v2=(0,1,0)
    # Face (0, 3, 2): normal (-1, 0, 0) pointing -x away from v1=(1,0,0)
    # Face (1, 2, 3): normal (+1, +1, +1) pointing away from origin v0=(0,0,0)
    faces = [
        [0, 2, 1],
        [0, 1, 3],
        [0, 3, 2],
        [1, 2, 3],
    ]
    return verts, faces


def _count_face_components(faces: NDArray[np.int64]) -> int:
    n_faces = int(faces.shape[0])
    if n_faces == 0:
        return 0
    vert_to_faces: dict[int, list[int]] = {}
    for f_idx in range(n_faces):
        for v in (int(faces[f_idx, 0]), int(faces[f_idx, 1]), int(faces[f_idx, 2])):
            vert_to_faces.setdefault(v, []).append(f_idx)

    visited = [False] * n_faces
    components = 0
    for start in range(n_faces):
        if visited[start]:
            continue
        components += 1
        visited[start] = True
        queue: deque[int] = deque([start])
        while queue:
            curr = queue.popleft()
            for v in (int(faces[curr, 0]), int(faces[curr, 1]), int(faces[curr, 2])):
                for nb in vert_to_faces.get(v, ()):
                    if not visited[nb]:
                        visited[nb] = True
                        queue.append(nb)
    return components


@register_gate(
    name="geometry.manifold_watertight",
    domain=DOMAIN,
    description=(
        "Audits 3D triangle surface meshes for silent sub-mesh component drops, "
        "half-edge watertightness and manifoldness, Euler characteristic chi = V - E + F, "
        "and positive outward-oriented signed enclosed volume."
    ),
    source_repos=("KittyCAD/modeling-app", "PhysicsX", "tunnel-taught"),
)
def check_manifold_watertight(params: dict[str, Any], _base_dir: Path) -> GateReport:
    """Verify closed 2-manifold triangle mesh topology, component count, and signed volume."""
    gate_name = "geometry.manifold_watertight"
    default_verts, default_faces = _default_tetrahedron()
    raw_verts = params.get("vertices", default_verts)
    raw_faces = params.get("faces", default_faces)
    raw_expected_comp = params.get("expected_components")
    raw_expected_euler = params.get("expected_euler")
    min_signed_volume = float(params.get("min_signed_volume", 1.0e-12))
    allow_unreferenced_vertices = bool(params.get("allow_unreferenced_vertices", False))

    try:
        verts = as_f64_array(raw_verts)
        faces = as_int64_array(raw_faces)
    except (ValueError, TypeError) as exc:
        finding = Finding(
            code="MESH_INVALID_ARRAYS",
            severity=Severity.ERROR,
            message=f"Mesh vertices or faces could not be coerced to valid arrays: {exc}",
            subject="vertices",
            remediation="Pass finite (V, 3) float vertices and (F, 3) integer triangle faces.",
        )
        return GateReport(
            gate_name=gate_name,
            domain=DOMAIN,
            verdict=Verdict.FAIL,
            summary="Invalid vertex or triangle face arrays supplied to manifold mesh check.",
            findings=(finding,),
        )

    if (
        verts.ndim != 2
        or verts.shape[1] != 3
        or verts.shape[0] < 4
        or faces.ndim != 2
        or faces.shape[1] != 3
        or faces.shape[0] < 4
        or not np.all(np.isfinite(verts))
        or not math.isfinite(min_signed_volume)
    ):
        finding = Finding(
            code="MESH_INVALID_ARRAYS",
            severity=Severity.ERROR,
            message=(
                f"Closed 3D surface mesh requires finite vertices of shape (V >= 4, 3) and "
                f"faces of shape (F >= 4, 3); got vertices={verts.shape}, faces={faces.shape}."
            ),
            subject="faces",
            remediation="Ensure vertices has shape (V >= 4, 3) and faces has shape (F >= 4, 3).",
        )
        return GateReport(
            gate_name=gate_name,
            domain=DOMAIN,
            verdict=Verdict.FAIL,
            summary="Mesh vertex or face dimensions cannot form a closed 3D solid.",
            metrics={"num_vertices": int(verts.shape[0]) if verts.ndim >= 1 else 0},
            findings=(finding,),
        )

    n_verts = int(verts.shape[0])
    n_faces = int(faces.shape[0])

    if bool(np.any(faces < 0)) or bool(np.any(faces >= n_verts)):
        bad_idx = int(faces[(faces < 0) | (faces >= n_verts)][0])
        finding = Finding(
            code="MESH_FACE_INDEX_OUT_OF_BOUNDS",
            severity=Severity.ERROR,
            message=f"Triangle face index {bad_idx} lies outside vertex range [0, {n_verts - 1}].",
            subject="faces",
            measured=bad_idx,
            threshold=f"0..{n_verts - 1}",
            remediation="Remap face vertex indices after sub-mesh pruning or vertex compaction.",
        )
        return GateReport(
            gate_name=gate_name,
            domain=DOMAIN,
            verdict=Verdict.FAIL,
            summary=f"Face vertex index {bad_idx} out of bounds [0, {n_verts - 1}].",
            metrics={"num_vertices": n_verts, "num_faces": n_faces},
            findings=(finding,),
        )

    findings: list[Finding] = []

    if raw_expected_comp is not None and (
        isinstance(raw_expected_comp, bool)
        or not isinstance(raw_expected_comp, int)
        or raw_expected_comp < 1
    ):
        findings.append(
            Finding(
                code="MESH_INVALID_ARRAYS",
                severity=Severity.ERROR,
                message=f"expected_components ({raw_expected_comp!r}) must be an integer >= 1.",
                subject="expected_components",
                remediation="Set expected_components to a positive integer shell count.",
            )
        )

    expected_components = (
        int(raw_expected_comp)
        if isinstance(raw_expected_comp, int) and not isinstance(raw_expected_comp, bool)
        else None
    )
    expected_euler = (
        int(raw_expected_euler)
        if isinstance(raw_expected_euler, int) and not isinstance(raw_expected_euler, bool)
        else None
    )

    directed_counts: Counter[tuple[int, int]] = Counter()
    undirected_counts: Counter[tuple[int, int]] = Counter()
    degenerate_faces = 0
    referenced_verts: set[int] = set()

    v0 = verts[faces[:, 0]]
    v1 = verts[faces[:, 1]]
    v2 = verts[faces[:, 2]]
    cross_normals = np.cross(v1 - v0, v2 - v0)
    double_areas = np.linalg.norm(cross_normals, axis=1)
    signed_volume = float(np.sum(np.einsum("ij,ij->i", v0, cross_normals)) / 6.0)

    for f_idx in range(n_faces):
        i0, i1, i2 = int(faces[f_idx, 0]), int(faces[f_idx, 1]), int(faces[f_idx, 2])
        referenced_verts.update((i0, i1, i2))
        if i0 == i1 or i1 == i2 or i2 == i0 or float(double_areas[f_idx]) <= 1.0e-12:
            degenerate_faces += 1
        for u, v in ((i0, i1), (i1, i2), (i2, i0)):
            if u != v:
                directed_counts[(u, v)] += 1
                edge_key = (u, v) if u < v else (v, u)
                undirected_counts[edge_key] += 1

    if degenerate_faces > 0:
        findings.append(
            Finding(
                code="MESH_DEGENERATE_TRIANGLES",
                severity=Severity.ERROR,
                message=f"Detected {degenerate_faces} zero-area or duplicate-vertex triangle(s).",
                subject="faces",
                measured=degenerate_faces,
                threshold=0,
                remediation="Weld duplicate vertices and remove zero-area sliver triangles.",
            )
        )

    unreferenced_count = n_verts - len(referenced_verts)
    if unreferenced_count > 0 and not allow_unreferenced_vertices:
        findings.append(
            Finding(
                code="MESH_ORPHANED_VERTICES",
                severity=Severity.ERROR,
                message=(
                    f"Mesh contains {unreferenced_count} unreferenced orphan vertex/vertices "
                    f"indicating incomplete sub-mesh export or face drop."
                ),
                subject="vertices",
                measured=unreferenced_count,
                threshold=0,
                remediation="Compact unreferenced vertices or verify all sub-mesh faces exported.",
            )
        )

    boundary_edges = 0
    non_manifold_edges = 0
    winding_flips = 0
    for (u, v), total_inc in undirected_counts.items():
        fwd = directed_counts.get((u, v), 0)
        rev = directed_counts.get((v, u), 0)
        if total_inc == 1:
            boundary_edges += 1
        elif total_inc != 2:
            non_manifold_edges += 1
        elif fwd != 1 or rev != 1:
            winding_flips += 1

    if boundary_edges > 0:
        findings.append(
            Finding(
                code="MESH_OPEN_BOUNDARY_EDGES",
                severity=Severity.ERROR,
                message=(
                    f"Surface mesh is not watertight: found {boundary_edges} unpaired open "
                    f"boundary edge(s)."
                ),
                subject="half_edges",
                measured=boundary_edges,
                threshold=0,
                remediation="Stitch open boundary loops and verify boolean/tessellation seams.",
            )
        )

    if non_manifold_edges > 0 or winding_flips > 0:
        findings.append(
            Finding(
                code="MESH_NON_MANIFOLD_OR_WINDING_FLIP",
                severity=Severity.ERROR,
                message=(
                    f"Half-edge pairing failed: {non_manifold_edges} non-manifold edge(s) and "
                    f"{winding_flips} inconsistent-winding edge(s)."
                ),
                subject="half_edges",
                measured=non_manifold_edges + winding_flips,
                threshold=0,
                remediation=(
                    "Ensure every undirected edge belongs to 2 consistently oriented faces "
                    "with opposite half-edges (u, v) and (v, u)."
                ),
            )
        )

    connected_components = _count_face_components(faces)
    if expected_components is not None and connected_components != expected_components:
        findings.append(
            Finding(
                code="SILENT_SUBMESH_COMPONENT_MISMATCH",
                severity=Severity.ERROR,
                message=(
                    f"Mesh contains {connected_components} connected component(s), expected "
                    f"{expected_components} (possible silent multi-body sub-mesh drop)."
                ),
                subject="expected_components",
                measured=connected_components,
                threshold=expected_components,
                remediation=(
                    "Export all solids in multi-body CAD assemblies instead of taking only the "
                    "first tessellated primitive."
                ),
            )
        )

    n_edges = len(undirected_counts)
    active_v = len(referenced_verts)
    euler_chi = active_v - n_edges + n_faces

    if expected_euler is not None and euler_chi != expected_euler:
        findings.append(
            Finding(
                code="MESH_EULER_CHARACTERISTIC_MISMATCH",
                severity=Severity.ERROR,
                message=(
                    f"Euler characteristic chi = V - E + F = {euler_chi} != "
                    f"expected_euler {expected_euler}."
                ),
                subject="euler_characteristic",
                measured=euler_chi,
                threshold=expected_euler,
                remediation="Inspect genus changes, missing handles, or unmerged seam vertices.",
            )
        )
    elif boundary_edges == 0 and non_manifold_edges == 0 and winding_flips == 0:
        # For C closed orientable 2-manifold shells, chi = sum_{c=1}^C (2 - 2*g_c) <= 2*C and even.
        max_closed_chi = 2 * connected_components
        if euler_chi % 2 != 0 or euler_chi > max_closed_chi:
            findings.append(
                Finding(
                    code="MESH_EULER_CHARACTERISTIC_MISMATCH",
                    severity=Severity.ERROR,
                    message=(
                        f"Closed orientable mesh with {connected_components} component(s) "
                        f"produced impossible Euler characteristic chi={euler_chi} "
                        f"(expected even chi <= {max_closed_chi})."
                    ),
                    subject="euler_characteristic",
                    measured=euler_chi,
                    threshold=max_closed_chi,
                    remediation=(
                        "Split pinch-point non-manifold vertices sharing disconnected fans."
                    ),
                )
            )

    if signed_volume <= min_signed_volume:
        findings.append(
            Finding(
                code="MESH_NONPOSITIVE_SIGNED_VOLUME",
                severity=Severity.ERROR,
                message=(
                    f"Signed enclosed volume {signed_volume:.6e} <= {min_signed_volume:.6e} "
                    f"(inverted face normals or collapsed shell)."
                ),
                subject="signed_volume",
                measured=round(signed_volume, 9),
                threshold=min_signed_volume,
                remediation="Orient triangle winding consistently outward so signed volume > 0.",
            )
        )

    verdict = Verdict.FAIL if findings else Verdict.PASS
    return GateReport(
        gate_name=gate_name,
        domain=DOMAIN,
        verdict=verdict,
        summary=(
            f"Mesh V={active_v}, E={n_edges}, F={n_faces}, chi={euler_chi}, "
            f"components={connected_components}, boundary_edges={boundary_edges}, "
            f"volume={signed_volume:.4e}."
        ),
        metrics={
            "num_vertices": n_verts,
            "active_vertices": active_v,
            "num_edges": n_edges,
            "num_faces": n_faces,
            "euler_characteristic": euler_chi,
            "connected_components": connected_components,
            "boundary_edges": boundary_edges,
            "non_manifold_edges": non_manifold_edges,
            "winding_flips": winding_flips,
            "degenerate_faces": degenerate_faces,
            "signed_volume": round(signed_volume, 9),
        },
        findings=tuple(findings),
    )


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


@register_gate(
    name="optics.nyquist_propagation",
    domain=DOMAIN,
    description=(
        "Audits angular-spectrum and Fresnel wave-optics grid pitch dx against wavelength, "
        "aperture width L, propagation distance z, and Nyquist chirp phase steps |dphi| <= pi."
    ),
    source_repos=("differentiable-optics", "proximafusion/raytrax"),
)
def check_nyquist_propagation(params: dict[str, Any], _base_dir: Path) -> GateReport:
    """Verify wave-optics Nyquist transfer/impulse sampling bounds and unwrapped phase steps."""
    gate_name = "optics.nyquist_propagation"
    wavelength_m = float(params.get("wavelength_m", 532.0e-9))
    dx_m = float(params.get("dx_m", 5.0e-6))
    raw_grid_n = params.get("grid_size", 256)
    pad_factor = float(params.get("pad_factor", 1.0))
    propagation_z_m = float(params.get("propagation_z_m", 0.006))
    propagator = str(params.get("propagator", "angular_spectrum")).strip().lower()

    if isinstance(raw_grid_n, bool) or not isinstance(raw_grid_n, int) or raw_grid_n < 2:
        finding = Finding(
            code="OPTICS_INVALID_GRID",
            severity=Severity.ERROR,
            message=f"grid_size ({raw_grid_n!r}) must be an integer >= 2.",
            subject="grid_size",
            remediation="Specify an integer spatial FFT grid_size >= 2.",
        )
        return GateReport(
            gate_name=gate_name,
            domain=DOMAIN,
            verdict=Verdict.FAIL,
            summary="Invalid spatial grid_size for wave-optics Nyquist audit.",
            findings=(finding,),
        )

    grid_n = int(raw_grid_n)
    raw_aperture = params.get("aperture_width_m")
    aperture_l_m = float(raw_aperture) if raw_aperture is not None else float(grid_n * dx_m)

    if (
        not all(
            math.isfinite(v)
            for v in (wavelength_m, dx_m, pad_factor, propagation_z_m, aperture_l_m)
        )
        or wavelength_m <= 0.0
        or dx_m <= 0.0
        or aperture_l_m <= 0.0
        or pad_factor < 1.0
        or propagation_z_m < 0.0
        or propagator not in ("angular_spectrum", "transfer_function", "impulse_response")
    ):
        finding = Finding(
            code="OPTICS_INVALID_GRID",
            severity=Severity.ERROR,
            message=(
                "wavelength_m > 0, dx_m > 0, aperture_width_m > 0, pad_factor >= 1.0, "
                "propagation_z_m >= 0, and propagator in "
                "('angular_spectrum', 'transfer_function', 'impulse_response') are required."
            ),
            subject="wavelength_m",
            remediation="Supply positive physical wave-optics grid parameters.",
        )
        return GateReport(
            gate_name=gate_name,
            domain=DOMAIN,
            verdict=Verdict.FAIL,
            summary="Invalid or non-positive optical propagation parameters.",
            findings=(finding,),
        )

    l_eff_m = aperture_l_m * pad_factor
    inv_lambda_sq = 1.0 / (wavelength_m * wavelength_m)
    nyquist_corner_sq = 1.0 / (2.0 * dx_m * dx_m)
    radicand = max(0.0, inv_lambda_sq - nyquist_corner_sq)
    z_critical_m = l_eff_m * dx_m * math.sqrt(radicand)
    fresnel_z_critical_m = (l_eff_m * dx_m) / wavelength_m
    impulse_max_dx_m = (
        wavelength_m * math.sqrt(propagation_z_m * propagation_z_m + 0.5 * l_eff_m * l_eff_m)
    ) / l_eff_m

    findings: list[Finding] = []
    if radicand <= 0.0:
        # Grid pitch dx <= lambda / sqrt(2) enters evanescent corner regime; use band-limited ASM
        max_chirp_step_rad = (math.pi * wavelength_m * propagation_z_m) / (dx_m * l_eff_m)
    elif propagator in ("angular_spectrum", "transfer_function"):
        max_chirp_step_rad = (
            math.pi * (propagation_z_m / z_critical_m) if z_critical_m > 0.0 else 0.0
        )
    else:
        max_chirp_step_rad = (
            math.pi * (z_critical_m / propagation_z_m) if propagation_z_m > 1.0e-18 else math.inf
        )

    if propagator in ("angular_spectrum", "transfer_function"):
        if radicand > 0.0 and propagation_z_m > z_critical_m * (1.0 + 1.0e-9):
            min_pad = math.ceil(propagation_z_m / max(z_critical_m / pad_factor, 1.0e-18))
            findings.append(
                Finding(
                    code="NYQUIST_PHASE_ALIASING",
                    severity=Severity.ERROR,
                    message=(
                        f"Transfer-function angular-spectrum propagation z={propagation_z_m:.5f} m "
                        f"exceeds Nyquist critical distance z_critical={z_critical_m:.5f} m "
                        f"(edge phase step {max_chirp_step_rad:.3f} rad > pi), causing wrap-around "
                        f"phase-aliasing ghosts."
                    ),
                    subject="propagation_z_m",
                    measured=round(max_chirp_step_rad, 6),
                    threshold=round(math.pi, 6),
                    remediation=(
                        f"Apply band-limited ASM frequency masking, zero-pad aperture by at least "
                        f"pad_factor >= {min_pad}, or switch to impulse-response propagation."
                    ),
                )
            )
        elif radicand <= 0.0 and max_chirp_step_rad > math.pi * (1.0 + 1.0e-9):
            findings.append(
                Finding(
                    code="NYQUIST_PHASE_ALIASING",
                    severity=Severity.ERROR,
                    message=(
                        f"Sub-wavelength corner grid (dx={dx_m:.3e} m) exceeds Fresnel chirp "
                        f"Nyquist step ({max_chirp_step_rad:.3f} rad > pi) "
                        f"at z={propagation_z_m:.5f} m."
                    ),
                    subject="propagation_z_m",
                    measured=round(max_chirp_step_rad, 6),
                    threshold=round(math.pi, 6),
                    remediation=(
                        "Zero-pad the FFT window and filter evanescent frequencies "
                        "k_x^2 + k_y^2 > k^2."
                    ),
                )
            )
    else:
        # Direct-space impulse-response sampling requires dx <= lambda * sqrt(z^2 + L^2/2) / L
        if dx_m > impulse_max_dx_m * (1.0 + 1.0e-9):
            findings.append(
                Finding(
                    code="NYQUIST_PHASE_ALIASING",
                    severity=Severity.ERROR,
                    message=(
                        f"Impulse-response grid pitch dx={dx_m:.3e} m exceeds Nyquist spatial "
                        f"sampling bound {impulse_max_dx_m:.3e} m at z={propagation_z_m:.5f} m."
                    ),
                    subject="dx_m",
                    measured=dx_m,
                    threshold=round(impulse_max_dx_m, 10),
                    remediation=(
                        "Refine spatial pixel pitch dx_m or use transfer-function angular-spectrum "
                        "propagation for near-field distances z < z_critical."
                    ),
                )
            )

    raw_phase_field = params.get("phase_field")
    measured_field_step = 0.0
    if raw_phase_field is not None:
        try:
            phase_arr = as_f64_array(raw_phase_field)
        except (ValueError, TypeError):
            phase_arr = np.array([math.nan], dtype=np.float64)
        if phase_arr.ndim not in (1, 2) or phase_arr.size < 2 or not np.all(np.isfinite(phase_arr)):
            findings.append(
                Finding(
                    code="OPTICS_INVALID_GRID",
                    severity=Severity.ERROR,
                    message="phase_field must be a finite 1D or 2D unwrapped phase array.",
                    subject="phase_field",
                    remediation="Pass a finite 1D or 2D phase_field in radians.",
                )
            )
        else:
            if phase_arr.ndim == 1:
                measured_field_step = float(np.max(np.abs(np.diff(phase_arr))))
            else:
                dx_step = (
                    float(np.max(np.abs(np.diff(phase_arr, axis=1))))
                    if phase_arr.shape[1] > 1
                    else 0.0
                )
                dy_step = (
                    float(np.max(np.abs(np.diff(phase_arr, axis=0))))
                    if phase_arr.shape[0] > 1
                    else 0.0
                )
                measured_field_step = max(dx_step, dy_step)
            if measured_field_step > math.pi * (1.0 + 1.0e-9):
                findings.append(
                    Finding(
                        code="PHASE_MASK_GRADIENT_ALIASING",
                        severity=Severity.ERROR,
                        message=(
                            f"Phase mask adjacent pixel jump {measured_field_step:.4f} rad > pi "
                            f"aliases high-angle diffraction orders."
                        ),
                        subject="phase_field",
                        measured=round(measured_field_step, 6),
                        threshold=round(math.pi, 6),
                        remediation=(
                            "Subsample phase mask onto finer dx_m or regularize phase slope."
                        ),
                    )
                )

    safe_chirp = round(max_chirp_step_rad, 6) if math.isfinite(max_chirp_step_rad) else 1.0e12
    verdict = Verdict.FAIL if findings else Verdict.PASS
    return GateReport(
        gate_name=gate_name,
        domain=DOMAIN,
        verdict=verdict,
        summary=(
            f"Wave-optics {propagator} audit: z={propagation_z_m:.4f} m, "
            f"z_critical={z_critical_m:.4f} m, max_chirp_step={safe_chirp:.3f} rad."
        ),
        metrics={
            "propagator": propagator,
            "wavelength_m": wavelength_m,
            "dx_m": dx_m,
            "grid_size": grid_n,
            "effective_aperture_m": l_eff_m,
            "propagation_z_m": propagation_z_m,
            "z_critical_m": round(z_critical_m, 9),
            "fresnel_z_critical_m": round(fresnel_z_critical_m, 9),
            "impulse_max_dx_m": round(impulse_max_dx_m, 10),
            "max_chirp_phase_step_rad": safe_chirp,
            "phase_field_max_step_rad": round(measured_field_step, 6),
        },
        findings=tuple(findings),
    )


@register_gate(
    name="quantum.cptp_trace_positivity",
    domain=DOMAIN,
    description=(
        "Verifies quantum density matrices rho for Hermiticity ||rho - rho^dagger||_F, "
        "unit trace |Tr(rho) - 1|, minimum Hermitian eigenvalue lambda_min >= -tol, "
        "and physical purity Tr(rho^2) <= 1 + tol."
    ),
    source_repos=("Qiskit/qiskit", "pulser-dev/Pulser", "pasqal-io/emulators"),
)
def check_cptp_trace_positivity(params: dict[str, Any], _base_dir: Path) -> GateReport:
    """Audit density matrix rho (via `rho` or `rho_real` + `rho_imag`) for CPTP physicality."""
    gate_name = "quantum.cptp_trace_positivity"
    tol = float(params.get("tol", 1.0e-6))

    raw_rho = params.get("rho")
    raw_real = params.get("rho_real")
    raw_imag = params.get("rho_imag")

    try:
        if raw_rho is not None:
            rho = as_complex128_array(raw_rho)
        elif raw_real is not None:
            real_part = as_f64_array(raw_real)
            if raw_imag is not None:
                imag_part = as_f64_array(raw_imag)
                if imag_part.shape != real_part.shape:
                    raise ValueError(
                        f"rho_real {real_part.shape} and rho_imag {imag_part.shape} mismatch."
                    )
                rho = (real_part + 1j * imag_part).astype(np.complex128)
            else:
                rho = real_part.astype(np.complex128)
        else:
            # Default valid damped Bell-like 2-level density matrix
            rho = np.array([[0.65, 0.25 - 0.10j], [0.25 + 0.10j, 0.35]], dtype=np.complex128)
    except (ValueError, TypeError) as exc:
        finding = Finding(
            code="QUANTUM_INVALID_DENSITY_MATRIX",
            severity=Severity.ERROR,
            message=f"Density matrix input could not be coerced to complex128 matrix: {exc}",
            subject="rho",
            remediation="Pass a square 2D complex `rho` or matching 2D `rho_real` and `rho_imag`.",
        )
        return GateReport(
            gate_name=gate_name,
            domain=DOMAIN,
            verdict=Verdict.FAIL,
            summary="Malformed quantum density matrix input.",
            findings=(finding,),
        )

    if (
        rho.ndim != 2
        or rho.shape[0] == 0
        or rho.shape[0] != rho.shape[1]
        or not (np.all(np.isfinite(rho.real)) and np.all(np.isfinite(rho.imag)))
        or not math.isfinite(tol)
        or tol < 0.0
    ):
        finding = Finding(
            code="QUANTUM_INVALID_DENSITY_MATRIX",
            severity=Severity.ERROR,
            message=(
                f"Density matrix rho must be a finite non-empty square (d x d) matrix with "
                f"tol >= 0; got shape={rho.shape}, tol={tol!r}."
            ),
            subject="rho",
            remediation="Supply a finite square (d, d) density matrix and non-negative tolerance.",
        )
        return GateReport(
            gate_name=gate_name,
            domain=DOMAIN,
            verdict=Verdict.FAIL,
            summary="Invalid density matrix shape, non-finite entries, or negative tolerance.",
            findings=(finding,),
        )

    dim = int(rho.shape[0])
    rho_dag = rho.conj().T
    hermiticity_err = float(np.linalg.norm(rho - rho_dag, ord="fro"))
    tr_complex = complex(np.trace(rho))
    trace_err = float(abs(tr_complex - (1.0 + 0.0j)))

    rho_herm = 0.5 * (rho + rho_dag)
    eigvals = np.linalg.eigvalsh(rho_herm)
    min_eig = float(np.min(eigvals))
    max_eig = float(np.max(eigvals))
    purity = float(np.real(np.trace(rho @ rho)))

    findings: list[Finding] = []
    if hermiticity_err > tol:
        findings.append(
            Finding(
                code="QUANTUM_NON_HERMITIAN_DENSITY",
                severity=Severity.ERROR,
                message=(
                    f"Density matrix violates Hermiticity: ||rho - rho^dagger||_F = "
                    f"{hermiticity_err:.3e} > tol {tol:.3e}."
                ),
                subject="rho",
                measured=round(hermiticity_err, 10),
                threshold=tol,
                remediation="Symmetrize or use Kraus/Choi CPTP channel propagation.",
            )
        )

    if trace_err > tol:
        findings.append(
            Finding(
                code="QUANTUM_TRACE_DRIFT",
                severity=Severity.ERROR,
                message=(
                    f"Density matrix trace drifted from unity: |Tr(rho) - 1| = "
                    f"{trace_err:.3e} > tol {tol:.3e} (Re(Tr)={tr_complex.real:.6f})."
                ),
                subject="trace",
                measured=round(trace_err, 10),
                threshold=tol,
                remediation="Use trace-preserving Lindblad or Kraus updates and check norm leak.",
            )
        )

    if min_eig < -tol:
        findings.append(
            Finding(
                code="QUANTUM_NEGATIVE_EIGENVALUE",
                severity=Severity.ERROR,
                message=(
                    f"Density matrix has unphysical negative eigenvalue lambda_min = "
                    f"{min_eig:.6e} < -{tol:.3e}."
                ),
                subject="eigenvalues",
                measured=round(min_eig, 10),
                threshold=-tol,
                remediation=(
                    "Reduce master-equation solver timestep, tighten ODE tolerances, or "
                    "evolve via completely positive Kraus operators."
                ),
            )
        )

    min_purity_floor = (1.0 / dim) - max(tol, 10.0 * trace_err)
    if purity > 1.0 + tol or (trace_err <= tol and purity < min_purity_floor - tol):
        findings.append(
            Finding(
                code="QUANTUM_UNPHYSICAL_PURITY",
                severity=Severity.ERROR,
                message=(
                    f"Density matrix purity Tr(rho^2) = {purity:.6f} lies outside physical "
                    f"interval [1/{dim}, 1] (tol={tol:.3e})."
                ),
                subject="purity",
                measured=round(purity, 10),
                threshold=1.0 + tol,
                remediation=(
                    "Check coherence damping terms so off-diagonal elements satisfy "
                    "|rho_ij|^2 <= rho_ii rho_jj."
                ),
            )
        )

    verdict = Verdict.FAIL if findings else Verdict.PASS
    return GateReport(
        gate_name=gate_name,
        domain=DOMAIN,
        verdict=verdict,
        summary=(
            f"d={dim} density matrix: |Tr(rho)-1|={trace_err:.2e}, "
            f"||rho-rho^dag||_F={hermiticity_err:.2e}, lambda_min={min_eig:.3e}, "
            f"purity={purity:.4f}."
        ),
        metrics={
            "hilbert_dim": dim,
            "trace_real": round(float(tr_complex.real), 10),
            "trace_imag": round(float(tr_complex.imag), 10),
            "trace_error": round(trace_err, 10),
            "hermiticity_fro_error": round(hermiticity_err, 10),
            "min_eigenvalue": round(min_eig, 10),
            "max_eigenvalue": round(max_eig, 10),
            "purity": round(purity, 10),
            "tol": tol,
        },
        findings=tuple(findings),
    )
