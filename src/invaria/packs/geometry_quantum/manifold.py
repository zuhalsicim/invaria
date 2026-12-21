# Copyright 2026 Zuhal Karadavut
# SPDX-License-Identifier: Apache-2.0
"""Watertight half-edge CAD manifold topology, Euler characteristic, and volume gate."""

from __future__ import annotations

import math
from collections import Counter, deque
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from invaria.core.array_io import as_f64_array, as_int64_array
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
