# Copyright 2026 Zuhal Karadavut
# SPDX-License-Identifier: Apache-2.0
"""Shared constants, array helpers, and Kabsch SE(3) alignment for bio_imaging."""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray

from invaria.core.array_io import as_f64_array

_DOMAIN = "bio_imaging"
_ENGH_HUBER_MIN_A: float = 1.20
_ENGH_HUBER_MAX_A: float = 1.70
_MIN_NONBONDED_HEAVY_A: float = 1.85
_MIN_PEPTIDE_CN_A: float = 1.15
_MIN_L_CHIRAL_DET_A3: float = 0.15
_TEMPLATE_NORM_TOL: float = 1e-3
_SO3_FRO_TOL: float = 1e-4
_SO3_MIN_DET: float = 0.999
_MOROZOV_OVERFIT_FLOOR: float = 0.2


def _ensure_sequence_not_scalar_container(raw: Any, field_name: str) -> list[Any]:
    if isinstance(raw, (str, bytes, bytearray, dict)):
        raise ValueError(f"Parameter '{field_name}' must be a sequence, not {type(raw).__name__}.")
    return list(raw)


def _safe_float_array(raw: Any) -> NDArray[np.float64] | None:
    try:
        return as_f64_array(raw)
    except (ValueError, TypeError):
        return None


def _default_l_residues() -> list[dict[str, Any]]:
    """Construct two standard PDB L-amino-acid backbone + C-beta residues in Angstroms."""
    return [
        {
            "name": "ALA",
            "res_id": 1,
            "N": [-0.525, 1.363, 0.0],
            "CA": [0.0, 0.0, 0.0],
            "C": [1.526, 0.0, 0.0],
            "CB": [-0.513, -0.774, -1.205],
        },
        {
            "name": "VAL",
            "res_id": 2,
            "N": [3.275, 1.363, 0.0],
            "CA": [3.800, 0.0, 0.0],
            "C": [5.326, 0.0, 0.0],
            "CB": [3.287, -0.774, -1.205],
        },
    ]


def kabsch_aligned_rmsd(
    coords_a: NDArray[np.float64],
    coords_b: NDArray[np.float64],
) -> float:
    """Compute exact proper-SE(3) Kabsch SVD aligned RMSD between two (N, 3) point clouds."""
    if coords_a.shape != coords_b.shape or coords_a.ndim != 2 or coords_a.shape[1] != 3:
        msg = (
            f"Expected matching (N, 3) coordinate arrays, got {coords_a.shape} vs {coords_b.shape}."
        )
        raise ValueError(msg)
    if coords_a.shape[0] == 0:
        return 0.0

    a_centered = coords_a - np.mean(coords_a, axis=0, keepdims=True)
    b_centered = coords_b - np.mean(coords_b, axis=0, keepdims=True)
    covariance = a_centered.T @ b_centered
    u_mat, _, vt_mat = np.linalg.svd(covariance)
    reflection_fix = 1.0 if float(np.linalg.det(vt_mat.T @ u_mat.T)) >= 0.0 else -1.0
    correction = np.diag(np.array([1.0, 1.0, reflection_fix], dtype=np.float64))
    rotation = vt_mat.T @ correction @ u_mat.T
    aligned = a_centered @ rotation.T
    diff = aligned - b_centered
    return float(np.sqrt(np.mean(np.sum(diff * diff, axis=1))))
