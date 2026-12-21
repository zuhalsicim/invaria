# Copyright 2026 Zuhal Karadavut
# SPDX-License-Identifier: Apache-2.0
"""Catalog entries for the Biomolecular Geometry domain pack."""

from __future__ import annotations

from invaria.core.catalog.types import GateCatalogEntry

BIO_CATALOG: dict[str, GateCatalogEntry] = {
    "bio.structure_stereochemistry": GateCatalogEntry(
        gate_name="bio.structure_stereochemistry",
        domain="bio_imaging",
        domain_label="Biomolecular Geometry",
        plain_title="Biomolecular Stereochemistry, Pocket Bounds & Seed Stability",
        plain_why=(
            "Generative protein models and preprocessing pipelines can emit mirror-image "
            "D-amino acids, distorted backbone bonds, 0-based pocket indices, or batch-dependent "
            "coordinates while distance-based RMSD still looks reasonable. Distance matrices "
            "alone are blind to chiral reflection."
        ),
        key_params=(
            (
                "polymer_length",
                "int = 20",
                "Total polymer residue count enforcing 1-based pocket bounds [1, L].",
            ),
            (
                "pocket_indices",
                "list[int]",
                "1-based binding-pocket residue indices.",
            ),
            (
                "residues",
                "list[dict]",
                "Residue N, CA, C, and CB atom coordinates in Angstroms.",
            ),
            (
                "template_vectors",
                "list[list[float]] | None",
                "Optional 3D orientation vectors audited for unit L2 norm.",
            ),
            (
                "solo_coords / batch_coords",
                "list[list[float]] | None",
                "Optional (N, 3) coordinate runs checked for Kabsch-aligned seed drift.",
            ),
        ),
        passing_example={
            "polymer_length": 24,
            "pocket_indices": [3, 7, 14],
            "residues": [
                {
                    "name": "ALA",
                    "res_id": 1,
                    "N": [-0.525, 1.363, 0.0],
                    "CA": [0.0, 0.0, 0.0],
                    "C": [1.526, 0.0, 0.0],
                    "CB": [-0.513, -0.774, -1.205],
                }
            ],
        },
        failing_example={
            "polymer_length": 24,
            "pocket_indices": [0, 7, 14],
            "residues": [
                {
                    "name": "ALA",
                    "res_id": 1,
                    "N": [-0.525, 1.363, 0.0],
                    "CA": [0.0, 0.0, 0.0],
                    "C": [1.526, 0.0, 0.0],
                    "CB": [-0.513, -0.774, 1.205],
                }
            ],
        },
    ),
    "bio.e3_equivariance": GateCatalogEntry(
        gate_name="bio.e3_equivariance",
        domain="bio_imaging",
        domain_label="Biomolecular Geometry",
        plain_title="Proper SO(3) & SE(3) Symmetry Consistency",
        plain_why=(
            "3D molecular and medical-imaging networks easily pick up axis-aligned shortcuts "
            "from non-equivariant normalization or improper reflection frames (det(R) = -1). "
            "Testing only unrotated validation benchmarks hides physical predictions that drift "
            "when the input structure rotates in 3D space."
        ),
        key_params=(
            (
                "mode",
                "str = 'equivariant'",
                "Symmetry contract: 'equivariant' for 3D vectors or 'invariant' for scalars.",
            ),
            (
                "rotation_matrix",
                "list[list[float]]",
                "3x3 rotation matrix checked for orthogonality and det(R) = +1.",
            ),
            (
                "translation",
                "list[float] = [0.0, 0.0, 0.0]",
                "3D translation vector applied to coordinates.",
            ),
            (
                "predicted_original",
                "list[list[float]]",
                "Model predictions on original unrotated coordinates.",
            ),
            (
                "predicted_transformed",
                "list[list[float]]",
                "Model predictions on rotated and translated coordinates.",
            ),
            (
                "max_equivariance_err",
                "float = 1e-4",
                "Maximum allowed symmetry discrepancy norm.",
            ),
        ),
        passing_example={
            "mode": "equivariant",
            "rotation_matrix": [[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]],
            "translation": [1.5, -0.5, 2.0],
            "predicted_original": [[1.0, 2.0, 3.0], [-1.0, 0.5, 1.0]],
            "predicted_transformed": [[-0.5, 0.5, 5.0], [1.0, -1.5, 3.0]],
            "max_equivariance_err": 1.0e-4,
        },
        failing_example={
            "mode": "equivariant",
            "rotation_matrix": [[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]],
            "translation": [1.5, -0.5, 2.0],
            "predicted_original": [[1.0, 2.0, 3.0], [-1.0, 0.5, 1.0]],
            "predicted_transformed": [[1.0, 2.0, 3.0], [-1.0, 0.5, 1.0]],
            "max_equivariance_err": 1.0e-4,
        },
    ),
    "bio.morozov_tomography": GateCatalogEntry(
        gate_name="bio.morozov_tomography",
        domain="bio_imaging",
        domain_label="Biomolecular Geometry",
        plain_title="Morozov Discrepancy Principle for Inverse Reconstruction",
        plain_why=(
            "Learned tomographic and optical reconstructions can score well on perceptual "
            "sharpness while hallucinating structures that disagree with measured sensor rays, "
            "or while overfitting detector noise below the physical noise floor. Comparing "
            "||A x_hat - y||_2 against sqrt(m) * sigma catches both failures."
        ),
        key_params=(
            (
                "forward_matrix",
                "list[list[float]]",
                "Forward projection matrix A mapping voxels to sensor rays.",
            ),
            (
                "reconstruction",
                "list[float]",
                "Reconstructed voxel vector x_hat.",
            ),
            (
                "sinogram_measured",
                "list[float]",
                "Measured noisy ray vector y.",
            ),
            (
                "noise_sigma",
                "float = 0.02",
                "Per-ray measurement noise standard deviation.",
            ),
            (
                "tau",
                "float = 1.25",
                "Upper Morozov discrepancy ratio bound before flagging underfit or hallucination.",
            ),
        ),
        passing_example={
            "forward_matrix": [
                [1.0, 0.0, 0.5],
                [0.0, 1.0, 0.5],
                [1.0, 1.0, 0.0],
                [0.5, 0.5, 1.0],
            ],
            "reconstruction": [1.0, 0.5, 0.8],
            "sinogram_measured": [1.415, 0.915, 1.515, 1.565],
            "noise_sigma": 0.02,
            "tau": 1.25,
        },
        failing_example={
            "forward_matrix": [
                [1.0, 0.0, 0.5],
                [0.0, 1.0, 0.5],
                [1.0, 1.0, 0.0],
                [0.5, 0.5, 1.0],
            ],
            "reconstruction": [1.0, 0.5, 0.8],
            "sinogram_measured": [1.95, 1.35, 2.05, 2.10],
            "noise_sigma": 0.02,
            "tau": 1.25,
        },
    ),
}
