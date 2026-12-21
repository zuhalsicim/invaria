# Copyright 2026 Zuhal Karadavut
# SPDX-License-Identifier: Apache-2.0
"""Unit tests for protein stereochemistry, E(3) equivariance, and Morozov tomography."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pytest
from numpy.typing import NDArray

from invaria.core.catalog import GATE_CATALOG
from invaria.core.models import Severity, Verdict
from invaria.core.runner import run_single_gate


def _valid_l_alanine(res_id: int = 1) -> dict[str, object]:
    return {
        "name": "ALA",
        "res_id": res_id,
        "N": [0.0, 1.3746, 0.4860],
        "CA": [0.0, 0.0, 0.0],
        "C": [-1.2452, -0.7189, 0.5083],
        "CB": [1.2419, -0.7170, 0.5070],
    }


def test_structure_stereochemistry_clean_pass() -> None:
    solo = [
        [0.0, 0.0, 0.0],
        [1.5, 0.0, 0.0],
        [1.5, 1.4, 0.5],
        [0.2, -1.1, 1.3],
    ]
    # Apply an exact proper 90-degree SO(3) rotation + translation: Kabsch RMSD must stay 0.
    rot_z90 = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    batch = (np.asarray(solo, dtype=np.float64) @ rot_z90.T + np.array([4.0, -2.0, 1.0])).tolist()

    report = run_single_gate(
        "bio.structure_stereochemistry",
        {
            "polymer_length": 20,
            "pocket_indices": [1, 8, 20],
            "paired_msa_rows": [
                [["A", 1], ["B", 1]],
                [["A", 2], ["B", 4]],
            ],
            "residues": [_valid_l_alanine(1)],
            "template_vectors": [[1.0, 0.0, 0.0], [0.0, 0.6, 0.8]],
            "solo_coords": solo,
            "batch_coords": batch,
            "max_seed_rmsd": 1e-5,
        },
    )
    assert report.verdict == Verdict.PASS
    assert report.findings == ()
    assert float(report.metrics["kabsch_rmsd_a"]) <= 1e-5


def test_structure_stereochemistry_pocket_bounds_and_bool_rejection() -> None:
    report = run_single_gate(
        "bio.structure_stereochemistry",
        {
            "polymer_length": 15,
            "pocket_indices": [0, 16, True, 5],
            "residues": [_valid_l_alanine(1)],
        },
    )
    assert report.verdict == Verdict.FAIL
    codes = [f.code for f in report.findings]
    assert codes.count("POCKET_INDEX_OUT_OF_RANGE") == 3


def test_structure_stereochemistry_duplicate_paired_msa() -> None:
    report = run_single_gate(
        "bio.structure_stereochemistry",
        {
            "paired_msa_rows": [
                [("A", 3), ("B", 1)],
                [("A", 3), ("B", 2)],
            ],
            "residues": [_valid_l_alanine(1)],
        },
    )
    assert report.verdict == Verdict.FAIL
    assert any(f.code == "DUPLICATE_PAIRED_MSA_SEQUENCE" for f in report.findings)


def test_structure_stereochemistry_d_chiral_flip_and_abnormal_bond() -> None:
    # Swap N and C signs / mirror CB across C-alpha plane to invert signed determinant < 0,
    # and stretch CA-C bond beyond Engh-Huber [1.20, 1.70] A.
    d_flipped_stretched = {
        "name": "ALA",
        "res_id": 7,
        "N": [0.0, 1.3746, 0.4860],
        "CA": [0.0, 0.0, 0.0],
        "C": [1.8500, -0.7189, 0.5083],
        "CB": [-1.2419, -0.7170, 0.5070],
    }
    report = run_single_gate(
        "bio.structure_stereochemistry",
        {"residues": [d_flipped_stretched]},
    )
    assert report.verdict == Verdict.FAIL
    codes = {f.code for f in report.findings}
    assert "D_AMINO_ACID_CHIRAL_FLIP" in codes
    assert "ABNORMAL_BACKBONE_BOND" in codes


def test_structure_stereochemistry_template_norm_and_batch_seed_drift() -> None:
    solo = [[0.0, 0.0, 0.0], [1.5, 0.0, 0.0], [0.0, 1.5, 0.0], [0.0, 0.0, 1.5]]
    # Non-rigid conformational distortion breaking Kabsch RMSD <= 1e-4.
    batch = [[0.0, 0.0, 0.0], [1.9, 0.0, 0.0], [0.0, 1.2, 0.0], [0.0, 0.0, 1.5]]
    report = run_single_gate(
        "bio.structure_stereochemistry",
        {
            "residues": [_valid_l_alanine(1)],
            "template_vectors": [[1.0, -1.0, 1.0]],  # singleton-axis collapse ||u|| == sqrt(3)
            "solo_coords": solo,
            "batch_coords": batch,
            "max_seed_rmsd": 1e-4,
        },
    )
    assert report.verdict == Verdict.FAIL
    codes = {f.code for f in report.findings}
    assert "TEMPLATE_AXIS_NORM_VIOLATION" in codes
    assert "BATCH_SEED_DRIFT" in codes
    template_finding = next(f for f in report.findings if f.code == "TEMPLATE_AXIS_NORM_VIOLATION")
    assert math.isclose(float(template_finding.measured or 0.0), math.sqrt(3.0), rel_tol=1e-4)


def test_e3_equivariance_clean_equivariant_and_invariant_pass() -> None:
    angle = 0.6
    rot = [
        [math.cos(angle), -math.sin(angle), 0.0],
        [math.sin(angle), math.cos(angle), 0.0],
        [0.0, 0.0, 1.0],
    ]
    trans = [1.25, -0.75, 2.5]
    orig = [[1.0, 2.0, -0.5], [-1.5, 0.25, 3.0]]
    transformed = (
        np.asarray(orig, dtype=np.float64) @ np.asarray(rot, dtype=np.float64).T
        + np.asarray(trans, dtype=np.float64)
    ).tolist()

    eq_report = run_single_gate(
        "bio.e3_equivariance",
        {
            "predicted_original": orig,
            "predicted_transformed": transformed,
            "rotation_matrix": rot,
            "translation": trans,
            "mode": "equivariant",
        },
    )
    assert eq_report.verdict == Verdict.PASS
    assert eq_report.findings == ()

    inv_report = run_single_gate(
        "bio.e3_equivariance",
        {
            "predicted_original": [-14.25, -9.80],
            "predicted_transformed": [-14.25, -9.80],
            "rotation_matrix": rot,
            "translation": trans,
            "mode": "invariant",
        },
    )
    assert inv_report.verdict == Verdict.PASS
    assert inv_report.findings == ()


def test_e3_equivariance_improper_reflection_and_violation() -> None:
    reflection = [
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, -1.0],
    ]
    report = run_single_gate(
        "bio.e3_equivariance",
        {
            "predicted_original": [[1.0, 2.0, 3.0]],
            "predicted_transformed": [[1.0, 2.0, 3.0]],
            "rotation_matrix": reflection,
            "translation": [0.0, 0.0, 0.0],
            "mode": "equivariant",
        },
    )
    assert report.verdict == Verdict.FAIL
    codes = {f.code for f in report.findings}
    assert "IMPROPER_ROTATION_MATRIX" in codes
    assert "E3_EQUIVARIANCE_VIOLATION" in codes


def test_morozov_tomography_pass_underfit_and_overfit() -> None:
    forward_a = [
        [1.0, 0.0],
        [0.0, 1.0],
        [1.0, 1.0],
        [1.0, -1.0],
    ]
    x_hat = [2.0, 1.0]
    sigma = 0.05
    # Exact projection is [2.0, 1.0, 3.0, 1.0]. Add 0.8 * sigma per ray -> ratio == 0.8.
    y_consistent = [2.0 + 0.04, 1.0 - 0.04, 3.0 + 0.04, 1.0 - 0.04]
    pass_report = run_single_gate(
        "bio.morozov_tomography",
        {
            "forward_matrix": forward_a,
            "sinogram_measured": y_consistent,
            "reconstruction": x_hat,
            "noise_sigma": sigma,
            "tau": 1.25,
        },
    )
    assert pass_report.verdict == Verdict.PASS
    assert math.isclose(float(pass_report.metrics["discrepancy_ratio"]), 0.8, rel_tol=1e-5)

    # Underfit / hallucinated feature inconsistent with sinogram -> ratio > tau -> FAIL.
    y_underfit = [2.5, 1.5, 3.5, 1.5]
    fail_report = run_single_gate(
        "bio.morozov_tomography",
        {
            "forward_matrix": forward_a,
            "sinogram_measured": y_underfit,
            "reconstruction": x_hat,
            "noise_sigma": sigma,
            "tau": 1.25,
        },
    )
    assert fail_report.verdict == Verdict.FAIL
    assert any(f.code == "MOROZOV_UNDERFIT_HALLUCINATION" for f in fail_report.findings)

    # Overfitting raw noisy sinogram -> residual ~ 0 -> ratio < 0.2 -> WARNING + HOLD.
    y_exact = [2.0, 1.0, 3.0, 1.0]
    hold_report = run_single_gate(
        "bio.morozov_tomography",
        {
            "forward_matrix": forward_a,
            "sinogram_measured": y_exact,
            "reconstruction": x_hat,
            "noise_sigma": sigma,
            "tau": 1.25,
        },
    )
    assert hold_report.verdict == Verdict.HOLD
    assert len(hold_report.findings) == 1
    assert hold_report.findings[0].code == "MOROZOV_NOISE_OVERFIT"
    assert hold_report.findings[0].severity == Severity.WARNING


def _pairwise_distances_4x4(res: dict[str, Any]) -> NDArray[np.float64]:
    coords = np.asarray([res["N"], res["CA"], res["C"], res["CB"]], dtype=np.float64)
    diff = coords[:, None, :] - coords[None, :, :]
    return np.asarray(np.linalg.norm(diff, axis=-1), dtype=np.float64)


def test_pack3_real_pdb_l_alanine_vs_mirror_d_alanine_chirality_and_steric_clashes() -> None:
    pdb_l_ala = {
        "name": "ALA",
        "res_id": 1,
        "N": [-0.525, 1.363, 0.000],
        "CA": [0.000, 0.000, 0.000],
        "C": [1.526, 0.000, 0.000],
        "CB": [-0.513, -0.774, -1.205],
    }
    pdb_d_ala = {
        "name": "ALA",
        "res_id": 1,
        "N": [-0.525, 1.363, 0.000],
        "CA": [0.000, 0.000, 0.000],
        "C": [1.526, 0.000, 0.000],
        "CB": [-0.513, -0.774, 1.205],
    }

    # Verify exact 4x4 distance-matrix equality (proving distance matrices cannot see chirality).
    np.testing.assert_allclose(
        _pairwise_distances_4x4(pdb_l_ala), _pairwise_distances_4x4(pdb_d_ala)
    )

    l_rep = run_single_gate("bio.structure_stereochemistry", {"residues": [pdb_l_ala]})
    assert l_rep.verdict == Verdict.PASS
    assert float(l_rep.metrics["min_chiral_det_a3"]) == pytest.approx(2.506325, rel=1e-5)

    d_rep = run_single_gate("bio.structure_stereochemistry", {"residues": [pdb_d_ala]})
    assert d_rep.verdict == Verdict.FAIL
    assert [f.code for f in d_rep.findings] == ["D_AMINO_ACID_CHIRAL_FLIP"]
    assert float(d_rep.metrics["min_chiral_det_a3"]) == pytest.approx(-2.506325, rel=1e-5)

    # Verify catalog passing_example and failing_example residues are exact mirror enantiomers.
    cat_entry = GATE_CATALOG["bio.structure_stereochemistry"]
    cat_pass_res = cat_entry.passing_example["residues"][0]
    cat_fail_res = cat_entry.failing_example["residues"][0]
    np.testing.assert_allclose(
        _pairwise_distances_4x4(cat_pass_res),
        _pairwise_distances_4x4(cat_fail_res),
    )

    # Verify CA-CB bond length violation and non-bonded heavy-atom steric clash detection.
    stretched_cb = dict(pdb_l_ala, CB=[-5.13, -7.74, -12.05])
    cb_rep = run_single_gate("bio.structure_stereochemistry", {"residues": [stretched_cb]})
    assert cb_rep.verdict == Verdict.FAIL
    assert any(f.code == "ABNORMAL_BACKBONE_BOND" and "CA-CB" in f.subject for f in cb_rep.findings)

    collapsed_gly = {
        "name": "GLY",
        "res_id": 1,
        "N": [1.46, 0.0, 0.0],
        "CA": [0.0, 0.0, 0.0],
        "C": [1.46, 0.0, 0.0],
    }
    clash_rep = run_single_gate("bio.structure_stereochemistry", {"residues": [collapsed_gly]})
    assert clash_rep.verdict == Verdict.FAIL
    assert any(f.code == "STERIC_CLASH_DETECTED" for f in clash_rep.findings)
