"""Pack 3: Biomolecular structure stereochemistry, E(3) equivariance, and Morozov tomography."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from invaria.core.models import Finding, GateReport, Severity, Verdict
from invaria.core.registry import register_gate

_DOMAIN = "bio_imaging"

_ENGH_HUBER_MIN_A: float = 1.20
_ENGH_HUBER_MAX_A: float = 1.70
_MIN_L_CHIRAL_DET_A3: float = 0.15
_TEMPLATE_NORM_TOL: float = 1e-3
_SO3_FRO_TOL: float = 1e-4
_SO3_MIN_DET: float = 0.999
_MOROZOV_OVERFIT_FLOOR: float = 0.2


def _default_l_residues() -> list[dict[str, Any]]:
    """Construct two ideal L-amino-acid backbone + C-beta coordinates in Angstroms."""
    return [
        {
            "name": "ALA",
            "res_id": 1,
            "N": [0.0, 1.3746, 0.4860],
            "CA": [0.0, 0.0, 0.0],
            "C": [-1.2452, -0.7189, 0.5083],
            "CB": [1.2419, -0.7170, 0.5070],
        },
        {
            "name": "VAL",
            "res_id": 2,
            "N": [3.8000, 1.3746, 0.4860],
            "CA": [3.8000, 0.0, 0.0],
            "C": [2.5548, -0.7189, 0.5083],
            "CB": [5.0419, -0.7170, 0.5070],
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


@register_gate(
    name="bio.structure_stereochemistry",
    domain=_DOMAIN,
    description=(
        "Audits 1-based pocket residue bounds, paired MSA uniqueness, L-amino-acid "
        "tetrahedral chirality and Engh-Huber backbone bond lengths, unit-norm template "
        "vectors, and Kabsch-aligned batch-vs-solo coordinate seed stability."
    ),
    source_repos=("boltz-invariants-gate", "verified-bio-ledger"),
)
def gate_structure_stereochemistry(params: dict[str, Any], base_dir: Path) -> GateReport:
    """Verify biomolecular schema, stereochemistry, template axes, and seed determinism."""
    del base_dir
    findings: list[Finding] = []

    raw_polymer_len = params.get("polymer_length", 20)
    polymer_length = (
        int(raw_polymer_len)
        if isinstance(raw_polymer_len, int) and not isinstance(raw_polymer_len, bool)
        else 20
    )
    pocket_indices_raw: list[Any] = list(params.get("pocket_indices", [4, 8, 12]))
    paired_msa_rows: list[list[Any]] | None = params.get("paired_msa_rows")
    residues: list[dict[str, Any]] = list(params.get("residues", _default_l_residues()))
    template_vectors: list[list[float]] | None = params.get("template_vectors")
    solo_coords_raw: list[list[float]] | None = params.get("solo_coords")
    batch_coords_raw: list[list[float]] | None = params.get("batch_coords")
    max_seed_rmsd = float(params.get("max_seed_rmsd", 1e-4))

    # 1. 1-based pocket index bounds and strict int check (excluding bool).
    invalid_pockets = 0
    for pos, idx in enumerate(pocket_indices_raw):
        if isinstance(idx, bool) or not isinstance(idx, int) or idx < 1 or idx > polymer_length:
            invalid_pockets += 1
            findings.append(
                Finding(
                    code="POCKET_INDEX_OUT_OF_RANGE",
                    severity=Severity.ERROR,
                    message=(
                        f"Pocket index {idx!r} at position {pos} violates 1-based integer "
                        f"polymer bounds [1, {polymer_length}]."
                    ),
                    subject=f"pocket_indices[{pos}]",
                    measured=repr(idx),
                    threshold=f"1..{polymer_length}",
                    remediation=(
                        "Convert 0-based or non-integer pocket indices to strict 1-based "
                        "integers within [1, polymer_length]."
                    ),
                )
            )

    # 2. Paired MSA duplicate (chain_id, seq_idx) emission audit across rows.
    duplicate_msa_emissions = 0
    if paired_msa_rows is not None:
        seen_emissions: dict[tuple[str, int], int] = {}
        for row_idx, row in enumerate(paired_msa_rows):
            for entry in row:
                if not isinstance(entry, (list, tuple)) or len(entry) != 2:
                    continue
                chain_id_raw, seq_idx_raw = entry[0], entry[1]
                if seq_idx_raw is None or isinstance(seq_idx_raw, bool):
                    continue
                seq_idx = int(seq_idx_raw)
                if seq_idx < 0:
                    continue
                key = (str(chain_id_raw), seq_idx)
                if key in seen_emissions:
                    duplicate_msa_emissions += 1
                    findings.append(
                        Finding(
                            code="DUPLICATE_PAIRED_MSA_SEQUENCE",
                            severity=Severity.ERROR,
                            message=(
                                f"Paired MSA emitted ({key[0]!r}, {key[1]}) in row {row_idx} "
                                f"after prior emission in row {seen_emissions[key]}."
                            ),
                            subject=f"{key[0]}:{key[1]}",
                            measured=row_idx,
                            threshold="unique (chain_id, seq_idx) across rows",
                            remediation=(
                                "Track visited (chain_id, seq_idx) pairs per chain during "
                                "greedy or taxonomic MSA pairing."
                            ),
                        )
                    )
                else:
                    seen_emissions[key] = row_idx

    # 3. L-amino-acid tetrahedral chirality and Engh-Huber backbone bond lengths.
    chiral_flips = 0
    abnormal_bonds = 0
    min_chiral_det: float | None = None
    for res_pos, res in enumerate(residues):
        res_name = str(res.get("name", "UNK")).upper()
        res_id = res.get("res_id", res_pos + 1)
        subject = f"{res_name}{res_id}"
        if not all(atom in res for atom in ("N", "CA", "C")):
            abnormal_bonds += 1
            findings.append(
                Finding(
                    code="ABNORMAL_BACKBONE_BOND",
                    severity=Severity.ERROR,
                    message=f"Residue {subject} is missing required backbone atoms N, CA, or C.",
                    subject=subject,
                    remediation="Provide 3D Cartesian coordinates for N, CA, and C atoms.",
                )
            )
            continue

        p_n = np.asarray(res["N"], dtype=np.float64)
        p_ca = np.asarray(res["CA"], dtype=np.float64)
        p_c = np.asarray(res["C"], dtype=np.float64)
        if p_n.shape != (3,) or p_ca.shape != (3,) or p_c.shape != (3,):
            abnormal_bonds += 1
            findings.append(
                Finding(
                    code="ABNORMAL_BACKBONE_BOND",
                    severity=Severity.ERROR,
                    message=f"Residue {subject} backbone atoms must be 3D vectors.",
                    subject=subject,
                    remediation="Ensure N, CA, and C coordinates each have length 3.",
                )
            )
            continue

        d_n_ca = float(np.linalg.norm(p_n - p_ca))
        d_ca_c = float(np.linalg.norm(p_c - p_ca))
        for bond_label, dist in (("N-CA", d_n_ca), ("CA-C", d_ca_c)):
            if not math.isfinite(dist) or dist < _ENGH_HUBER_MIN_A or dist > _ENGH_HUBER_MAX_A:
                abnormal_bonds += 1
                findings.append(
                    Finding(
                        code="ABNORMAL_BACKBONE_BOND",
                        severity=Severity.ERROR,
                        message=(
                            f"Residue {subject} {bond_label} bond length {dist:.4f} A lies "
                            f"outside Engh-Huber bounds "
                            f"[{_ENGH_HUBER_MIN_A:.2f}, {_ENGH_HUBER_MAX_A:.2f}] A."
                        ),
                        subject=f"{subject}:{bond_label}",
                        measured=round(dist, 5),
                        threshold=f"[{_ENGH_HUBER_MIN_A:.2f}, {_ENGH_HUBER_MAX_A:.2f}]",
                        remediation=(
                            "Relax backbone geometry or reject unphysical diffusion conformers."
                        ),
                    )
                )

        if res_name != "GLY" and "CB" in res and res["CB"] is not None:
            p_cb = np.asarray(res["CB"], dtype=np.float64)
            if p_cb.shape != (3,):
                chiral_flips += 1
                findings.append(
                    Finding(
                        code="D_AMINO_ACID_CHIRAL_FLIP",
                        severity=Severity.ERROR,
                        message=f"Residue {subject} CB coordinate must be a 3D vector.",
                        subject=f"{subject}:CA",
                        remediation="Provide a 3D coordinate vector for CB.",
                    )
                )
                continue
            tet_mat = np.stack([p_n - p_ca, p_c - p_ca, p_cb - p_ca], axis=0)
            signed_det = float(np.linalg.det(tet_mat))
            min_chiral_det = (
                signed_det if min_chiral_det is None else min(min_chiral_det, signed_det)
            )
            if not math.isfinite(signed_det) or signed_det < _MIN_L_CHIRAL_DET_A3:
                chiral_flips += 1
                findings.append(
                    Finding(
                        code="D_AMINO_ACID_CHIRAL_FLIP",
                        severity=Severity.ERROR,
                        message=(
                            f"Residue {subject} violates L-amino-acid C-alpha stereochemistry: "
                            f"det([N-CA, C-CA, CB-CA]) = {signed_det:.4f} A^3 "
                            f"(expected > +{_MIN_L_CHIRAL_DET_A3:.2f} A^3)."
                        ),
                        subject=f"{subject}:CA",
                        measured=round(signed_det, 5),
                        threshold=_MIN_L_CHIRAL_DET_A3,
                        remediation=(
                            "Enforce L-chiral improper torsion constraints during structure "
                            "generation and post-filtering."
                        ),
                    )
                )

    # 4. Template unit-vector norm verification (catching singleton-axis sqrt(3) collapse).
    template_norm_violations = 0
    max_template_norm_err = 0.0
    if template_vectors is not None:
        sqrt3 = math.sqrt(3.0)
        for vec_idx, vec in enumerate(template_vectors):
            arr = np.asarray(vec, dtype=np.float64)
            norm = float(np.linalg.norm(arr)) if arr.size > 0 else 0.0
            err = abs(norm - 1.0) if math.isfinite(norm) else math.inf
            max_template_norm_err = max(max_template_norm_err, err)
            if not math.isfinite(norm) or err > _TEMPLATE_NORM_TOL:
                template_norm_violations += 1
                collapse_hint = (
                    " (matches singleton-axis +/-1 sign collapse ||u||_2 == sqrt(3))"
                    if math.isfinite(norm) and abs(norm - sqrt3) < 1e-2
                    else ""
                )
                findings.append(
                    Finding(
                        code="TEMPLATE_AXIS_NORM_VIOLATION",
                        severity=Severity.ERROR,
                        message=(
                            f"Template direction vector {vec_idx} has L2 norm {norm:.5f} != 1.0"
                            f"{collapse_hint}."
                        ),
                        subject=f"template_vectors[{vec_idx}]",
                        measured=round(norm, 6) if math.isfinite(norm) else "non-finite",
                        threshold=f"1.0 +/- {_TEMPLATE_NORM_TOL}",
                        remediation=(
                            "Normalize template vectors along the 3D coordinate axis rather "
                            "than a trailing singleton dimension."
                        ),
                    )
                )

    # 5. Solo-vs-batch Kabsch SVD aligned RMSD seed-drift check.
    aligned_rmsd = 0.0
    if solo_coords_raw is not None or batch_coords_raw is not None:
        if solo_coords_raw is None or batch_coords_raw is None:
            findings.append(
                Finding(
                    code="BATCH_SEED_DRIFT",
                    severity=Severity.ERROR,
                    message="Both solo_coords and batch_coords must be supplied together.",
                    subject="coordinates",
                    remediation="Provide matching (N, 3) solo_coords and batch_coords arrays.",
                )
            )
        else:
            solo_arr = np.asarray(solo_coords_raw, dtype=np.float64)
            batch_arr = np.asarray(batch_coords_raw, dtype=np.float64)
            if (
                solo_arr.shape != batch_arr.shape
                or solo_arr.ndim != 2
                or solo_arr.shape[1] != 3
                or not np.all(np.isfinite(solo_arr))
                or not np.all(np.isfinite(batch_arr))
            ):
                findings.append(
                    Finding(
                        code="BATCH_SEED_DRIFT",
                        severity=Severity.ERROR,
                        message=(
                            f"Invalid or mismatched solo/batch coordinate shapes: "
                            f"{solo_arr.shape} vs {batch_arr.shape}."
                        ),
                        subject="coordinates",
                        remediation="Ensure solo and batch runs emit finite (N, 3) coordinates.",
                    )
                )
            else:
                aligned_rmsd = kabsch_aligned_rmsd(solo_arr, batch_arr)
                if aligned_rmsd > max_seed_rmsd:
                    findings.append(
                        Finding(
                            code="BATCH_SEED_DRIFT",
                            severity=Severity.ERROR,
                            message=(
                                f"Kabsch-aligned solo-vs-batch RMSD {aligned_rmsd:.6f} A "
                                f"exceeds max_seed_rmsd {max_seed_rmsd:.6f} A."
                            ),
                            subject="coordinates",
                            measured=round(aligned_rmsd, 6),
                            threshold=max_seed_rmsd,
                            remediation=(
                                "Reset per-sample RNG state independently of batch folder order."
                            ),
                        )
                    )

    verdict = Verdict.FAIL if findings else Verdict.PASS
    summary = (
        f"Checked {len(residues)} residue(s) and {len(pocket_indices_raw)} pocket index(es): "
        f"{len(findings)} stereochemistry/determinism violation(s)."
    )
    return GateReport(
        gate_name="bio.structure_stereochemistry",
        domain=_DOMAIN,
        verdict=verdict,
        summary=summary,
        metrics={
            "polymer_length": polymer_length,
            "residues_checked": len(residues),
            "invalid_pockets": invalid_pockets,
            "duplicate_msa_emissions": duplicate_msa_emissions,
            "chiral_flips": chiral_flips,
            "abnormal_bonds": abnormal_bonds,
            "min_chiral_det_a3": round(min_chiral_det, 6) if min_chiral_det is not None else 0.0,
            "template_norm_violations": template_norm_violations,
            "max_template_norm_err": round(max_template_norm_err, 6),
            "kabsch_rmsd_a": round(aligned_rmsd, 6),
        },
        findings=tuple(findings),
    )


@register_gate(
    name="bio.e3_equivariance",
    domain=_DOMAIN,
    description=(
        "Verifies proper SO(3) rotation matrices and SE(3)/E(3) equivariance or invariance "
        "of 3D molecular and medical-imaging model predictions."
    ),
    source_repos=("mol-equivariant-pipeline", "geo-med-vision"),
)
def gate_e3_equivariance(params: dict[str, Any], base_dir: Path) -> GateReport:
    """Verify proper SO(3) group action and f(R x + t) equivariance/invariance bounds."""
    del base_dir
    findings: list[Finding] = []

    default_rot = [
        [0.0, -1.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0],
    ]
    rot_raw = params.get("rotation_matrix", default_rot)
    trans_raw = params.get("translation", [0.0, 0.0, 0.0])
    mode = str(params.get("mode", "equivariant")).strip().lower()
    max_equivariance_err = float(params.get("max_equivariance_err", 1e-4))

    rot = np.asarray(rot_raw, dtype=np.float64)
    trans = np.asarray(trans_raw, dtype=np.float64)

    default_orig = [[1.0, 0.5, -2.0], [-0.5, 2.0, 1.5]]
    orig_raw = params.get("predicted_original", default_orig)
    orig = np.asarray(orig_raw, dtype=np.float64)

    if "predicted_transformed" in params:
        pred_trans = np.asarray(params["predicted_transformed"], dtype=np.float64)
    elif mode == "invariant" or rot.shape != (3, 3) or trans.shape != (3,):
        pred_trans = orig.copy()
    elif orig.ndim == 1 and orig.shape == (3,):
        pred_trans = rot @ orig + trans
    else:
        pred_trans = orig @ rot.T + trans

    ortho_err = math.inf
    det_r = math.nan
    if rot.shape != (3, 3) or not np.all(np.isfinite(rot)):
        findings.append(
            Finding(
                code="IMPROPER_ROTATION_MATRIX",
                severity=Severity.ERROR,
                message=f"rotation_matrix must be a finite (3, 3) matrix, got shape {rot.shape}.",
                subject="rotation_matrix",
                remediation="Supply a valid 3x3 proper rotation matrix R in SO(3).",
            )
        )
    else:
        ortho_err = float(np.linalg.norm(rot.T @ rot - np.eye(3, dtype=np.float64), ord="fro"))
        det_r = float(np.linalg.det(rot))
        if ortho_err >= _SO3_FRO_TOL or det_r <= _SO3_MIN_DET:
            findings.append(
                Finding(
                    code="IMPROPER_ROTATION_MATRIX",
                    severity=Severity.ERROR,
                    message=(
                        f"rotation_matrix is not a proper SO(3) rotation: "
                        f"||R^T R - I||_F = {ortho_err:.3e}, det(R) = {det_r:.6f}."
                    ),
                    subject="rotation_matrix",
                    measured=round(det_r, 6),
                    threshold=f"||R^T R - I||_F < {_SO3_FRO_TOL:.1e} and det(R) > {_SO3_MIN_DET}",
                    remediation=(
                        "Project candidate frames onto SO(3) via SVD with reflection correction "
                        "so det(R) = +1."
                    ),
                )
            )

    equivariance_err = math.inf
    if mode not in ("equivariant", "invariant"):
        findings.append(
            Finding(
                code="E3_EQUIVARIANCE_VIOLATION",
                severity=Severity.ERROR,
                message=f"Unsupported mode {mode!r}; expected 'equivariant' or 'invariant'.",
                subject="mode",
                remediation="Set mode to 'equivariant' or 'invariant'.",
            )
        )
    elif (
        orig.shape != pred_trans.shape
        or not np.all(np.isfinite(orig))
        or not np.all(np.isfinite(pred_trans))
        or trans.shape != (3,)
        or not np.all(np.isfinite(trans))
    ):
        findings.append(
            Finding(
                code="E3_EQUIVARIANCE_VIOLATION",
                severity=Severity.ERROR,
                message=(
                    f"Shape or finiteness mismatch between predicted_original {orig.shape}, "
                    f"predicted_transformed {pred_trans.shape}, and translation {trans.shape}."
                ),
                subject="predictions",
                remediation="Ensure original and transformed predictions are finite and matching.",
            )
        )
    elif mode == "equivariant":
        if rot.shape != (3, 3) or orig.ndim not in (1, 2) or orig.shape[-1] != 3:
            findings.append(
                Finding(
                    code="E3_EQUIVARIANCE_VIOLATION",
                    severity=Severity.ERROR,
                    message=(
                        f"Equivariant mode requires 3D vectors of shape (3,) or (N, 3), "
                        f"got {orig.shape}."
                    ),
                    subject="predicted_original",
                    remediation=(
                        "Pass (N, 3) or (3,) 3D Cartesian predictions for equivariant mode."
                    ),
                )
            )
        else:
            expected = (rot @ orig + trans) if orig.ndim == 1 else (orig @ rot.T + trans)
            diff = pred_trans - expected
            if orig.ndim == 1:
                equivariance_err = float(np.linalg.norm(diff))
            else:
                equivariance_err = (
                    float(np.max(np.linalg.norm(diff, axis=1))) if orig.shape[0] > 0 else 0.0
                )
            if equivariance_err > max_equivariance_err:
                findings.append(
                    Finding(
                        code="E3_EQUIVARIANCE_VIOLATION",
                        severity=Severity.ERROR,
                        message=(
                            f"SE(3) equivariance error {equivariance_err:.3e} exceeds "
                            f"max_equivariance_err {max_equivariance_err:.3e}."
                        ),
                        subject="f(R x + t) vs R f(x) + t",
                        measured=round(equivariance_err, 8),
                        threshold=max_equivariance_err,
                        remediation=(
                            "Remove non-equivariant coordinate biases, axis-dependent norms, "
                            "or absolute positional encodings."
                        ),
                    )
                )
    else:
        diff = pred_trans - orig
        if orig.ndim >= 2:
            equivariance_err = (
                float(np.max(np.linalg.norm(diff, axis=-1))) if orig.size > 0 else 0.0
            )
        else:
            equivariance_err = float(np.linalg.norm(diff)) if orig.size > 0 else 0.0
        if equivariance_err > max_equivariance_err:
            findings.append(
                Finding(
                    code="E3_EQUIVARIANCE_VIOLATION",
                    severity=Severity.ERROR,
                    message=(
                        f"SE(3) invariance error {equivariance_err:.3e} exceeds "
                        f"max_equivariance_err {max_equivariance_err:.3e}."
                    ),
                    subject="f(R x + t) vs f(x)",
                    measured=round(equivariance_err, 8),
                    threshold=max_equivariance_err,
                    remediation="Ensure scalar heads depend only on SE(3)-invariant contractions.",
                )
            )

    verdict = Verdict.FAIL if findings else Verdict.PASS
    err_display = f"{equivariance_err:.3e}" if math.isfinite(equivariance_err) else "non-finite"
    return GateReport(
        gate_name="bio.e3_equivariance",
        domain=_DOMAIN,
        verdict=verdict,
        summary=f"Audited {mode} SE(3) symmetry: max error = {err_display}.",
        metrics={
            "mode": mode,
            "so3_frobenius_error": round(ortho_err, 8) if math.isfinite(ortho_err) else -1.0,
            "rotation_det": round(det_r, 8) if math.isfinite(det_r) else 0.0,
            "equivariance_error": (
                round(equivariance_err, 8) if math.isfinite(equivariance_err) else -1.0
            ),
            "max_equivariance_err": max_equivariance_err,
        },
        findings=tuple(findings),
    )


@register_gate(
    name="bio.morozov_tomography",
    domain=_DOMAIN,
    description=(
        "Audits tomographic inverse reconstructions against Morozov's discrepancy "
        "principle to detect forward-model underfitting/hallucinations and noise overfitting."
    ),
    source_repos=("sparse-tomography-lab", "geo-med-vision"),
)
def gate_morozov_tomography(params: dict[str, Any], base_dir: Path) -> GateReport:
    """Verify forward-projected sinogram residual ratio against Morozov discrepancy bounds."""
    del base_dir
    findings: list[Finding] = []

    default_a = [
        [1.0, 0.0, 0.5],
        [0.0, 1.0, 0.5],
        [1.0, 1.0, 0.0],
        [0.5, 0.5, 1.0],
    ]
    default_x = [1.0, 0.5, 0.8]
    noise_sigma = float(params.get("noise_sigma", 0.02))
    tau = float(params.get("tau", 1.25))

    a_mat = np.asarray(params.get("forward_matrix", default_a), dtype=np.float64)
    x_hat = np.asarray(params.get("reconstruction", default_x), dtype=np.float64)

    if "sinogram_measured" in params:
        y_meas = np.asarray(params["sinogram_measured"], dtype=np.float64)
    else:
        base_proj = a_mat @ x_hat
        perturbation = np.full(base_proj.shape, 0.75 * noise_sigma, dtype=np.float64)
        y_meas = base_proj + perturbation

    if (
        a_mat.ndim != 2
        or y_meas.ndim != 1
        or x_hat.ndim != 1
        or a_mat.shape[0] == 0
        or a_mat.shape[0] != y_meas.shape[0]
        or a_mat.shape[1] != x_hat.shape[0]
        or noise_sigma <= 0.0
        or not math.isfinite(noise_sigma)
        or not np.all(np.isfinite(a_mat))
        or not np.all(np.isfinite(y_meas))
        or not np.all(np.isfinite(x_hat))
    ):
        findings.append(
            Finding(
                code="MOROZOV_UNDERFIT_HALLUCINATION",
                severity=Severity.ERROR,
                message=(
                    f"Invalid tomographic linear system dimensions or non-positive noise_sigma: "
                    f"A={a_mat.shape}, x_hat={x_hat.shape}, y={y_meas.shape}, sigma={noise_sigma}."
                ),
                subject="forward_projection",
                remediation="Supply finite A (m, n), x_hat (n,), y (m,), and noise_sigma > 0.",
            )
        )
        return GateReport(
            gate_name="bio.morozov_tomography",
            domain=_DOMAIN,
            verdict=Verdict.FAIL,
            summary="Invalid forward projection inputs for Morozov discrepancy check.",
            metrics={"discrepancy_ratio": -1.0, "tau": tau, "noise_sigma": noise_sigma},
            findings=tuple(findings),
        )

    m_rays = int(a_mat.shape[0])
    residual_vec = (a_mat @ x_hat) - y_meas
    residual_l2 = float(np.linalg.norm(residual_vec))
    expected_noise_l2 = math.sqrt(m_rays) * noise_sigma
    discrepancy_ratio = residual_l2 / expected_noise_l2

    verdict = Verdict.PASS
    if discrepancy_ratio > tau:
        verdict = Verdict.FAIL
        findings.append(
            Finding(
                code="MOROZOV_UNDERFIT_HALLUCINATION",
                severity=Severity.ERROR,
                message=(
                    f"Morozov discrepancy ratio {discrepancy_ratio:.4f} exceeds tau={tau:.4f}; "
                    f"reconstruction violates measured sinogram data consistency."
                ),
                subject="||A x_hat - y||_2 / (sqrt(m) * sigma)",
                measured=round(discrepancy_ratio, 6),
                threshold=tau,
                remediation=(
                    "Enforce sinogram data-consistency projection or reduce regularization weight."
                ),
            )
        )
    elif discrepancy_ratio < _MOROZOV_OVERFIT_FLOOR:
        verdict = Verdict.HOLD
        findings.append(
            Finding(
                code="MOROZOV_NOISE_OVERFIT",
                severity=Severity.WARNING,
                message=(
                    f"Morozov discrepancy ratio {discrepancy_ratio:.4f} < "
                    f"{_MOROZOV_OVERFIT_FLOOR:.2f}; reconstruction overfits measurement noise."
                ),
                subject="||A x_hat - y||_2 / (sqrt(m) * sigma)",
                measured=round(discrepancy_ratio, 6),
                threshold=_MOROZOV_OVERFIT_FLOOR,
                remediation=(
                    "Increase regularization or apply early stopping at Morozov's noise floor."
                ),
            )
        )

    return GateReport(
        gate_name="bio.morozov_tomography",
        domain=_DOMAIN,
        verdict=verdict,
        summary=(
            f"Morozov discrepancy ratio = {discrepancy_ratio:.4f} "
            f"(target band [{_MOROZOV_OVERFIT_FLOOR:.2f}, {tau:.2f}])."
        ),
        metrics={
            "num_measurements": m_rays,
            "num_voxels": int(a_mat.shape[1]),
            "residual_l2": round(residual_l2, 6),
            "expected_noise_l2": round(expected_noise_l2, 6),
            "discrepancy_ratio": round(discrepancy_ratio, 6),
            "noise_sigma": noise_sigma,
            "tau": tau,
        },
        findings=tuple(findings),
    )
