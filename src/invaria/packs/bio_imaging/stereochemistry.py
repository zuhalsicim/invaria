# Copyright 2026 Zuhal Karadavut
# SPDX-License-Identifier: Apache-2.0
"""Protein L-chirality, Engh-Huber bond length, pocket index, and MSA gate."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from invaria.core.models import Finding, GateReport, Severity, Verdict
from invaria.core.registry import register_gate
from invaria.packs.bio_imaging._common import (
    _DOMAIN,
    _ENGH_HUBER_MAX_A,
    _ENGH_HUBER_MIN_A,
    _MIN_L_CHIRAL_DET_A3,
    _MIN_NONBONDED_HEAVY_A,
    _MIN_PEPTIDE_CN_A,
    _TEMPLATE_NORM_TOL,
    _default_l_residues,
    _ensure_sequence_not_scalar_container,
    _safe_float_array,
    kabsch_aligned_rmsd,
)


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
    if (
        isinstance(raw_polymer_len, bool)
        or not isinstance(raw_polymer_len, int)
        or raw_polymer_len < 1
    ):
        polymer_length = 0
        findings.append(
            Finding(
                code="INVALID_POLYMER_LENGTH",
                severity=Severity.ERROR,
                message=f"polymer_length {raw_polymer_len!r} must be a positive integer >= 1.",
                subject="polymer_length",
                measured=repr(raw_polymer_len),
                threshold=">= 1",
                remediation="Supply a positive integer polymer_length >= 1.",
            )
        )
    else:
        polymer_length = int(raw_polymer_len)

    pocket_indices_raw: list[Any] = _ensure_sequence_not_scalar_container(
        params.get("pocket_indices", [4, 8, 12]),
        "pocket_indices",
    )
    raw_paired_msa = params.get("paired_msa_rows")
    paired_msa_rows: list[Any] | None = (
        None
        if raw_paired_msa is None
        else _ensure_sequence_not_scalar_container(raw_paired_msa, "paired_msa_rows")
    )
    residues: list[Any] = _ensure_sequence_not_scalar_container(
        params.get("residues", _default_l_residues()),
        "residues",
    )
    raw_templates = params.get("template_vectors")
    template_vectors: list[Any] | None = (
        None
        if raw_templates is None
        else _ensure_sequence_not_scalar_container(raw_templates, "template_vectors")
    )
    solo_coords_raw: Any = params.get("solo_coords")
    batch_coords_raw: Any = params.get("batch_coords")
    max_seed_rmsd = float(params.get("max_seed_rmsd", 1e-4))
    if not math.isfinite(max_seed_rmsd) or max_seed_rmsd < 0.0:
        findings.append(
            Finding(
                code="BATCH_SEED_DRIFT",
                severity=Severity.ERROR,
                message=f"max_seed_rmsd {max_seed_rmsd!r} must be a finite non-negative float.",
                subject="max_seed_rmsd",
                remediation="Set max_seed_rmsd >= 0.0.",
            )
        )

    if not residues:
        findings.append(
            Finding(
                code="ABNORMAL_BACKBONE_BOND",
                severity=Severity.ERROR,
                message="Residue list is empty; at least one residue is required.",
                subject="residues",
                remediation="Provide one or more residue dictionaries with N, CA, C, and CB atoms.",
            )
        )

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
            if isinstance(row, (str, bytes, bytearray, dict)) or not hasattr(row, "__iter__"):
                continue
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

    # 3. L-amino-acid tetrahedral chirality, Engh-Huber bond lengths, and steric clashes.
    chiral_flips = 0
    abnormal_bonds = 0
    steric_clashes = 0
    min_chiral_det: float | None = None
    # Heavy atoms across residues: (res_pos, chain, res_id, subject, atom_name, coord)
    heavy_atoms: list[tuple[int, str, int | None, str, str, NDArray[np.float64]]] = []

    for res_pos, res in enumerate(residues):
        if not isinstance(res, dict):
            abnormal_bonds += 1
            findings.append(
                Finding(
                    code="ABNORMAL_BACKBONE_BOND",
                    severity=Severity.ERROR,
                    message=f"Residue entry at index {res_pos} must be a dict/object.",
                    subject=f"residues[{res_pos}]",
                    remediation=(
                        "Represent each residue as a dict with N, CA, C, and CB coordinates."
                    ),
                )
            )
            continue
        res_name = str(res.get("name", "UNK")).upper()
        raw_res_id = res.get("res_id", res_pos + 1)
        res_id_int = (
            int(raw_res_id)
            if isinstance(raw_res_id, int) and not isinstance(raw_res_id, bool)
            else None
        )
        chain_id = str(res.get("chain", "A"))
        subject = f"{res_name}{raw_res_id}"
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

        p_n_opt = _safe_float_array(res["N"])
        p_ca_opt = _safe_float_array(res["CA"])
        p_c_opt = _safe_float_array(res["C"])
        if (
            p_n_opt is None
            or p_ca_opt is None
            or p_c_opt is None
            or p_n_opt.shape != (3,)
            or p_ca_opt.shape != (3,)
            or p_c_opt.shape != (3,)
            or not np.all(np.isfinite(p_n_opt))
            or not np.all(np.isfinite(p_ca_opt))
            or not np.all(np.isfinite(p_c_opt))
        ):
            abnormal_bonds += 1
            findings.append(
                Finding(
                    code="ABNORMAL_BACKBONE_BOND",
                    severity=Severity.ERROR,
                    message=f"Residue {subject} backbone atoms must be finite 3D vectors.",
                    subject=subject,
                    remediation="Ensure N, CA, and C coordinates are finite 3D arrays.",
                )
            )
            continue

        p_n, p_ca, p_c = p_n_opt, p_ca_opt, p_c_opt
        heavy_atoms.append((res_pos, chain_id, res_id_int, subject, "N", p_n))
        heavy_atoms.append((res_pos, chain_id, res_id_int, subject, "CA", p_ca))
        heavy_atoms.append((res_pos, chain_id, res_id_int, subject, "C", p_c))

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
            p_cb_opt = _safe_float_array(res["CB"])
            if p_cb_opt is None or p_cb_opt.shape != (3,) or not np.all(np.isfinite(p_cb_opt)):
                chiral_flips += 1
                findings.append(
                    Finding(
                        code="D_AMINO_ACID_CHIRAL_FLIP",
                        severity=Severity.ERROR,
                        message=f"Residue {subject} CB coordinate must be a finite 3D vector.",
                        subject=f"{subject}:CA",
                        remediation="Provide a finite 3D coordinate vector for CB.",
                    )
                )
                continue
            p_cb = p_cb_opt
            heavy_atoms.append((res_pos, chain_id, res_id_int, subject, "CB", p_cb))

            d_ca_cb = float(np.linalg.norm(p_cb - p_ca))
            if d_ca_cb < _ENGH_HUBER_MIN_A or d_ca_cb > _ENGH_HUBER_MAX_A:
                abnormal_bonds += 1
                findings.append(
                    Finding(
                        code="ABNORMAL_BACKBONE_BOND",
                        severity=Severity.ERROR,
                        message=(
                            f"Residue {subject} CA-CB bond length {d_ca_cb:.4f} A lies "
                            f"outside Engh-Huber bounds "
                            f"[{_ENGH_HUBER_MIN_A:.2f}, {_ENGH_HUBER_MAX_A:.2f}] A."
                        ),
                        subject=f"{subject}:CA-CB",
                        measured=round(d_ca_cb, 5),
                        threshold=f"[{_ENGH_HUBER_MIN_A:.2f}, {_ENGH_HUBER_MAX_A:.2f}]",
                        remediation="Relax C-alpha to C-beta sidechain bond geometry.",
                    )
                )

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

    # 3b. Non-bonded heavy-atom steric clash check.
    n_heavy = len(heavy_atoms)
    for i in range(n_heavy):
        pos_i, chain_i, rid_i, subj_i, atom_i, coord_i = heavy_atoms[i]
        for j in range(i + 1, n_heavy):
            pos_j, chain_j, rid_j, subj_j, atom_j, coord_j = heavy_atoms[j]
            if pos_i == pos_j and ("CA" in (atom_i, atom_j)):
                # Covalent 1-2 bond with CA already checked against Engh-Huber bounds above.
                continue
            is_seq_peptide = (
                pos_i != pos_j
                and chain_i == chain_j
                and rid_i is not None
                and rid_j is not None
                and (
                    (rid_j == rid_i + 1 and atom_i == "C" and atom_j == "N")
                    or (rid_i == rid_j + 1 and atom_i == "N" and atom_j == "C")
                )
            )
            min_allowed = _MIN_PEPTIDE_CN_A if is_seq_peptide else _MIN_NONBONDED_HEAVY_A
            pair_dist = float(np.linalg.norm(coord_i - coord_j))
            if pair_dist < min_allowed:
                steric_clashes += 1
                findings.append(
                    Finding(
                        code="STERIC_CLASH_DETECTED",
                        severity=Severity.ERROR,
                        message=(
                            f"Heavy-atom steric clash between {subj_i}:{atom_i} and "
                            f"{subj_j}:{atom_j} at distance {pair_dist:.4f} A "
                            f"(< {min_allowed:.2f} A)."
                        ),
                        subject=f"{subj_i}:{atom_i}-{subj_j}:{atom_j}",
                        measured=round(pair_dist, 5),
                        threshold=min_allowed,
                        remediation="Resolve overlapping heavy atoms via steric clash relaxation.",
                    )
                )

    # 4. Template unit-vector norm verification (catching singleton-axis sqrt(3) collapse).
    template_norm_violations = 0
    max_template_norm_err = 0.0
    if template_vectors is not None:
        sqrt3 = math.sqrt(3.0)
        for vec_idx, vec in enumerate(template_vectors):
            arr = _safe_float_array(vec)
            norm = float(np.linalg.norm(arr)) if (arr is not None and arr.size > 0) else math.nan
            err = abs(norm - 1.0) if math.isfinite(norm) else math.inf
            if math.isfinite(err):
                max_template_norm_err = max(max_template_norm_err, err)
            if arr is None or not math.isfinite(norm) or err > _TEMPLATE_NORM_TOL:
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
            solo_arr = _safe_float_array(solo_coords_raw)
            batch_arr = _safe_float_array(batch_coords_raw)
            if (
                solo_arr is None
                or batch_arr is None
                or solo_arr.shape != batch_arr.shape
                or solo_arr.ndim != 2
                or solo_arr.shape[1] != 3
                or not np.all(np.isfinite(solo_arr))
                or not np.all(np.isfinite(batch_arr))
            ):
                s_shape = solo_arr.shape if solo_arr is not None else "invalid"
                b_shape = batch_arr.shape if batch_arr is not None else "invalid"
                findings.append(
                    Finding(
                        code="BATCH_SEED_DRIFT",
                        severity=Severity.ERROR,
                        message=(
                            f"Invalid or mismatched solo/batch coordinate shapes: "
                            f"{s_shape} vs {b_shape}."
                        ),
                        subject="coordinates",
                        remediation="Ensure solo and batch runs emit finite (N, 3) coordinates.",
                    )
                )
            elif math.isfinite(max_seed_rmsd) and max_seed_rmsd >= 0.0:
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
            "steric_clashes": steric_clashes,
            "min_chiral_det_a3": round(min_chiral_det, 6) if min_chiral_det is not None else 0.0,
            "template_norm_violations": template_norm_violations,
            "max_template_norm_err": round(max_template_norm_err, 6),
            "kabsch_rmsd_a": round(aligned_rmsd, 6),
        },
        findings=tuple(findings),
    )
