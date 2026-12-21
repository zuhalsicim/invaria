# Copyright 2026 Zuhal Karadavut
# SPDX-License-Identifier: Apache-2.0
"""Astera ecosystem adapters: Ringtest evals, WarpCraft worlds, and Polytope Bio batches."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from invaria.adapters.genesis import audit_rollout
from invaria.core.array_io import as_f64_array
from invaria.core.models import Finding, GateReport, Severity, Verdict
from invaria.packs.bio_imaging import gate_structure_stereochemistry
from invaria.packs.stats_eval import gate_judge_cluster_audit, gate_paired_release


def audit_ringtest_eval(
    clusters: Sequence[Sequence[int | bool]],
    *,
    wins: int | None = None,
    losses: int | None = None,
    ties: int | None = None,
    judge_tpr: float = 0.90,
    judge_fpr: float = 0.10,
    min_corrected_lower_bound: float = 0.50,
    min_effect: float = 0.02,
    alpha: float = 0.05,
    target_power: float = 0.80,
) -> GateReport:
    """Audit Ringtest clustered judge evaluations and optional paired head-to-head counts."""
    gate_name = "adapters.astera_ringtest_eval"
    domain = "stats_eval"

    cluster_rep = gate_judge_cluster_audit(
        {
            "clusters": list(clusters),
            "judge_tpr": judge_tpr,
            "judge_fpr": judge_fpr,
            "min_corrected_lower_bound": min_corrected_lower_bound,
        },
        Path.cwd(),
    )

    findings = list(cluster_rep.findings)
    verdicts = [cluster_rep.verdict]
    metrics = dict(cluster_rep.metrics)

    if wins is not None or losses is not None or ties is not None:
        paired_rep = gate_paired_release(
            {
                "wins": int(wins or 0),
                "losses": int(losses or 0),
                "ties": int(ties or 0),
                "min_effect": min_effect,
                "alpha": alpha,
                "target_power": target_power,
            },
            Path.cwd(),
        )
        verdicts.append(paired_rep.verdict)
        findings.extend(paired_rep.findings)
        metrics["paired_difference"] = paired_rep.metrics.get("paired_difference", 0.0)
        metrics["paired_p_value"] = paired_rep.metrics.get("p_value", 1.0)
        metrics["paired_power"] = paired_rep.metrics.get("achieved_power", 0.0)

    final_verdict = (
        Verdict.FAIL
        if Verdict.FAIL in verdicts
        else Verdict.HOLD
        if Verdict.HOLD in verdicts
        else Verdict.INSUFFICIENT_POWER
        if Verdict.INSUFFICIENT_POWER in verdicts
        else Verdict.PASS
    )
    return GateReport(
        gate_name=gate_name,
        domain=domain,
        verdict=final_verdict,
        summary=(
            f"Ringtest evaluation audit: corrected_prevalence="
            f"{metrics.get('corrected_prevalence', 0.0)}, DEFF={metrics.get('deff', 1.0)}, "
            f"verdict={final_verdict.value}."
        ),
        metrics=metrics,
        findings=tuple(findings),
    )


def audit_world_rollout(
    energies: Any,
    positions: Any,
    *,
    dt: float = 0.005,
    conserved_quantities: Mapping[str, Any] | None = None,
    min_z: float | None = None,
    max_rel_drift: float = 0.02,
    max_secular_slope: float = 1.0e-4,
) -> GateReport:
    """Audit WarpCraft world rollouts for Hamiltonian energy, tunneling, and invariants."""
    gate_name = "adapters.astera_world_rollout"
    base_rep = audit_rollout(
        energies,
        positions,
        dt=dt,
        min_z=min_z,
        max_energy_drift=max_rel_drift,
        max_secular_slope=max_secular_slope,
    )

    findings = list(base_rep.findings)
    verdicts = [base_rep.verdict]
    metrics = dict(base_rep.metrics)

    worst_aux_drift = 0.0
    if conserved_quantities is not None:
        for name, series_raw in conserved_quantities.items():
            arr = as_f64_array(series_raw)
            if arr.ndim != 1 or arr.size < 2 or not np.all(np.isfinite(arr)):
                verdicts.append(Verdict.FAIL)
                findings.append(
                    Finding(
                        code="WORLD_CONSERVED_NONFINITE",
                        severity=Severity.ERROR,
                        message=f"Conserved quantity '{name}' must be a finite 1D trajectory.",
                        subject=name,
                        remediation="Record finite scalar invariant values at every rollout frame.",
                    )
                )
                continue
            scale = max(abs(float(arr[0])), float(np.sqrt(np.mean(arr * arr))), 1.0e-12)
            rel_drift = float(np.max(np.abs(arr - arr[0])) / scale)
            worst_aux_drift = max(worst_aux_drift, rel_drift)
            if rel_drift > max_rel_drift:
                verdicts.append(Verdict.FAIL)
                findings.append(
                    Finding(
                        code="WORLD_CONSERVATION_DRIFT",
                        severity=Severity.ERROR,
                        message=(
                            f"World invariant '{name}' drifted by {rel_drift:.4f} > "
                            f"{max_rel_drift:.4f}."
                        ),
                        subject=name,
                        measured=round(rel_drift, 8),
                        threshold=max_rel_drift,
                        remediation=(
                            f"Enforce conservation projection for '{name}' across rollout steps."
                        ),
                    )
                )

    metrics["max_auxiliary_conservation_drift"] = round(worst_aux_drift, 10)
    final_verdict = (
        Verdict.FAIL
        if Verdict.FAIL in verdicts
        else Verdict.HOLD
        if Verdict.HOLD in verdicts
        else Verdict.INSUFFICIENT_POWER
        if Verdict.INSUFFICIENT_POWER in verdicts
        else Verdict.PASS
    )
    return GateReport(
        gate_name=gate_name,
        domain="physics_sim",
        verdict=final_verdict,
        summary=(
            f"World rollout audit: verdict={final_verdict.value}, "
            f"max_aux_drift={worst_aux_drift:.3e}, findings={len(findings)}."
        ),
        metrics=metrics,
        findings=tuple(findings),
    )


def audit_bio_design_batch(
    designs: Sequence[Any],
    *,
    polymer_length: int = 24,
    pocket_indices: Sequence[int] = (3, 7, 14),
    solo_coords: Any = None,
    batch_coords: Any = None,
    max_seed_rmsd: float = 1.0e-4,
) -> GateReport:
    """Audit Polytope Bio design batches for L-chirality, clashes, and seed stability."""
    gate_name = "adapters.astera_bio_design_batch"
    domain = "bio_imaging"

    raw_list = list(designs)
    if not raw_list:
        finding = Finding(
            code="BIO_EMPTY_DESIGN_BATCH",
            severity=Severity.ERROR,
            message="Design batch is empty; provide one or more candidate structures.",
            subject="designs",
            remediation="Pass a residue list or a batch of candidate residue lists.",
        )
        return GateReport(
            gate_name=gate_name,
            domain=domain,
            verdict=Verdict.FAIL,
            summary="Empty biomolecular design batch.",
            findings=(finding,),
        )

    # Accept either a single structure (list[dict]) or a batch of structures (list[list[dict]])
    if isinstance(raw_list[0], Mapping):
        batch_structures: list[list[Any]] = [raw_list]
    else:
        batch_structures = [list(item) for item in raw_list]

    findings: list[Finding] = []
    total_chiral_flips = 0
    total_clashes = 0
    total_abnormal_bonds = 0
    failed_designs = 0

    for d_idx, residues in enumerate(batch_structures):
        params: dict[str, Any] = {
            "polymer_length": max(polymer_length, len(residues), max(pocket_indices, default=1)),
            "pocket_indices": list(pocket_indices),
            "residues": residues,
            "max_seed_rmsd": max_seed_rmsd,
        }
        if d_idx == 0 and (solo_coords is not None or batch_coords is not None):
            params["solo_coords"] = solo_coords
            params["batch_coords"] = batch_coords

        rep = gate_structure_stereochemistry(params, Path.cwd())
        total_chiral_flips += int(rep.metrics.get("chiral_flips", 0))
        total_clashes += int(rep.metrics.get("steric_clashes", 0))
        total_abnormal_bonds += int(rep.metrics.get("abnormal_bonds", 0))
        if rep.verdict != Verdict.PASS:
            failed_designs += 1
            for f in rep.findings:
                findings.append(f.model_copy(update={"subject": f"design[{d_idx}].{f.subject}"}))

    verdict = Verdict.FAIL if findings else Verdict.PASS
    passed_count = len(batch_structures) - failed_designs
    pass_rate = (
        float(passed_count / len(batch_structures)) if math.isfinite(len(batch_structures)) else 0.0
    )
    return GateReport(
        gate_name=gate_name,
        domain=domain,
        verdict=verdict,
        summary=(
            f"Audited {len(batch_structures)} bio design(s): "
            f"{passed_count}/{len(batch_structures)} passed "
            f"(chiral_flips={total_chiral_flips}, clashes={total_clashes})."
        ),
        metrics={
            "designs_audited": len(batch_structures),
            "designs_passed": passed_count,
            "designs_failed": failed_designs,
            "design_pass_rate": round(pass_rate, 6),
            "total_chiral_flips": total_chiral_flips,
            "total_steric_clashes": total_clashes,
            "total_abnormal_bonds": total_abnormal_bonds,
        },
        findings=tuple(findings),
    )
