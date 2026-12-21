# Copyright 2026 Zuhal Karadavut
# SPDX-License-Identifier: Apache-2.0
"""Rogan-Gladen bias correction and Kish cluster-robust DEFF judge audit gate."""

from __future__ import annotations

import math
from collections.abc import Sequence
from pathlib import Path
from statistics import NormalDist
from typing import Any

from invaria.core.models import Finding, GateReport, Severity, Verdict
from invaria.core.registry import register_gate
from invaria.packs.stats_eval._binomial import (
    _DOMAIN,
    _ZERO_VAR_TOL,
    _ensure_sequence_not_scalar_container,
    clopper_pearson_ci,
)


def kish_cluster_design_effect(
    cluster_sizes: Sequence[int],
    icc: float,
) -> tuple[float, float]:
    """Compute unequal-cluster Kish design effect (DEFF) and effective sample size n_eff."""
    if isinstance(icc, bool) or not math.isfinite(float(icc)):
        raise ValueError(f"ICC must be a finite float in [0, 1], got {icc!r}.")
    icc_val = float(icc)
    if icc_val < 0.0 or icc_val > 1.0:
        raise ValueError(f"ICC must lie in [0.0, 1.0], got {icc_val}.")
    sizes = [int(s) for s in _ensure_sequence_not_scalar_container(cluster_sizes, "cluster_sizes")]
    non_empty = [s for s in sizes if s > 0]
    if any(s < 0 for s in sizes) or not non_empty:
        raise ValueError("cluster_sizes must contain non-negative sizes with total > 0.")
    total_obs = sum(non_empty)
    sum_sq = sum(s * s for s in non_empty)
    weighted_mean_size = sum_sq / total_obs
    deff = max(1.0, 1.0 + max(0.0, weighted_mean_size - 1.0) * icc_val)
    return deff, float(total_obs / deff)


@register_gate(
    name="stats.judge_cluster_audit",
    domain=_DOMAIN,
    description=(
        "Applies Rogan-Gladen judge misclassification correction and cluster-robust "
        "design-effect (DEFF) delta-method confidence intervals to grouped LLM-judge scores."
    ),
    source_repos=("ringtest-eval-audit", "Scientia-finita/gate"),
)
def gate_judge_cluster_audit(params: dict[str, Any], base_dir: Path) -> GateReport:
    """Audit clustered binary LLM-judge scores for Youden validity and DEFF-inflated CI bounds."""
    del base_dir
    default_clusters = [
        [1, 1, 1, 1],
        [1, 1, 1, 0],
        [1, 1, 1, 1],
        [1, 1, 0, 1],
        [1, 1, 1, 1],
        [0, 1, 1, 1],
        [1, 1, 1, 1],
        [1, 0, 1, 1],
        [1, 1, 1, 1],
        [1, 1, 1, 0],
    ]
    raw_clusters_param = params.get("clusters", default_clusters)
    raw_clusters: list[Any] = _ensure_sequence_not_scalar_container(raw_clusters_param, "clusters")
    judge_tpr = float(params.get("judge_tpr", 0.90))
    judge_fpr = float(params.get("judge_fpr", 0.10))
    min_corrected_lower_bound = float(params.get("min_corrected_lower_bound", 0.50))
    raw_icc = params.get("icc")

    findings: list[Finding] = []
    if not math.isfinite(min_corrected_lower_bound) or not (
        0.0 <= min_corrected_lower_bound <= 1.0
    ):
        findings.append(
            Finding(
                code="CLUSTER_ADJUSTED_BOUND_BELOW_TARGET",
                severity=Severity.ERROR,
                message=(
                    f"min_corrected_lower_bound ({min_corrected_lower_bound!r}) must be a "
                    f"finite proportion in [0.0, 1.0]."
                ),
                subject="min_corrected_lower_bound",
                remediation="Set min_corrected_lower_bound within [0.0, 1.0].",
            )
        )
        return GateReport(
            gate_name="stats.judge_cluster_audit",
            domain=_DOMAIN,
            verdict=Verdict.FAIL,
            summary="Invalid min_corrected_lower_bound parameter.",
            findings=tuple(findings),
        )

    explicit_icc: float | None = None
    if raw_icc is not None:
        if isinstance(raw_icc, bool):
            raise ValueError("Parameter 'icc' must be a float in [0.0, 1.0], not bool.")
        icc_cand = float(raw_icc)
        if not math.isfinite(icc_cand) or icc_cand < 0.0 or icc_cand > 1.0:
            findings.append(
                Finding(
                    code="INVALID_CLUSTER_ICC",
                    severity=Severity.ERROR,
                    message=f"Intra-cluster correlation icc={icc_cand!r} must lie in [0.0, 1.0].",
                    subject="icc",
                    measured=icc_cand if math.isfinite(icc_cand) else "non-finite",
                    threshold="[0.0, 1.0]",
                    remediation="Specify intra-cluster correlation ICC within [0.0, 1.0].",
                )
            )
            return GateReport(
                gate_name="stats.judge_cluster_audit",
                domain=_DOMAIN,
                verdict=Verdict.FAIL,
                summary="Invalid intra-cluster correlation (ICC outside [0, 1]).",
                findings=tuple(findings),
            )
        explicit_icc = icc_cand

    youden_j = judge_tpr - judge_fpr

    if (
        not math.isfinite(judge_tpr)
        or not math.isfinite(judge_fpr)
        or not (0.0 <= judge_tpr <= 1.0)
        or not (0.0 <= judge_fpr <= 1.0)
        or judge_tpr <= judge_fpr + 0.05
    ):
        findings.append(
            Finding(
                code="DEGENERATE_JUDGE_YOUDEN",
                severity=Severity.ERROR,
                message=(
                    f"LLM judge calibration is degenerate: TPR={judge_tpr:.3f}, "
                    f"FPR={judge_fpr:.3f}, Youden J={youden_j:.3f} <= 0.05."
                ),
                subject="judge_calibration",
                measured=round(youden_j, 6) if math.isfinite(youden_j) else "non-finite",
                threshold=0.05,
                remediation=(
                    "Recalibrate or replace the automated judge against human-labeled "
                    "gold examples until TPR - FPR > 0.05."
                ),
            )
        )
        return GateReport(
            gate_name="stats.judge_cluster_audit",
            domain=_DOMAIN,
            verdict=Verdict.FAIL,
            summary="Degenerate judge calibration (Youden J <= 0.05).",
            metrics={
                "youden_j": round(youden_j, 6) if math.isfinite(youden_j) else -1.0,
                "judge_tpr": judge_tpr if math.isfinite(judge_tpr) else -1.0,
                "judge_fpr": judge_fpr if math.isfinite(judge_fpr) else -1.0,
            },
            findings=tuple(findings),
        )

    non_empty_clusters: list[list[int]] = []
    for cl_idx, raw_cl in enumerate(raw_clusters):
        cl_seq = _ensure_sequence_not_scalar_container(raw_cl, f"clusters[{cl_idx}]")
        if not cl_seq:
            continue
        parsed_cluster: list[int] = []
        for item_idx, val in enumerate(cl_seq):
            if isinstance(val, bool):
                parsed_cluster.append(1 if val else 0)
            elif isinstance(val, int) and val in (0, 1):
                parsed_cluster.append(val)
            else:
                findings.append(
                    Finding(
                        code="INVALID_CLUSTER_OBSERVATION",
                        severity=Severity.ERROR,
                        message=(
                            f"Cluster {cl_idx} item {item_idx} has non-binary score {val!r}; "
                            f"expected 0 or 1."
                        ),
                        subject=f"clusters[{cl_idx}][{item_idx}]",
                        measured=repr(val),
                        threshold="0 or 1",
                        remediation="Binarize rubric pass/fail judge scores to 0 or 1.",
                    )
                )
                return GateReport(
                    gate_name="stats.judge_cluster_audit",
                    domain=_DOMAIN,
                    verdict=Verdict.FAIL,
                    summary="Non-binary judge observation encountered in cluster audit.",
                    findings=tuple(findings),
                )
        non_empty_clusters.append(parsed_cluster)

    n_clusters = len(non_empty_clusters)
    cluster_sizes = [len(cl) for cl in non_empty_clusters]
    cluster_sums = [sum(cl) for cl in non_empty_clusters]
    total_obs = sum(cluster_sizes)

    if total_obs == 0:
        findings.append(
            Finding(
                code="CLUSTER_ADJUSTED_BOUND_BELOW_TARGET",
                severity=Severity.ERROR,
                message="Clustered judge evaluation contains zero observations.",
                subject="clusters",
                measured=0,
                threshold=min_corrected_lower_bound,
                remediation="Provide non-empty binary 0/1 outcome clusters.",
            )
        )
        return GateReport(
            gate_name="stats.judge_cluster_audit",
            domain=_DOMAIN,
            verdict=Verdict.FAIL,
            summary="Empty cluster outcomes provided.",
            findings=tuple(findings),
        )

    raw_positive_rate = sum(cluster_sums) / total_obs
    unclipped_rg = (raw_positive_rate - judge_fpr) / youden_j
    corrected_prevalence = min(1.0, max(0.0, unclipped_rg))

    # i.i.d. binomial variance vs cluster-robust variance (floored at DEFF >= 1.0).
    var_iid = raw_positive_rate * (1.0 - raw_positive_rate) / total_obs
    if explicit_icc is not None:
        deff, n_eff_float = kish_cluster_design_effect(cluster_sizes, explicit_icc)
        var_cluster = var_iid * deff
    elif var_iid > _ZERO_VAR_TOL:
        if n_clusters >= 2:
            sq_residuals = math.fsum(
                (s_g - n_g * raw_positive_rate) ** 2
                for s_g, n_g in zip(cluster_sums, cluster_sizes, strict=True)
            )
            raw_var_cluster = (
                (n_clusters / (n_clusters - 1.0)) * sq_residuals / (total_obs * total_obs)
            )
        else:
            raw_var_cluster = raw_positive_rate * (1.0 - raw_positive_rate)
        var_cluster = max(var_iid, raw_var_cluster)
        deff = var_cluster / var_iid
        n_eff_float = total_obs / deff
    else:
        # All observations are 0 or all are 1: empirical ICC is unidentifiable (0/0),
        # so treat each cluster conservatively as one independent unit (n_eff = n_clusters).
        n_eff_float = float(max(1, n_clusters))
        deff = float(total_obs / n_eff_float)
        var_cluster = 0.0

    if var_iid <= _ZERO_VAR_TOL:
        n_eff_int = max(1, round(n_eff_float))
        k_eff_int = n_eff_int if raw_positive_rate >= 0.5 else 0
        raw_low, raw_high = clopper_pearson_ci(k_eff_int, n_eff_int, alpha=0.05)
        ci_low = min(1.0, max(0.0, (raw_low - judge_fpr) / youden_j))
        ci_high = min(1.0, max(0.0, (raw_high - judge_fpr) / youden_j))
    else:
        se_corrected = math.sqrt(max(0.0, var_cluster)) / youden_j
        z_95 = NormalDist().inv_cdf(0.975)
        ci_low = min(1.0, max(0.0, corrected_prevalence - z_95 * se_corrected))
        ci_high = min(1.0, max(0.0, corrected_prevalence + z_95 * se_corrected))

    verdict = Verdict.PASS
    if ci_low < min_corrected_lower_bound:
        if corrected_prevalence < min_corrected_lower_bound:
            verdict = Verdict.FAIL
            sev = Severity.ERROR
        else:
            verdict = Verdict.HOLD
            sev = Severity.WARNING
        findings.append(
            Finding(
                code="CLUSTER_ADJUSTED_BOUND_BELOW_TARGET",
                severity=sev,
                message=(
                    f"Cluster-robust Rogan-Gladen 95% lower bound {ci_low:.4f} is below "
                    f"target {min_corrected_lower_bound:.4f} "
                    f"(corrected={corrected_prevalence:.4f}, "
                    f"raw={raw_positive_rate:.4f}, DEFF={deff:.3f})."
                ),
                subject="ci_low",
                measured=round(ci_low, 6),
                threshold=min_corrected_lower_bound,
                remediation=(
                    "Add independent prompt/manuscript clusters or improve model performance "
                    "accounting for intra-cluster correlation."
                ),
            )
        )

    return GateReport(
        gate_name="stats.judge_cluster_audit",
        domain=_DOMAIN,
        verdict=verdict,
        summary=(
            f"Raw={raw_positive_rate:.3f}, Rogan-Gladen={corrected_prevalence:.3f}, "
            f"DEFF={deff:.2f}, 95% CI=[{ci_low:.3f}, {ci_high:.3f}]."
        ),
        metrics={
            "num_clusters": n_clusters,
            "total_observations": total_obs,
            "effective_sample_size": round(n_eff_float, 6),
            "raw_positive_rate": round(raw_positive_rate, 6),
            "corrected_prevalence": round(corrected_prevalence, 6),
            "deff": round(deff, 6),
            "ci_low": round(ci_low, 6),
            "ci_high": round(ci_high, 6),
            "youden_j": round(youden_j, 6),
            "min_corrected_lower_bound": min_corrected_lower_bound,
        },
        findings=tuple(findings),
    )
