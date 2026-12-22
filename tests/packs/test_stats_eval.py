# Copyright 2026 Zuhal Karadavut
# SPDX-License-Identifier: Apache-2.0
"""Unit and exact combinatorics differential tests for `invaria.packs.stats_eval`."""

from __future__ import annotations

import math

import numpy as np
import pytest

import invaria
from invaria.core.models import Verdict
from invaria.core.runner import run_single_gate
from invaria.packs import stats_eval
from invaria.packs.stats_eval import compute_required_questions


def test_paired_release_gate_verified_pass() -> None:
    report = run_single_gate(
        "stats.paired_release_gate",
        {
            "wins": 48,
            "losses": 12,
            "ties": 140,
            "min_effect": 0.02,
            "alpha": 0.05,
            "target_power": 0.80,
        },
    )
    assert report.verdict == Verdict.PASS
    assert report.findings == ()
    assert float(report.metrics["ci_low"]) >= 0.0
    assert float(report.metrics["p_value"]) < 0.05
    assert float(report.metrics["paired_difference"]) == 0.18


def test_paired_release_gate_regression_fail() -> None:
    report = run_single_gate(
        "stats.paired_release_gate",
        {
            "wins": 6,
            "losses": 28,
            "ties": 166,
            "min_effect": 0.02,
            "alpha": 0.05,
        },
    )
    assert report.verdict == Verdict.FAIL
    assert any(f.code == "PAIRED_REGRESSION_DETECTED" for f in report.findings)
    assert float(report.metrics["ci_high"]) < 0.0


def test_paired_release_gate_insufficient_power() -> None:
    report = run_single_gate(
        "stats.paired_release_gate",
        {
            "wins": 5,
            "losses": 3,
            "ties": 22,
            "min_effect": 0.02,
            "alpha": 0.05,
            "target_power": 0.80,
        },
    )
    assert report.verdict == Verdict.INSUFFICIENT_POWER
    assert any(f.code == "UNDERPOWERED_EVALUATION" for f in report.findings)
    assert float(report.metrics["achieved_power"]) < 0.80


def test_paired_release_gate_borderline_hold() -> None:
    # Well-powered N=3000 benchmark where observed effect (40/3000 = 0.0133) < min_effect=0.02.
    report = run_single_gate(
        "stats.paired_release_gate",
        {
            "wins": 135,
            "losses": 95,
            "ties": 2770,
            "min_effect": 0.02,
            "alpha": 0.05,
            "target_power": 0.80,
        },
    )
    assert report.verdict == Verdict.HOLD
    assert any(f.code == "BORDERLINE_EFFECT" for f in report.findings)
    assert float(report.metrics["achieved_power"]) >= 0.80


def test_judge_cluster_audit_clean_pass() -> None:
    clusters = [[1, 1, 1, 1], [1, 1, 1, 0]] * 8
    report = run_single_gate(
        "stats.judge_cluster_audit",
        {
            "clusters": clusters,
            "judge_tpr": 0.92,
            "judge_fpr": 0.08,
            "min_corrected_lower_bound": 0.70,
        },
    )
    assert report.verdict == Verdict.PASS
    assert report.findings == ()
    assert float(report.metrics["ci_low"]) >= 0.70


def test_judge_cluster_audit_degenerate_youden_fail() -> None:
    report = run_single_gate(
        "stats.judge_cluster_audit",
        {
            "clusters": [[1, 1], [1, 0], [0, 1]],
            "judge_tpr": 0.54,
            "judge_fpr": 0.50,
            "min_corrected_lower_bound": 0.50,
        },
    )
    assert report.verdict == Verdict.FAIL
    assert any(f.code == "DEGENERATE_JUDGE_YOUDEN" for f in report.findings)


def test_judge_cluster_audit_cluster_deff_bound_below_target() -> None:
    # Strongly correlated clusters (ICC ~ 1): 7 all-one clusters and 5 all-zero clusters
    # -> raw = 7/12 = 0.5833, Rogan-Gladen (0.90, 0.10) = 0.6042 >= 0.50,
    # but DEFF ~ 8 inflates SE so 95% lower bound drops well below 0.50 -> HOLD.
    polarized_clusters = [[1] * 8 for _ in range(7)] + [[0] * 8 for _ in range(5)]
    hold_report = run_single_gate(
        "stats.judge_cluster_audit",
        {
            "clusters": polarized_clusters,
            "judge_tpr": 0.90,
            "judge_fpr": 0.10,
            "min_corrected_lower_bound": 0.50,
        },
    )
    assert hold_report.verdict == Verdict.HOLD
    assert any(f.code == "CLUSTER_ADJUSTED_BOUND_BELOW_TARGET" for f in hold_report.findings)
    assert float(hold_report.metrics["deff"]) > 5.0
    assert float(hold_report.metrics["ci_low"]) < 0.50

    # Mostly failing clusters -> corrected prevalence itself < 0.50 -> FAIL.
    low_clusters = [[0, 0, 1, 0] for _ in range(10)]
    fail_report = run_single_gate(
        "stats.judge_cluster_audit",
        {
            "clusters": low_clusters,
            "judge_tpr": 0.90,
            "judge_fpr": 0.10,
            "min_corrected_lower_bound": 0.50,
        },
    )
    assert fail_report.verdict == Verdict.FAIL
    assert any(f.code == "CLUSTER_ADJUSTED_BOUND_BELOW_TARGET" for f in fail_report.findings)


def test_sample_size_power_solver_and_gate() -> None:
    req_small_delta = compute_required_questions(
        delta_p=0.03,
        discordant_rate=0.15,
        alpha=0.05,
        target_power=0.80,
    )
    req_large_delta = compute_required_questions(
        delta_p=0.10,
        discordant_rate=0.15,
        alpha=0.05,
        target_power=0.80,
    )
    assert req_small_delta > 1000
    assert req_small_delta > req_large_delta > 50

    underpowered = run_single_gate(
        "stats.sample_size_power",
        {
            "observed_n": 200,
            "delta_p": 0.03,
            "discordant_rate": 0.15,
            "alpha": 0.05,
            "target_power": 0.80,
        },
    )
    assert underpowered.verdict == Verdict.INSUFFICIENT_POWER
    assert int(underpowered.metrics["required_n"]) == req_small_delta

    powered = run_single_gate(
        "stats.sample_size_power",
        {
            "observed_n": req_small_delta,
            "delta_p": 0.03,
            "discordant_rate": 0.15,
            "alpha": 0.05,
            "target_power": 0.80,
        },
    )
    assert powered.verdict == Verdict.PASS
    assert float(powered.metrics["achieved_power"]) >= 0.80


def test_gate_stats_split_leakage_constant_chunks_and_signed_zero_row_hashes() -> None:
    ok = invaria.check(
        "stats.split_leakage",
        X_train=[[0.0, 1.0], [1.0, 2.0], [2.0, 3.0], [3.0, 4.0]],
        y_train=[0.0, 1.0, 0.0, 1.0],
        X_test=[[9.0, 9.0], [8.0, 8.0]],
        chunk_size=2,
    )
    assert ok.verdict == Verdict.PASS

    # Global y_train has ptp=1.0, yet chunk 0 ([0.0, 0.0]) has ptp=0.0, plus -0.0/+0.0 leaked row
    leak_and_chunk = invaria.check(
        "stats.split_leakage",
        X_train=[[-0.0, 1.5], [1.0, 2.0], [2.0, 3.0], [3.0, 4.0]],
        y_train=[0.0, 0.0, 1.0, 1.0],
        X_test=[[0.0, 1.5], [8.0, 8.0]],
        chunk_size=2,
    )
    assert leak_and_chunk.verdict == Verdict.FAIL
    codes = {f.code for f in leak_and_chunk.findings}
    assert "CONSTANT_TARGET_CHUNK_COLLAPSE" in codes
    assert "TRAIN_TEST_ROW_LEAKAGE" in codes
    assert leak_and_chunk.metrics["exact_duplicate_test_rows"] == 1


@pytest.mark.parametrize("straddle_dims", [(0,), (5,), (0, 1, 2, 3, 4, 5)])
def test_gate_stats_split_leakage_finds_near_duplicate_across_bucket_edge(
    straddle_dims: tuple[int, ...],
) -> None:
    # 600 x 100 row pairs exceed the 50,000-pair limit, so candidates come from the bucket grid.
    rng = np.random.default_rng(0)
    x_train = rng.uniform(10.0, 20.0, size=(600, 6))
    x_test = rng.uniform(30.0, 40.0, size=(100, 6))
    edge = 50_000_000 * 2.0e-8  # boundary between two cells of width 2 * near_dup_atol
    x_test[0] = x_train[0]
    for dim in straddle_dims:
        x_train[0, dim] = edge - 1.0e-9
        x_test[0, dim] = edge + 1.0e-9

    report = invaria.check(
        "stats.split_leakage",
        X_train=x_train,
        y_train=[float(i % 2) for i in range(600)],
        X_test=x_test,
        near_dup_atol=1.0e-8,
    )
    assert report.metrics["exact_duplicate_test_rows"] == 0
    assert report.metrics["leaked_test_rows"] == 1
    assert report.verdict == Verdict.FAIL
    assert [f.code for f in report.findings] == ["TRAIN_TEST_ROW_LEAKAGE"]


@pytest.mark.parametrize("n_features", [1, 3, 8])
def test_gate_stats_split_leakage_bucket_count_matches_brute_force(n_features: int) -> None:
    atol = 1.0e-3
    rng = np.random.default_rng(7)
    x_train = rng.uniform(-1.0e3, 1.0e3, size=(600, n_features))
    # Half of the training rows share one leading value, as in a zero-inflated column.
    x_train[:, 0] = np.where(np.arange(600) < 300, 0.0, x_train[:, 0])
    # Offsets reach just past the tolerance, so some copies are near-duplicates and some are not.
    x_test = x_train[:200] + rng.uniform(-1.2 * atol, 1.2 * atol, size=(200, n_features))
    linf = np.max(np.abs(x_test[:, None, :] - x_train[None, :, :]), axis=2)
    expected = int(np.count_nonzero(np.min(linf, axis=1) <= atol))
    assert 0 < expected < 200

    report = invaria.check(
        "stats.split_leakage",
        X_train=x_train,
        y_train=[float(i % 2) for i in range(600)],
        X_test=x_test,
        near_dup_atol=atol,
    )
    assert report.metrics["exact_duplicate_test_rows"] == 0
    assert report.metrics["leaked_test_rows"] == expected


def _brute_binomial_upper_tail(k: int, n: int, p: float) -> float:
    if k <= 0:
        return 1.0
    if k > n or p <= 0.0:
        return 0.0
    if p >= 1.0:
        return 1.0
    return float(
        math.fsum(math.comb(n, i) * (p**i) * ((1.0 - p) ** (n - i)) for i in range(k, n + 1))
    )


def test_pack4_clopper_pearson_and_sign_test_differential_against_exact_comb() -> None:
    alphas = [0.01, 0.05, 0.10]
    ns = [0, 1, 2, 5, 10, 20, 100, 1000]

    for alpha in alphas:
        assert stats_eval.clopper_pearson_ci(0, 0, alpha=alpha) == (0.0, 1.0)

    # All ties (d = 0) in paired sign test and paired release gate
    assert stats_eval.exact_sign_test_pvalues(0, 0) == (1.0, 1.0)
    ties_only = run_single_gate(
        "stats.paired_release_gate",
        {"wins": 0, "losses": 0, "ties": 25, "min_effect": 0.05, "alpha": 0.05},
    )
    assert ties_only.verdict in (Verdict.INSUFFICIENT_POWER, Verdict.HOLD)
    assert ties_only.metrics["cond_win_ci_low"] == 0.0
    assert ties_only.metrics["cond_win_ci_high"] == 1.0

    for n in ns:
        if n == 0:
            continue
        candidate_ks = sorted({0, 1, n // 2, n - 1, n})
        for alpha in alphas:
            half_alpha = 0.5 * alpha
            for k in candidate_ks:
                lo, hi = stats_eval.clopper_pearson_ci(k, n, alpha=alpha)
                assert 0.0 <= lo <= (k / n) + 1e-12
                assert (k / n) - 1e-12 <= hi <= 1.0
                if k == 0:
                    assert lo == 0.0
                else:
                    # Exact defining root equation: P(X >= k | n, lo) == alpha / 2
                    tail_lo = stats_eval._binomial_upper_tail(k, n, lo)
                    assert tail_lo == pytest.approx(half_alpha, rel=1e-11, abs=1e-14)
                    if n <= 100:
                        assert _brute_binomial_upper_tail(k, n, lo) == pytest.approx(
                            half_alpha, rel=1e-11, abs=1e-14
                        )
                if k == n:
                    assert hi == 1.0
                else:
                    # Exact defining root equation: P(X <= k | n, hi) == alpha / 2
                    lower_tail_hi = 1.0 - stats_eval._binomial_upper_tail(k + 1, n, hi)
                    assert lower_tail_hi == pytest.approx(half_alpha, rel=1e-11, abs=1e-14)
                    if n <= 100:
                        brute_le = 1.0 - _brute_binomial_upper_tail(k + 1, n, hi)
                        assert brute_le == pytest.approx(half_alpha, rel=1e-11, abs=1e-14)

                # Exact reflection symmetry: CI(n - k, n) == (1 - hi, 1 - lo)
                lo_sym, hi_sym = stats_eval.clopper_pearson_ci(n - k, n, alpha=alpha)
                assert lo_sym == pytest.approx(1.0 - hi, abs=1e-14)
                assert hi_sym == pytest.approx(1.0 - lo, abs=1e-14)

                # Differential sign-test exact math.comb verification across all n <= 1000
                p_two, p_one = stats_eval.exact_sign_test_pvalues(k, n - k)
                larger = max(k, n - k)
                exact_one = sum(math.comb(n, i) for i in range(k, n + 1)) / (1 << n)
                exact_two = min(
                    1.0, 2.0 * sum(math.comb(n, i) for i in range(larger, n + 1)) / (1 << n)
                )
                assert p_one == pytest.approx(exact_one, rel=1e-11, abs=1e-14)
                assert p_two == pytest.approx(exact_two, rel=1e-11, abs=1e-14)


def test_pack4_kish_unequal_clusters_icc_bounds_and_holm_bonferroni_monotonicity() -> None:
    # Equal clusters of size m=5 with ICC=0.25 -> DEFF = 1 + (5 - 1)*0.25 = 2.0
    deff_eq, neff_eq = stats_eval.kish_cluster_design_effect([5, 5, 5, 5], 0.25)
    assert deff_eq == pytest.approx(2.0)
    assert neff_eq == pytest.approx(10.0)

    # Unequal clusters [10, 2, 2, 2] (total=16, sum(n_g^2)/total = 112/16 = 7.0 > mean 4.0)
    deff_uneq, neff_uneq = stats_eval.kish_cluster_design_effect([10, 2, 2, 2], 0.25)
    assert deff_uneq == pytest.approx(1.0 + (7.0 - 1.0) * 0.25)
    assert deff_uneq > 1.0 + (4.0 - 1.0) * 0.25
    assert neff_uneq == pytest.approx(16.0 / deff_uneq)

    # ICC < 0 and ICC > 1 must be rejected both by helper and gate.
    for bad_icc in (-0.1, 1.1, float("nan")):
        with pytest.raises(ValueError):
            stats_eval.kish_cluster_design_effect([4, 4, 4], bad_icc)
        rep_bad_icc = run_single_gate(
            "stats.judge_cluster_audit",
            {"clusters": [[1, 1], [1, 0], [1, 1]], "icc": bad_icc},
        )
        assert rep_bad_icc.verdict == Verdict.FAIL
        assert any(f.code == "INVALID_CLUSTER_ICC" for f in rep_bad_icc.findings)

    # 2 all-one clusters and negative-ICC [1, 0] clusters must never collapse CI width to 0.
    two_all_ones = run_single_gate(
        "stats.judge_cluster_audit",
        {
            "clusters": [[1, 1, 1, 1], [1, 1, 1, 1]],
            "judge_tpr": 0.90,
            "judge_fpr": 0.10,
            "min_corrected_lower_bound": 0.90,
        },
    )
    assert two_all_ones.verdict == Verdict.HOLD
    assert float(two_all_ones.metrics["ci_low"]) < 0.20

    neg_icc_clusters = run_single_gate(
        "stats.judge_cluster_audit",
        {"clusters": [[1, 0], [1, 0], [1, 0], [1, 0]], "min_corrected_lower_bound": 0.49},
    )
    assert float(neg_icc_clusters.metrics["deff"]) >= 1.0
    assert float(neg_icc_clusters.metrics["ci_high"]) > float(neg_icc_clusters.metrics["ci_low"])

    # Holm-Bonferroni step-down monotonicity and cap at 1.0.
    raw_p = [0.60, 0.004, 0.018, 0.019, 0.75]
    adj_p = stats_eval.holm_bonferroni_adjust(raw_p)
    order = sorted(range(len(raw_p)), key=lambda idx: raw_p[idx])
    sorted_adj = [adj_p[idx] for idx in order]
    assert all(0.0 <= p <= 1.0 for p in sorted_adj)
    assert all(sorted_adj[i] <= sorted_adj[i + 1] + 1e-15 for i in range(len(sorted_adj) - 1))
    assert sorted_adj == pytest.approx([0.020, 0.072, 0.072, 1.0, 1.0])
