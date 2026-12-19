"""Unit tests for Pack 4 (stats_eval): paired release gate, cluster judge audit, and power."""

from __future__ import annotations

from invaria.core.models import Verdict
from invaria.core.runner import run_single_gate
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
