# Copyright 2026 Zuhal Karadavut
# SPDX-License-Identifier: Apache-2.0
"""Catalog entries for the Statistical Power domain pack."""

from __future__ import annotations

from invaria.core.catalog.types import GateCatalogEntry

STATS_CATALOG: dict[str, GateCatalogEntry] = {
    "stats.paired_release_gate": GateCatalogEntry(
        gate_name="stats.paired_release_gate",
        domain="stats_eval",
        domain_label="Statistical Power",
        plain_title="Exact Sign-Test & Tango Paired Score Release Gate",
        plain_why=(
            "Promoting a model or solver because its average score nudged up on a small test set "
            "frequently ships random noise or masks paired regressions. Unpaired averages ignore "
            "shared item difficulty, Tango score confidence intervals, and statistical power."
        ),
        key_params=(
            (
                "wins",
                "int = 42",
                "Paired items where candidate outperformed baseline.",
            ),
            (
                "losses",
                "int = 12",
                "Paired items where candidate lost to baseline.",
            ),
            (
                "ties",
                "int = 146",
                "Paired items with identical outcomes.",
            ),
            (
                "min_effect",
                "float = 0.02",
                "Minimum practical net paired gain (wins - losses) / total.",
            ),
            (
                "alpha",
                "float = 0.05",
                "Two-sided Type I significance level.",
            ),
            (
                "target_power",
                "float = 0.80",
                "Required statistical power to separate HOLD from INSUFFICIENT_POWER.",
            ),
        ),
        passing_example={
            "wins": 48,
            "losses": 14,
            "ties": 188,
            "min_effect": 0.02,
            "alpha": 0.05,
            "target_power": 0.80,
        },
        failing_example={
            "wins": 6,
            "losses": 28,
            "ties": 166,
            "min_effect": 0.02,
            "alpha": 0.05,
            "target_power": 0.80,
        },
    ),
    "stats.judge_cluster_audit": GateCatalogEntry(
        gate_name="stats.judge_cluster_audit",
        domain="stats_eval",
        domain_label="Statistical Power",
        plain_title="Rogan-Gladen & Cluster-Robust Judge Calibration",
        plain_why=(
            "Automated evaluators make false-positive and false-negative grading errors, and "
            "multiple rubric items on the same prompt are strongly correlated. Naive i.i.d. "
            "averages ignore judge error rates and design-effect variance inflation, producing "
            "overconfident pass rates."
        ),
        key_params=(
            (
                "clusters",
                "list[list[int]]",
                "Binary 0/1 judge scores grouped by prompt or document cluster.",
            ),
            (
                "judge_tpr",
                "float = 0.90",
                "Judge true positive rate measured on gold labels.",
            ),
            (
                "judge_fpr",
                "float = 0.10",
                "Judge false positive rate measured on gold labels.",
            ),
            (
                "min_corrected_lower_bound",
                "float = 0.50",
                "Minimum required 95% cluster-robust Rogan-Gladen lower confidence bound.",
            ),
        ),
        passing_example={
            "clusters": [
                [1, 1, 1, 1],
                [1, 1, 1, 0],
                [1, 1, 1, 1],
                [1, 1, 0, 1],
                [1, 1, 1, 1],
                [0, 1, 1, 1],
                [1, 1, 1, 1],
                [1, 0, 1, 1],
            ],
            "judge_tpr": 0.92,
            "judge_fpr": 0.08,
            "min_corrected_lower_bound": 0.60,
        },
        failing_example={
            "clusters": [
                [0, 0, 1, 0],
                [0, 0, 0, 0],
                [1, 0, 0, 0],
                [0, 1, 0, 0],
                [0, 0, 0, 1],
                [0, 0, 0, 0],
            ],
            "judge_tpr": 0.90,
            "judge_fpr": 0.10,
            "min_corrected_lower_bound": 0.50,
        },
    ),
    "stats.sample_size_power": GateCatalogEntry(
        gate_name="stats.sample_size_power",
        domain="stats_eval",
        domain_label="Statistical Power",
        plain_title="Trinomial Paired Benchmark Power & Sample-Size Solver",
        plain_why=(
            "A 120-item benchmark cannot reliably detect a 3% accuracy regression when 15% of "
            "question pairs disagree, yet small suites are routinely treated as proof of "
            "non-regression. Solving exact trinomial power blocks underpowered release claims."
        ),
        key_params=(
            (
                "observed_n",
                "int = 200",
                "Current number of paired benchmark items.",
            ),
            (
                "delta_p",
                "float = 0.03",
                "Minimum accuracy difference the benchmark must detect.",
            ),
            (
                "discordant_rate",
                "float = 0.15",
                "Expected fraction of items where baseline and candidate disagree.",
            ),
            (
                "alpha",
                "float = 0.05",
                "Two-sided significance threshold.",
            ),
            (
                "target_power",
                "float = 0.80",
                "Required detection probability (1 - beta).",
            ),
        ),
        passing_example={
            "observed_n": 550,
            "delta_p": 0.05,
            "discordant_rate": 0.15,
            "alpha": 0.05,
            "target_power": 0.80,
        },
        failing_example={
            "observed_n": 120,
            "delta_p": 0.03,
            "discordant_rate": 0.15,
            "alpha": 0.05,
            "target_power": 0.80,
        },
    ),
    "stats.split_leakage": GateCatalogEntry(
        gate_name="stats.split_leakage",
        domain="stats_eval",
        domain_label="Statistical Power",
        plain_title="Tabular Context Target Collapse & Train-Test Row Leakage Gate",
        plain_why=(
            "In-context tabular models divide by zero when a context split or ensemble chunk has "
            "constant target y_train (ptp == 0), and ungrouped random splits leak exact or "
            "near-duplicate feature rows from X_train into X_test, inflating validation accuracy."
        ),
        key_params=(
            (
                "X_train / y_train / X_test",
                "array",
                "Training features (N, D), training targets (N,), and test features (M, D).",
            ),
            (
                "chunk_size",
                "int | None",
                "Optional context chunk size checked for per-chunk ptp(y_chunk) == 0.",
            ),
            (
                "near_dup_atol",
                "float = 1e-8",
                "L-infinity row tolerance for near-duplicate train-to-test leakage.",
            ),
            (
                "max_leakage_fraction",
                "float = 0.0",
                "Maximum allowed fraction of test rows matching training rows.",
            ),
        ),
        passing_example={
            "X_train": [[0.1, 1.2], [0.5, -0.8], [-0.9, 0.3], [1.4, 0.7]],
            "y_train": [0.0, 1.0, 0.0, 1.0],
            "X_test": [[0.25, 0.9], [-0.4, -0.2]],
            "near_dup_atol": 1.0e-8,
            "max_leakage_fraction": 0.0,
        },
        failing_example={
            "X_train": [[0.1, 1.2], [0.5, -0.8], [-0.9, 0.3], [1.4, 0.7]],
            "y_train": [1.0, 1.0, 1.0, 1.0],
            "X_test": [[0.1, 1.2], [-0.4, -0.2]],
            "near_dup_atol": 1.0e-8,
            "max_leakage_fraction": 0.0,
        },
    ),
}
