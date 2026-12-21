# Copyright 2026 Zuhal Karadavut
# SPDX-License-Identifier: Apache-2.0
"""Statistical evaluation pack: paired Tango CIs, Rogan-Gladen DEFF, power, leakage."""

from invaria.packs.stats_eval import (
    judge_cluster,
    paired_gate,
    sample_power,
    split_leakage,
)
from invaria.packs.stats_eval._binomial import (
    _binomial_upper_tail,
    clopper_pearson_ci,
    exact_sign_test_pvalues,
    holm_bonferroni_adjust,
    tango_paired_score_ci,
)
from invaria.packs.stats_eval.judge_cluster import (
    gate_judge_cluster_audit,
    kish_cluster_design_effect,
)
from invaria.packs.stats_eval.paired_gate import gate_paired_release
from invaria.packs.stats_eval.sample_power import (
    compute_paired_trinomial_power,
    compute_required_questions,
    gate_sample_size_power,
)
from invaria.packs.stats_eval.split_leakage import gate_split_leakage

__all__ = [
    "_binomial_upper_tail",
    "clopper_pearson_ci",
    "compute_paired_trinomial_power",
    "compute_required_questions",
    "exact_sign_test_pvalues",
    "gate_judge_cluster_audit",
    "gate_paired_release",
    "gate_sample_size_power",
    "gate_split_leakage",
    "holm_bonferroni_adjust",
    "judge_cluster",
    "kish_cluster_design_effect",
    "paired_gate",
    "sample_power",
    "split_leakage",
    "tango_paired_score_ci",
]
