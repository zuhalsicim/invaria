# Copyright 2026 Zuhal Karadavut
# SPDX-License-Identifier: Apache-2.0
"""Calibrated paired release gate combining sign tests, Tango CIs, and power."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

from invaria.core.models import Finding, GateReport, Severity, Verdict
from invaria.core.registry import register_gate
from invaria.packs.stats_eval._binomial import (
    _DOMAIN,
    _ensure_sequence_not_scalar_container,
    clopper_pearson_ci,
    exact_sign_test_pvalues,
    holm_bonferroni_adjust,
    tango_paired_score_ci,
)
from invaria.packs.stats_eval.sample_power import (
    _min_discordant_for_power,
    compute_paired_trinomial_power,
)


@register_gate(
    name="stats.paired_release_gate",
    domain=_DOMAIN,
    description=(
        "Exact binomial sign-test and Tango paired score confidence interval release gate "
        "separating verified improvements, regressions, borderline effects, and underpowered runs."
    ),
    source_repos=(
        "release-gate",
        "dynamics-release-gate",
        "Scientia-finita/gate",
        "quantum-vs-classical",
    ),
)
def gate_paired_release(params: dict[str, Any], base_dir: Path) -> GateReport:
    """Evaluate paired wins/losses/ties with exact binomial p-values, Tango CI, and power."""
    del base_dir
    raw_wins = params.get("wins", 42)
    raw_losses = params.get("losses", 12)
    raw_ties = params.get("ties", 146)
    if isinstance(raw_wins, bool) or isinstance(raw_losses, bool) or isinstance(raw_ties, bool):
        raise ValueError("wins, losses, and ties must be integers, not booleans.")
    wins = int(raw_wins)
    losses = int(raw_losses)
    ties = int(raw_ties)
    min_effect = float(params.get("min_effect", 0.02))
    alpha = float(params.get("alpha", 0.05))
    target_power = float(params.get("target_power", 0.80))
    raw_family_p = params.get("family_p_values")

    findings: list[Finding] = []
    total_n = wins + losses + ties
    discordant = wins + losses

    if (
        wins < 0
        or losses < 0
        or ties < 0
        or total_n <= 0
        or not math.isfinite(min_effect)
        or abs(min_effect) > 1.0
        or not math.isfinite(alpha)
        or not (0.0 < alpha < 1.0)
        or not math.isfinite(target_power)
        or not (0.0 < target_power < 1.0)
    ):
        findings.append(
            Finding(
                code="PAIRED_REGRESSION_DETECTED",
                severity=Severity.ERROR,
                message=(
                    f"Invalid paired release parameters: wins={wins}, losses={losses}, "
                    f"ties={ties}, min_effect={min_effect}, alpha={alpha}, "
                    f"target_power={target_power}."
                ),
                subject="paired_counts",
                remediation=(
                    "Supply non-negative wins, losses, ties (total N > 0), |min_effect| <= 1, "
                    "and alpha, target_power strictly in (0, 1)."
                ),
            )
        )
        return GateReport(
            gate_name="stats.paired_release_gate",
            domain=_DOMAIN,
            verdict=Verdict.FAIL,
            summary="Invalid paired evaluation counts or significance/power thresholds.",
            findings=tuple(findings),
        )

    paired_diff = (wins - losses) / total_n
    p_two_sided, p_one_sided = exact_sign_test_pvalues(wins, losses)
    ci_low, ci_high = tango_paired_score_ci(wins, losses, total_n, alpha=alpha)
    cp_low, cp_high = clopper_pearson_ci(wins, discordant, alpha=alpha)

    p_effective = p_two_sided
    holm_max_p: float | None = None
    if raw_family_p is not None:
        all_p = [
            p_two_sided,
            *[
                float(x)
                for x in _ensure_sequence_not_scalar_container(raw_family_p, "family_p_values")
            ],
        ]
        adjusted_p = holm_bonferroni_adjust(all_p)
        p_effective = adjusted_p[0]
        holm_max_p = max(adjusted_p)

    eff_target_effect = max(abs(min_effect), 1e-4)
    obs_discordant_rate = discordant / total_n if discordant > 0 else eff_target_effect
    eff_discordant_rate = min(1.0, max(obs_discordant_rate, eff_target_effect))
    alt_win_prob = min(1.0, 0.5 + eff_target_effect / (2.0 * eff_discordant_rate))

    min_discordant_required = _min_discordant_for_power(alt_win_prob, alpha, target_power)
    sample_power = compute_paired_trinomial_power(
        total_n,
        eff_target_effect,
        eff_discordant_rate,
        alpha=alpha,
    )

    non_inferiority_verified = (
        wins == 0
        and losses == 0
        and min_effect > 0.0
        and ci_low >= -min_effect
        and ci_high <= min_effect
        and (-math.log(alpha) / total_n) <= min_effect
        and sample_power >= target_power
    ) or (min_effect <= 0.0 and ci_low >= min_effect and sample_power >= target_power)

    if ci_high < 0.0 or (wins < losses and p_two_sided < alpha):
        verdict = Verdict.FAIL
        findings.append(
            Finding(
                code="PAIRED_REGRESSION_DETECTED",
                severity=Severity.ERROR,
                message=(
                    f"Statistically significant paired regression detected: "
                    f"diff={paired_diff:.4f}, 95% Tango CI [{ci_low:.4f}, {ci_high:.4f}], "
                    f"exact sign p={p_two_sided:.4g}."
                ),
                subject="paired_difference",
                measured=round(paired_diff, 6),
                threshold=0.0,
                remediation="Block candidate release and inspect discordant regression cases.",
            )
        )
    elif (
        ci_low >= 0.0 and p_effective < alpha and paired_diff >= min_effect
    ) or non_inferiority_verified:
        verdict = Verdict.PASS
    elif sample_power < target_power:
        verdict = Verdict.INSUFFICIENT_POWER
        findings.append(
            Finding(
                code="UNDERPOWERED_EVALUATION",
                severity=Severity.WARNING,
                message=(
                    f"Inconclusive paired comparison with sample power {sample_power:.3f} < "
                    f"target_power {target_power:.2f} at min_effect={min_effect:.4f} "
                    f"(discordant={discordant}, min_discordant_required={min_discordant_required})."
                ),
                subject="sample_power",
                measured=round(sample_power, 4),
                threshold=target_power,
                remediation=(
                    f"Collect at least {min_discordant_required} discordant paired evaluations "
                    f"before making a release decision."
                ),
            )
        )
    else:
        verdict = Verdict.HOLD
        findings.append(
            Finding(
                code="BORDERLINE_EFFECT",
                severity=Severity.WARNING,
                message=(
                    f"Paired effect {paired_diff:.4f} (CI [{ci_low:.4f}, {ci_high:.4f}], "
                    f"p={p_two_sided:.4g}) did not clear min_effect={min_effect:.4f} despite "
                    f"adequate statistical power ({sample_power:.3f})."
                ),
                subject="paired_difference",
                measured=round(paired_diff, 6),
                threshold=min_effect,
                remediation="Hold promotion until candidate exceeds the minimum practical effect.",
            )
        )

    metrics_out: dict[str, float | int | str | bool] = {
        "total_n": total_n,
        "wins": wins,
        "losses": losses,
        "ties": ties,
        "discordant_pairs": discordant,
        "min_discordant_required": min_discordant_required,
        "paired_difference": round(paired_diff, 6),
        "ci_low": round(ci_low, 6),
        "ci_high": round(ci_high, 6),
        "cond_win_ci_low": round(cp_low, 6),
        "cond_win_ci_high": round(cp_high, 6),
        "p_value": round(p_two_sided, 8),
        "p_value_holm_adjusted": round(p_effective, 8),
        "p_value_one_sided": round(p_one_sided, 8),
        "achieved_power": round(sample_power, 6),
        "target_power": target_power,
        "min_effect": min_effect,
        "alpha": alpha,
    }
    if holm_max_p is not None:
        metrics_out["family_holm_max_p"] = round(holm_max_p, 8)

    return GateReport(
        gate_name="stats.paired_release_gate",
        domain=_DOMAIN,
        verdict=verdict,
        summary=(
            f"N={total_n} (W={wins}, L={losses}, T={ties}): diff={paired_diff:+.4f}, "
            f"CI=[{ci_low:+.4f}, {ci_high:+.4f}], p={p_two_sided:.4g}, power={sample_power:.3f}."
        ),
        metrics=metrics_out,
        findings=tuple(findings),
    )
