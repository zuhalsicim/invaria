# Copyright 2026 Zuhal Karadavut
# SPDX-License-Identifier: Apache-2.0
"""Exact trinomial paired power and minimum sample-size solver gate."""

from __future__ import annotations

import math
from pathlib import Path
from statistics import NormalDist
from typing import Any

from invaria.core.models import Finding, GateReport, Severity, Verdict
from invaria.core.registry import register_gate
from invaria.packs.stats_eval._binomial import (
    _DOMAIN,
    _EXACT_TRINOMIAL_MAX_N,
    _MAX_SAMPLE_SOLVER_N,
    _binomial_distribution,
    _binomial_upper_tail,
    _critical_count_two_sided,
)


def _conditional_sign_power(discordant: int, win_prob: float, alpha: float) -> float:
    """Exact conditional power P(W >= crit(d, alpha)) for W ~ Binomial(discordant, win_prob)."""
    crit = _critical_count_two_sided(discordant, alpha)
    if crit is None:
        return 0.0
    return _binomial_upper_tail(crit, discordant, win_prob)


def _min_discordant_for_power(win_prob: float, alpha: float, target_power: float) -> int:
    """Smallest discordant count d so conditional sign-test power >= target_power for all m >= d."""
    eff_prob = min(1.0, max(0.5001, win_prob))
    lo = 0
    hi = 8
    while (
        _conditional_sign_power(hi, eff_prob, alpha) < target_power
        or _conditional_sign_power(min(hi + 1, _MAX_SAMPLE_SOLVER_N), eff_prob, alpha)
        < target_power
    ):
        if hi >= _MAX_SAMPLE_SOLVER_N:
            return _MAX_SAMPLE_SOLVER_N
        lo = hi
        hi = min(2 * hi, _MAX_SAMPLE_SOLVER_N)
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if (
            _conditional_sign_power(mid, eff_prob, alpha) >= target_power
            and _conditional_sign_power(min(mid + 1, _MAX_SAMPLE_SOLVER_N), eff_prob, alpha)
            >= target_power
        ):
            hi = mid
        else:
            lo = mid

    # Refine locally across discrete binomial sawtooth oscillations around `hi`.
    scan_lo = max(1, hi - 64)
    scan_hi = min(_MAX_SAMPLE_SOLVER_N, hi + 64)
    last_under = scan_lo - 1
    for d_cand in range(scan_lo, scan_hi + 1):
        if _conditional_sign_power(d_cand, eff_prob, alpha) < target_power:
            last_under = d_cand
    candidate = min(_MAX_SAMPLE_SOLVER_N, max(1, last_under + 1))
    while candidate < _MAX_SAMPLE_SOLVER_N and (
        _conditional_sign_power(candidate, eff_prob, alpha) < target_power
        or _conditional_sign_power(min(candidate + 1, _MAX_SAMPLE_SOLVER_N), eff_prob, alpha)
        < target_power
    ):
        candidate += 1
    return candidate


def compute_paired_trinomial_power(
    n_questions: int,
    delta_p: float,
    discordant_rate: float = 0.15,
    alpha: float = 0.05,
) -> float:
    """Compute exact (or normal-calibrated large-N) trinomial paired sign-test power."""
    if n_questions <= 0:
        return 0.0
    eff_delta = abs(delta_p)
    if eff_delta == 0.0:
        return 0.0
    eff_rate = min(1.0, max(discordant_rate, eff_delta, 1e-9))
    win_prob = min(1.0, max(0.5, 0.5 + eff_delta / (2.0 * eff_rate)))

    if n_questions <= _EXACT_TRINOMIAL_MAX_N:
        cond_cache: dict[int, float] = {}
        power_sum = 0.0
        for d, prob_d in _binomial_distribution(n_questions, eff_rate):
            if d <= 0:
                continue
            cond = cond_cache.get(d)
            if cond is None:
                cond = _conditional_sign_power(d, win_prob, alpha)
                cond_cache[d] = cond
            power_sum += prob_d * cond
        return min(1.0, max(0.0, power_sum))

    # Connor (1987) normal-calibrated paired trinomial power for very large N.
    z_alpha = NormalDist().inv_cdf(1.0 - alpha / 2.0)
    alt_sd = math.sqrt(max(1e-12, eff_rate - eff_delta * eff_delta))
    z_power = (math.sqrt(n_questions) * eff_delta - z_alpha * math.sqrt(eff_rate)) / alt_sd
    return float(NormalDist().cdf(z_power))


def compute_required_questions(
    delta_p: float,
    discordant_rate: float = 0.15,
    alpha: float = 0.05,
    target_power: float = 0.80,
) -> int:
    """Solve exact trinomial (with large-N normal fallback) paired sample size for target_power."""
    if not (math.isfinite(delta_p) and abs(delta_p) > 0.0):
        msg = f"delta_p must be a non-zero finite effect size, got {delta_p}"
        raise ValueError(msg)
    if not (math.isfinite(discordant_rate) and 0.0 < discordant_rate <= 1.0):
        msg = f"discordant_rate must lie in (0, 1], got {discordant_rate}"
        raise ValueError(msg)
    if not (math.isfinite(alpha) and 0.0 < alpha < 1.0):
        msg = f"alpha must lie strictly in (0, 1), got {alpha}"
        raise ValueError(msg)
    if not (math.isfinite(target_power) and 0.0 < target_power < 1.0):
        msg = f"target_power must lie strictly in (0, 1), got {target_power}"
        raise ValueError(msg)

    eff_delta = abs(delta_p)
    eff_rate = min(1.0, max(discordant_rate, eff_delta))

    # Closed-form Connor (1987) asymptotic estimate used to check whether exact bisection fits.
    z_alpha = NormalDist().inv_cdf(1.0 - alpha / 2.0)
    z_beta = NormalDist().inv_cdf(target_power)
    alt_sd = math.sqrt(max(0.0, eff_rate - eff_delta * eff_delta))
    connor_numer = max(0.0, z_alpha * math.sqrt(eff_rate) + z_beta * alt_sd)
    connor_n = max(1, math.ceil((connor_numer / eff_delta) ** 2))

    if connor_n > _EXACT_TRINOMIAL_MAX_N:
        return max(1, connor_n)

    win_prob = min(1.0, max(0.5, 0.5 + eff_delta / (2.0 * eff_rate)))
    cond_cache: dict[int, float] = {}

    def _exact_power(n_cand: int) -> float:
        total_p = 0.0
        for d, prob_d in _binomial_distribution(n_cand, eff_rate):
            if d <= 0:
                continue
            cond = cond_cache.get(d)
            if cond is None:
                cond = _conditional_sign_power(d, win_prob, alpha)
                cond_cache[d] = cond
            total_p += prob_d * cond
        return min(1.0, max(0.0, total_p))

    lo = 0
    hi = max(8, connor_n)
    while _exact_power(hi) < target_power:
        if hi >= _EXACT_TRINOMIAL_MAX_N:
            return max(hi, connor_n)
        lo = hi
        hi = min(2 * hi, _EXACT_TRINOMIAL_MAX_N)

    while hi - lo > 1:
        mid = (lo + hi) // 2
        if _exact_power(mid) >= target_power:
            hi = mid
        else:
            lo = mid
    return hi


@register_gate(
    name="stats.sample_size_power",
    domain=_DOMAIN,
    description=(
        "Trinomial paired benchmark sample-size and statistical power gate quantifying "
        "how many paired questions are required to detect delta_p reliably."
    ),
    source_repos=("how-many-questions", "Scientia-finita/gate"),
)
def gate_sample_size_power(params: dict[str, Any], base_dir: Path) -> GateReport:
    """Verify whether observed_n meets the trinomial paired question count for target_power."""
    del base_dir
    raw_obs = params.get("observed_n", 200)
    if isinstance(raw_obs, bool):
        raise ValueError("observed_n must be an integer, not bool.")
    observed_n = int(raw_obs)
    delta_p = float(params.get("delta_p", 0.03))
    discordant_rate = float(params.get("discordant_rate", 0.15))
    alpha = float(params.get("alpha", 0.05))
    target_power = float(params.get("target_power", 0.80))

    findings: list[Finding] = []
    if observed_n < 0:
        findings.append(
            Finding(
                code="INVALID_POWER_PARAMETERS",
                severity=Severity.ERROR,
                message=f"observed_n ({observed_n}) must be non-negative.",
                subject="observed_n",
                measured=observed_n,
                threshold=0,
                remediation="Supply a non-negative benchmark sample count observed_n >= 0.",
            )
        )
        return GateReport(
            gate_name="stats.sample_size_power",
            domain=_DOMAIN,
            verdict=Verdict.FAIL,
            summary="Negative observed_n sample size.",
            findings=tuple(findings),
        )

    try:
        required_n = compute_required_questions(
            delta_p=delta_p,
            discordant_rate=discordant_rate,
            alpha=alpha,
            target_power=target_power,
        )
    except ValueError as exc:
        findings.append(
            Finding(
                code="INVALID_POWER_PARAMETERS",
                severity=Severity.ERROR,
                message=f"Invalid sample-size power parameters: {exc}",
                subject="delta_p",
                remediation=(
                    "Supply finite non-zero delta_p, discordant_rate in (0, 1], "
                    "and alpha, target_power in (0, 1)."
                ),
            )
        )
        return GateReport(
            gate_name="stats.sample_size_power",
            domain=_DOMAIN,
            verdict=Verdict.FAIL,
            summary="Invalid trinomial power solver parameters.",
            findings=tuple(findings),
        )
    achieved_power = compute_paired_trinomial_power(
        n_questions=observed_n,
        delta_p=delta_p,
        discordant_rate=discordant_rate,
        alpha=alpha,
    )

    if observed_n < required_n:
        verdict = Verdict.INSUFFICIENT_POWER
        findings.append(
            Finding(
                code="UNDERPOWERED_SAMPLE_SIZE",
                severity=Severity.WARNING,
                message=(
                    f"Benchmark size observed_n={observed_n} is below required_n={required_n} "
                    f"for delta_p={delta_p:.4f} at discordant_rate={discordant_rate:.3f} "
                    f"(achieved_power={achieved_power:.3f} < target_power={target_power:.2f})."
                ),
                subject="observed_n",
                measured=observed_n,
                threshold=required_n,
                remediation=(
                    f"Expand paired evaluation set to at least {required_n} items before "
                    f"claiming non-regression or model superiority."
                ),
            )
        )
    else:
        verdict = Verdict.PASS

    return GateReport(
        gate_name="stats.sample_size_power",
        domain=_DOMAIN,
        verdict=verdict,
        summary=(
            f"observed_n={observed_n} vs required_n={required_n} "
            f"(achieved_power={achieved_power:.3f}, target={target_power:.2f})."
        ),
        metrics={
            "observed_n": observed_n,
            "required_n": required_n,
            "achieved_power": round(achieved_power, 6),
            "target_power": target_power,
            "delta_p": delta_p,
            "discordant_rate": discordant_rate,
            "alpha": alpha,
        },
        findings=tuple(findings),
    )
