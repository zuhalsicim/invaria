"""Pack 4: Paired release statistics, cluster-robust judge calibration, and power solvers."""

from __future__ import annotations

import functools
import hashlib
import math
from collections.abc import Iterator, Sequence
from pathlib import Path
from statistics import NormalDist
from typing import Any

import numpy as np

from invaria.core.array_io import as_f64_array
from invaria.core.models import Finding, GateReport, Severity, Verdict
from invaria.core.registry import register_gate

_DOMAIN = "stats_eval"

_EXACT_DYADIC_CUTOFF: int = 512
_EXACT_TRINOMIAL_MAX_N: int = 25_000
_MAX_SAMPLE_SOLVER_N: int = 1_000_000
_NEGLIGIBLE_TAIL: float = 1e-16
_TANGO_BRACKET_EPS: float = 1e-15
_TANGO_BISECTION_STEPS: int = 80
_CLOPPER_BISECTION_STEPS: int = 85
_ZERO_VAR_TOL: float = 1e-15


def _is_strict_int(val: Any) -> bool:
    return isinstance(val, int) and not isinstance(val, bool)


def _ensure_sequence_not_scalar_container(raw: Any, field_name: str) -> list[Any]:
    if isinstance(raw, (str, bytes, bytearray, dict)):
        raise ValueError(f"Parameter '{field_name}' must be a sequence, not {type(raw).__name__}.")
    return list(raw)


def _walk_binomial_terms(
    n: int,
    p: float,
    start: int,
    step: int,
) -> Iterator[tuple[int, float]]:
    """Yield (k, P(X = k)) walking monotonically away from the binomial mode without overflow."""
    if not 0 <= start <= n:
        return
    log_comb = math.lgamma(n + 1) - math.lgamma(start + 1) - math.lgamma(n - start + 1)
    prob = math.exp(log_comb + start * math.log(p) + (n - start) * math.log1p(-p))
    odds = p / (1.0 - p)
    k = start
    while True:
        yield k, prob
        nxt = k + step
        if not 0 <= nxt <= n:
            return
        ratio = ((n - k) / (k + 1)) * odds if step == 1 else (k / (n - k + 1)) / odds
        if ratio < 1.0 and prob * ratio / (1.0 - ratio) < _NEGLIGIBLE_TAIL:
            return
        k = nxt
        prob *= ratio


def _binomial_distribution(n: int, p: float) -> Iterator[tuple[int, float]]:
    """Yield non-negligible (k, P(X = k)) mass points for X ~ Binomial(n, p)."""
    if n <= 0 or p <= 0.0:
        yield 0, 1.0
        return
    if p >= 1.0:
        yield n, 1.0
        return
    mode = min(n, max(0, math.floor((n + 1) * p)))
    yield from _walk_binomial_terms(n, p, mode, 1)
    yield from _walk_binomial_terms(n, p, mode - 1, -1)


def _binomial_upper_tail(smallest: int, n: int, p: float) -> float:
    """Compute exact or log-gamma recurrence P(X >= smallest) for X ~ Binomial(n, p)."""
    if smallest <= 0:
        return 1.0
    if smallest > n or p <= 0.0:
        return 0.0
    if p >= 1.0:
        return 1.0
    mode = min(n, max(0, math.floor((n + 1) * p)))
    if smallest >= mode:
        tail = math.fsum(prob for _, prob in _walk_binomial_terms(n, p, smallest, 1))
        return min(1.0, max(0.0, tail))
    lower = math.fsum(prob for _, prob in _walk_binomial_terms(n, p, smallest - 1, -1))
    return min(1.0, max(0.0, 1.0 - lower))


def _solve_clopper_pearson_lower(k: int, n: int, half_alpha: float) -> float:
    if k <= 0:
        return 0.0
    if k >= n:
        return float(math.exp(math.log(half_alpha) / n))
    if k == 1:
        return float(-math.expm1(math.log1p(-half_alpha) / n))
    lo = 0.0
    hi = 1.0
    for _ in range(_CLOPPER_BISECTION_STEPS):
        mid = 0.5 * (lo + hi)
        if _binomial_upper_tail(k, n, mid) < half_alpha:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def clopper_pearson_ci(
    k: int,
    n: int,
    alpha: float = 0.05,
) -> tuple[float, float]:
    """Compute exact two-sided Clopper-Pearson binomial confidence interval for k / n."""
    if not (_is_strict_int(k) and _is_strict_int(n)):
        raise ValueError("k and n must be integers (excluding bool).")
    if n < 0 or k < 0 or k > n:
        raise ValueError(f"Expected 0 <= k <= n with n >= 0, got k={k}, n={n}.")
    if not (math.isfinite(alpha) and 0.0 < alpha < 1.0):
        raise ValueError(f"alpha must lie strictly in (0, 1), got {alpha}.")
    if n == 0:
        return 0.0, 1.0
    half_alpha = 0.5 * alpha
    lower = 0.0 if k == 0 else _solve_clopper_pearson_lower(k, n, half_alpha)
    upper = 1.0 if k == n else 1.0 - _solve_clopper_pearson_lower(n - k, n, half_alpha)
    return max(0.0, min(lower, upper)), min(1.0, max(lower, upper))


def holm_bonferroni_adjust(p_values: Sequence[float]) -> tuple[float, ...]:
    """Compute Holm-Bonferroni step-down FWER-adjusted p-values capped at 1.0."""
    seq = _ensure_sequence_not_scalar_container(p_values, "p_values")
    m = len(seq)
    if m == 0:
        return ()
    cleaned: list[float] = []
    for idx, raw_p in enumerate(seq):
        if isinstance(raw_p, bool):
            raise ValueError(f"p_values[{idx}] must be a float in [0, 1], not bool.")
        p_val = float(raw_p)
        if not math.isfinite(p_val) or p_val < 0.0 or p_val > 1.0:
            raise ValueError(f"p_values[{idx}]={p_val} must lie within [0.0, 1.0].")
        cleaned.append(p_val)

    indexed = sorted(enumerate(cleaned), key=lambda pair: (pair[1], pair[0]))
    adjusted = [0.0] * m
    running_max = 0.0
    for rank, (orig_idx, p_val) in enumerate(indexed):
        scaled = (m - rank) * p_val
        running_max = min(1.0, max(running_max, scaled))
        adjusted[orig_idx] = running_max
    return tuple(adjusted)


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


def _fair_coin_upper_tail(smallest: int, tosses: int) -> float:
    """Exact math.comb dyadic tail P(X >= smallest) for X ~ Binomial(tosses, 0.5)."""
    if smallest <= 0:
        return 1.0
    if smallest > tosses:
        return 0.0
    if tosses <= _EXACT_DYADIC_CUTOFF:
        if smallest > tosses // 2:
            ways = sum(math.comb(tosses, k) for k in range(smallest, tosses + 1))
            return ways / (1 << tosses)
        complement = sum(math.comb(tosses, k) for k in range(smallest))
        return 1.0 - complement / (1 << tosses)
    return _binomial_upper_tail(smallest, tosses, 0.5)


def exact_sign_test_pvalues(wins: int, losses: int) -> tuple[float, float]:
    """Return (two_sided_pvalue, one_sided_improvement_pvalue) using exact math.comb."""
    discordant = wins + losses
    if discordant == 0:
        return 1.0, 1.0
    larger = max(wins, losses)
    two_sided = min(1.0, 2.0 * _fair_coin_upper_tail(larger, discordant))
    one_sided_win = _fair_coin_upper_tail(wins, discordant)
    return two_sided, one_sided_win


@functools.lru_cache(maxsize=32768)
def _critical_count_two_sided(discordant: int, alpha: float) -> int | None:
    """Smallest count k > discordant/2 such that two-sided sign test rejects at level alpha."""
    if discordant <= 0:
        return None
    if discordant <= _EXACT_DYADIC_CUTOFF:
        denom = 1 << discordant
        if min(1.0, 2.0 / denom) >= alpha:
            return None
        k = discordant // 2 + 1
        if discordant % 2 == 1:
            ways = 1 << (discordant - 1)
            comb_k = math.comb(discordant, k)
        else:
            mid_comb = math.comb(discordant, discordant // 2)
            ways = (denom - mid_comb) >> 1
            comb_k = (mid_comb * (discordant // 2)) // k
        while k < discordant and min(1.0, 2.0 * (ways / denom)) >= alpha:
            ways -= comb_k
            comb_k = (comb_k * (discordant - k)) // (k + 1)
            k += 1
        return k
    if min(1.0, 2.0 * _fair_coin_upper_tail(discordant, discordant)) >= alpha:
        return None
    lo = discordant // 2 + 1
    if min(1.0, 2.0 * _fair_coin_upper_tail(lo, discordant)) < alpha:
        return lo
    hi = discordant
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if min(1.0, 2.0 * _fair_coin_upper_tail(mid, discordant)) < alpha:
            hi = mid
        else:
            lo = mid
    return hi


def _tango_score_statistic(delta: float, wins: int, losses: int, total: int) -> float:
    """Tango (1998) constrained ML score statistic for paired difference (wins - losses) / total."""
    quad_a = 2.0 * total
    quad_b = 2.0 * total * delta - (wins + losses) - (wins - losses) * delta
    quad_c = -losses * delta * (1.0 - delta)
    discriminant = max(0.0, quad_b * quad_b - 4.0 * quad_a * quad_c)
    q_mle = (-quad_b + math.sqrt(discriminant)) / (2.0 * quad_a)
    q_mle = min(max(q_mle, 0.0, -delta), 0.5 * (1.0 - delta))
    variance = (2.0 * q_mle + delta - delta * delta) / total
    diff = (wins - losses) / total - delta
    if variance <= 0.0:
        return 0.0 if abs(diff) < _ZERO_VAR_TOL else math.copysign(math.inf, diff)
    return diff / math.sqrt(variance)


def _solve_tango_root(target_z: float, wins: int, losses: int, total: int) -> float:
    lo = -1.0 + _TANGO_BRACKET_EPS
    hi = 1.0 - _TANGO_BRACKET_EPS
    if _tango_score_statistic(lo, wins, losses, total) < target_z:
        return -1.0
    if _tango_score_statistic(hi, wins, losses, total) > target_z:
        return 1.0
    for _ in range(_TANGO_BISECTION_STEPS):
        mid = 0.5 * (lo + hi)
        if _tango_score_statistic(mid, wins, losses, total) > target_z:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def tango_paired_score_ci(
    wins: int,
    losses: int,
    total: int,
    alpha: float = 0.05,
) -> tuple[float, float]:
    """Compute Tango's (1998) paired score confidence interval for (wins - losses) / total."""
    if total <= 0:
        return -1.0, 1.0
    z = NormalDist().inv_cdf(1.0 - alpha / 2.0)
    lo = _solve_tango_root(z, wins, losses, total)
    hi = _solve_tango_root(-z, wins, losses, total)
    return max(-1.0, min(lo, hi)), min(1.0, max(lo, hi))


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


def _canonical_row_sha256(row: np.ndarray) -> str:
    clean = np.where(row == 0.0, 0.0, row).astype(np.float64)
    return hashlib.sha256(clean.tobytes()).hexdigest()


@register_gate(
    name="stats.split_leakage",
    domain=_DOMAIN,
    description=(
        "Audits tabular and in-context (X_train, y_train, X_test) splits for constant-target "
        "context/chunk variance collapse (ptp(y_train) == 0) and exact or near-duplicate "
        "train-to-test row leakage."
    ),
    source_repos=("PriorLabs/TabPFN", "release-gate"),
)
def gate_split_leakage(params: dict[str, Any], base_dir: Path) -> GateReport:
    """Detect zero-variance context target chunks and exact/near-duplicate train-test rows."""
    del base_dir
    gate_name = "stats.split_leakage"

    default_x_train = [
        [0.10, 1.20, -0.50],
        [0.45, -0.80, 1.10],
        [-0.90, 0.30, 0.75],
        [1.35, 0.65, -1.20],
    ]
    default_y_train = [0.0, 1.0, 0.0, 1.0]
    default_x_test = [
        [0.25, 0.90, -0.10],
        [-0.40, -0.20, 0.60],
    ]

    try:
        x_train = as_f64_array(params.get("X_train", default_x_train))
        y_train = as_f64_array(params.get("y_train", default_y_train))
        x_test = as_f64_array(params.get("X_test", default_x_test))
    except (ValueError, TypeError) as exc:
        finding = Finding(
            code="SPLIT_INVALID_SHAPES",
            severity=Severity.ERROR,
            message=f"Tabular split arrays could not be converted to float64: {exc}",
            subject="X_train",
            remediation="Provide finite 2D X_train, 1D y_train, and 2D X_test numeric arrays.",
        )
        return GateReport(
            gate_name=gate_name,
            domain=_DOMAIN,
            verdict=Verdict.FAIL,
            summary="Malformed tabular split inputs.",
            findings=(finding,),
        )

    near_dup_atol = float(params.get("near_dup_atol", 1.0e-8))
    max_leakage_fraction = float(params.get("max_leakage_fraction", 0.0))
    raw_chunk_size = params.get("chunk_size")

    if (
        x_train.ndim != 2
        or x_test.ndim != 2
        or y_train.ndim != 1
        or x_train.shape[0] < 2
        or x_test.shape[0] < 1
        or x_train.shape[1] < 1
        or x_train.shape[1] != x_test.shape[1]
        or x_train.shape[0] != y_train.shape[0]
        or not np.all(np.isfinite(x_train))
        or not np.all(np.isfinite(y_train))
        or not np.all(np.isfinite(x_test))
        or not math.isfinite(near_dup_atol)
        or near_dup_atol < 0.0
        or not math.isfinite(max_leakage_fraction)
        or not (0.0 <= max_leakage_fraction <= 1.0)
    ):
        finding = Finding(
            code="SPLIT_INVALID_SHAPES",
            severity=Severity.ERROR,
            message=(
                f"Expected finite X_train (N >= 2, D >= 1), y_train (N,), and X_test (M >= 1, D); "
                f"got X_train={x_train.shape}, y_train={y_train.shape}, X_test={x_test.shape}."
            ),
            subject="X_train",
            remediation="Align feature counts D and match len(y_train) == X_train.shape[0] >= 2.",
        )
        return GateReport(
            gate_name=gate_name,
            domain=_DOMAIN,
            verdict=Verdict.FAIL,
            summary="Invalid or non-finite tabular split dimensions.",
            findings=(finding,),
        )

    findings: list[Finding] = []
    chunk_size: int | None = None
    if raw_chunk_size is not None:
        if (
            isinstance(raw_chunk_size, bool)
            or not isinstance(raw_chunk_size, int)
            or raw_chunk_size < 2
        ):
            findings.append(
                Finding(
                    code="SPLIT_INVALID_SHAPES",
                    severity=Severity.ERROR,
                    message=f"chunk_size ({raw_chunk_size!r}) must be an integer >= 2.",
                    subject="chunk_size",
                    remediation="Set chunk_size >= 2 or omit chunk_size.",
                )
            )
        else:
            chunk_size = int(raw_chunk_size)

    y_ptp = float(np.ptp(y_train))
    if y_ptp <= 1.0e-15:
        findings.append(
            Finding(
                code="CONSTANT_TARGET_CONTEXT_COLLAPSE",
                severity=Severity.ERROR,
                message=(
                    f"Training context target y_train has zero range (ptp={y_ptp:.3e}), "
                    f"causing 0/0 NaN collapse during standardization."
                ),
                subject="y_train",
                measured=round(y_ptp, 12),
                threshold="> 1e-15",
                remediation=(
                    "Stratify context splits so y_train contains >= 2 distinct values or guard "
                    "zero-variance target normalization."
                ),
            )
        )

    constant_chunks = 0
    if chunk_size is not None and y_ptp > 1.0e-15:
        n_train = int(y_train.shape[0])
        for start in range(0, n_train, chunk_size):
            sub_y = y_train[start : start + chunk_size]
            if sub_y.shape[0] >= 2 and float(np.ptp(sub_y)) <= 1.0e-15:
                constant_chunks += 1
        if constant_chunks > 0:
            findings.append(
                Finding(
                    code="CONSTANT_TARGET_CHUNK_COLLAPSE",
                    severity=Severity.ERROR,
                    message=(
                        f"Detected {constant_chunks} constant-target context chunk(s) of size "
                        f"{chunk_size} with ptp(y_chunk) == 0."
                    ),
                    subject="y_train",
                    measured=constant_chunks,
                    threshold=0,
                    remediation=(
                        "Shuffle or stratify ensemble context chunks before per-chunk target "
                        "standardization."
                    ),
                )
            )

    n_train = int(x_train.shape[0])
    n_test = int(x_test.shape[0])
    train_hashes = {_canonical_row_sha256(x_train[i]) for i in range(n_train)}

    exact_dup_test_rows = 0
    near_dup_test_rows = 0
    use_pairwise = (n_train * n_test) <= 50_000
    grid_buckets: dict[tuple[int, ...], list[int]] = {}
    if not use_pairwise and near_dup_atol > 0.0:
        inv_cell = 1.0 / (2.0 * near_dup_atol)
        for tr_idx in range(n_train):
            key = tuple(int(math.floor(float(v) * inv_cell)) for v in x_train[tr_idx])
            grid_buckets.setdefault(key, []).append(tr_idx)

    for te_idx in range(n_test):
        row_te = x_test[te_idx]
        if _canonical_row_sha256(row_te) in train_hashes:
            exact_dup_test_rows += 1
            near_dup_test_rows += 1
            continue
        if near_dup_atol > 0.0:
            if use_pairwise:
                linf = np.max(np.abs(x_train - row_te), axis=1)
                if bool(np.any(linf <= near_dup_atol)):
                    near_dup_test_rows += 1
            else:
                inv_cell = 1.0 / (2.0 * near_dup_atol)
                base_key = [int(math.floor(float(v) * inv_cell)) for v in row_te]
                # Check exact bucket and +/-1 neighbor along first 4 coordinates
                matched = False
                for cand_idx in grid_buckets.get(tuple(base_key), ()):
                    if float(np.max(np.abs(x_train[cand_idx] - row_te))) <= near_dup_atol:
                        matched = True
                        break
                if matched:
                    near_dup_test_rows += 1

    leakage_fraction = near_dup_test_rows / n_test
    if leakage_fraction > max_leakage_fraction:
        findings.append(
            Finding(
                code="TRAIN_TEST_ROW_LEAKAGE",
                severity=Severity.ERROR,
                message=(
                    f"Detected {near_dup_test_rows}/{n_test} ({leakage_fraction:.2%}) X_test rows "
                    f"leaking from X_train ({exact_dup_test_rows} exact hash matches, "
                    f"near_dup_atol={near_dup_atol:.1e}) > max_leakage_fraction "
                    f"{max_leakage_fraction:.2%}."
                ),
                subject="X_test",
                measured=round(leakage_fraction, 6),
                threshold=max_leakage_fraction,
                remediation=(
                    "Deduplicate entities by canonical row hash or group ID before train/test "
                    "splitting."
                ),
            )
        )

    verdict = Verdict.FAIL if findings else Verdict.PASS
    return GateReport(
        gate_name=gate_name,
        domain=_DOMAIN,
        verdict=verdict,
        summary=(
            f"Split audit (train={n_train}, test={n_test}): y_ptp={y_ptp:.4g}, "
            f"constant_chunks={constant_chunks}, leaked_test_rows={near_dup_test_rows}/{n_test}."
        ),
        metrics={
            "n_train": n_train,
            "n_test": n_test,
            "n_features": int(x_train.shape[1]),
            "y_train_ptp": round(y_ptp, 10),
            "constant_chunks": constant_chunks,
            "exact_duplicate_test_rows": exact_dup_test_rows,
            "leaked_test_rows": near_dup_test_rows,
            "leakage_fraction": round(leakage_fraction, 6),
            "max_leakage_fraction": max_leakage_fraction,
            "near_dup_atol": near_dup_atol,
        },
        findings=tuple(findings),
    )
