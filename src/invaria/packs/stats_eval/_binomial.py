# Copyright 2026 Zuhal Karadavut
# SPDX-License-Identifier: Apache-2.0
"""Exact binomial, Clopper-Pearson, sign-test, Holm, and Tango score solvers."""

from __future__ import annotations

import functools
import math
from collections.abc import Iterator, Sequence
from statistics import NormalDist
from typing import Any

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
