"""Pack 4: Paired release statistics, cluster-robust judge calibration, and power solvers."""

from __future__ import annotations

import functools
import math
from collections.abc import Iterator
from pathlib import Path
from statistics import NormalDist
from typing import Any

from invaria.core.models import Finding, GateReport, Severity, Verdict
from invaria.core.registry import register_gate

_DOMAIN = "stats_eval"

_EXACT_DYADIC_CUTOFF: int = 512
_EXACT_TRINOMIAL_MAX_N: int = 25_000
_MAX_SAMPLE_SOLVER_N: int = 1_000_000
_NEGLIGIBLE_TAIL: float = 1e-16
_TANGO_BRACKET_EPS: float = 1e-15
_TANGO_BISECTION_STEPS: int = 80
_ZERO_VAR_TOL: float = 1e-15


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
    mode = math.floor((n + 1) * p)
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
    mode = math.floor((n + 1) * p)
    if smallest >= mode:
        tail = math.fsum(prob for _, prob in _walk_binomial_terms(n, p, smallest, 1))
        return min(1.0, max(0.0, tail))
    lower = math.fsum(prob for _, prob in _walk_binomial_terms(n, p, smallest - 1, -1))
    return min(1.0, max(0.0, 1.0 - lower))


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
    """Exact minimum discordant pairs d required so conditional sign-test power >= target_power."""
    eff_prob = min(1.0, max(0.5001, win_prob))
    lo = 0
    hi = 8
    while _conditional_sign_power(hi, eff_prob, alpha) < target_power:
        if hi >= _MAX_SAMPLE_SOLVER_N:
            return _MAX_SAMPLE_SOLVER_N
        lo = hi
        hi = min(2 * hi, _MAX_SAMPLE_SOLVER_N)
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if _conditional_sign_power(mid, eff_prob, alpha) >= target_power:
            hi = mid
        else:
            lo = mid
    return hi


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
    connor_n = math.ceil(((z_alpha * math.sqrt(eff_rate) + z_beta * alt_sd) / eff_delta) ** 2)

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
    wins = int(params.get("wins", 42))
    losses = int(params.get("losses", 12))
    ties = int(params.get("ties", 146))
    min_effect = float(params.get("min_effect", 0.02))
    alpha = float(params.get("alpha", 0.05))
    target_power = float(params.get("target_power", 0.80))

    findings: list[Finding] = []
    total_n = wins + losses + ties
    discordant = wins + losses

    if wins < 0 or losses < 0 or ties < 0 or total_n <= 0:
        findings.append(
            Finding(
                code="PAIRED_REGRESSION_DETECTED",
                severity=Severity.ERROR,
                message=f"Invalid paired counts: wins={wins}, losses={losses}, ties={ties}.",
                subject="paired_counts",
                remediation="Supply non-negative wins, losses, and ties with total N > 0.",
            )
        )
        return GateReport(
            gate_name="stats.paired_release_gate",
            domain=_DOMAIN,
            verdict=Verdict.FAIL,
            summary="Invalid paired evaluation counts.",
            findings=tuple(findings),
        )

    paired_diff = (wins - losses) / total_n
    p_two_sided, p_one_sided = exact_sign_test_pvalues(wins, losses)
    ci_low, ci_high = tango_paired_score_ci(wins, losses, total_n, alpha=alpha)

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
        ci_low >= 0.0 and p_two_sided < alpha and paired_diff >= min_effect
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

    return GateReport(
        gate_name="stats.paired_release_gate",
        domain=_DOMAIN,
        verdict=verdict,
        summary=(
            f"N={total_n} (W={wins}, L={losses}, T={ties}): diff={paired_diff:+.4f}, "
            f"CI=[{ci_low:+.4f}, {ci_high:+.4f}], p={p_two_sided:.4g}, power={sample_power:.3f}."
        ),
        metrics={
            "total_n": total_n,
            "wins": wins,
            "losses": losses,
            "ties": ties,
            "discordant_pairs": discordant,
            "min_discordant_required": min_discordant_required,
            "paired_difference": round(paired_diff, 6),
            "ci_low": round(ci_low, 6),
            "ci_high": round(ci_high, 6),
            "p_value": round(p_two_sided, 8),
            "p_value_one_sided": round(p_one_sided, 8),
            "achieved_power": round(sample_power, 6),
            "target_power": target_power,
            "min_effect": min_effect,
            "alpha": alpha,
        },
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
    raw_clusters: list[list[int]] = list(params.get("clusters", default_clusters))
    judge_tpr = float(params.get("judge_tpr", 0.90))
    judge_fpr = float(params.get("judge_fpr", 0.10))
    min_corrected_lower_bound = float(params.get("min_corrected_lower_bound", 0.50))

    findings: list[Finding] = []
    youden_j = judge_tpr - judge_fpr

    if (
        not (0.0 <= judge_tpr <= 1.0)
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
                measured=round(youden_j, 6),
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
            summary=f"Degenerate judge calibration (Youden J = {youden_j:.3f} <= 0.05).",
            metrics={
                "youden_j": round(youden_j, 6),
                "judge_tpr": judge_tpr,
                "judge_fpr": judge_fpr,
            },
            findings=tuple(findings),
        )

    non_empty_clusters = [[int(x) for x in cl] for cl in raw_clusters if len(cl) > 0]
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

    # i.i.d. binomial variance vs ratio-estimator cluster-robust variance.
    var_iid = raw_positive_rate * (1.0 - raw_positive_rate) / total_obs
    if n_clusters >= 2:
        sq_residuals = math.fsum(
            (s_g - n_g * raw_positive_rate) ** 2
            for s_g, n_g in zip(cluster_sums, cluster_sizes, strict=True)
        )
        var_cluster = (n_clusters / (n_clusters - 1.0)) * sq_residuals / (total_obs * total_obs)
    else:
        var_cluster = raw_positive_rate * (1.0 - raw_positive_rate)

    deff = (var_cluster / var_iid) if var_iid > _ZERO_VAR_TOL else 1.0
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
    observed_n = int(params.get("observed_n", 200))
    delta_p = float(params.get("delta_p", 0.03))
    discordant_rate = float(params.get("discordant_rate", 0.15))
    alpha = float(params.get("alpha", 0.05))
    target_power = float(params.get("target_power", 0.80))

    findings: list[Finding] = []
    required_n = compute_required_questions(
        delta_p=delta_p,
        discordant_rate=discordant_rate,
        alpha=alpha,
        target_power=target_power,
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
