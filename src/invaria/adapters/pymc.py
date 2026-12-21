# Copyright 2026 Zuhal Karadavut
# SPDX-License-Identifier: Apache-2.0
"""PyMC / ArviZ / CausalPy MCMC diagnostics, Frechet consistency, and PyTensor rewrite parity."""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from typing import Any, Protocol, runtime_checkable

import numpy as np
from numpy.typing import NDArray

from invaria._vericore_bridge import check_frechet_consistency
from invaria.core.array_io import as_f64_array
from invaria.core.models import Finding, GateReport, Severity, Verdict


@runtime_checkable
class InferenceDataProtocol(Protocol):
    """Duck-typed protocol matching arviz.InferenceData, xarray.DataTree, or dict containers."""


def _lookup_group(idata: Any, group_name: str) -> Any:
    if isinstance(idata, Mapping) and group_name in idata:
        grp = idata[group_name]
    elif (
        hasattr(idata, "children")
        and isinstance(idata.children, Mapping)
        and group_name in idata.children
    ):
        grp = idata.children[group_name]
    elif hasattr(idata, group_name):
        grp = getattr(idata, group_name)
    else:
        try:
            grp = idata[group_name]
        except Exception:
            return None

    if hasattr(grp, "ds") and grp.ds is not None:
        return grp.ds
    if callable(getattr(grp, "to_dataset", None)):
        try:
            return grp.to_dataset()
        except Exception:
            return grp
    return grp


def _list_group_vars(group: Any) -> list[str]:
    if group is None:
        return []
    if isinstance(group, Mapping):
        return [str(k) for k in group]
    data_vars = getattr(group, "data_vars", None)
    if data_vars is not None and hasattr(data_vars, "__iter__"):
        return [str(k) for k in data_vars]
    if hasattr(group, "__iter__"):
        return [str(k) for k in group]
    return []


def _extract_group_array(group: Any, var_name: str) -> NDArray[np.float64] | None:
    if group is None:
        return None
    raw = None
    if isinstance(group, Mapping) and var_name in group:
        raw = group[var_name]
    else:
        data_vars = getattr(group, "data_vars", None)
        if data_vars is not None and var_name in data_vars:
            raw = data_vars[var_name]
        else:
            try:
                raw = group[var_name]
            except Exception:
                raw = getattr(group, var_name, None)
    if raw is None:
        return None
    return as_f64_array(raw)


def _compute_min_chain_ebfmi(energy: NDArray[np.float64]) -> float:
    """Compute minimum per-chain Bayesian Fraction of Missing Information (E-BFMI)."""
    chains = energy.reshape(1, -1) if energy.ndim == 1 else energy.reshape(-1, energy.shape[-1])
    min_val = math.inf
    for c_idx in range(int(chains.shape[0])):
        e_chain = chains[c_idx]
        if e_chain.shape[0] < 3:
            continue
        diffs = np.diff(e_chain)
        numer = float(np.sum(diffs * diffs))
        centered = e_chain - float(np.mean(e_chain))
        denom = float(np.sum(centered * centered))
        ebfmi = (numer / denom) if denom > 1.0e-15 else 1.0
        min_val = min(min_val, ebfmi)
    return 1.0 if not math.isfinite(min_val) else float(min_val)


def audit_inference_data(
    idata: InferenceDataProtocol | Any,
    *,
    max_divergence_rate: float = 0.005,
    min_ebfmi: float = 0.30,
    check_prob_bounds: bool = True,
) -> GateReport:
    """Audit InferenceData or DataTree for divergences, E-BFMI, CausalPy noise, and Frechet."""
    gate_name = "adapters.pymc_inference_data"
    domain = "stats_eval"
    findings: list[Finding] = []

    sample_stats = _lookup_group(idata, "sample_stats")
    posterior = _lookup_group(idata, "posterior")
    post_pred = _lookup_group(idata, "posterior_predictive")

    div_rate = 0.0
    div_count = 0
    total_draws = 0
    if sample_stats is not None:
        div_arr = _extract_group_array(sample_stats, "diverging")
        if div_arr is not None and div_arr.size > 0:
            total_draws = int(div_arr.size)
            div_mask = div_arr > 0.5
            div_count = int(np.sum(div_mask))
            div_rate = float(div_count / total_draws)
            if div_rate > max_divergence_rate:
                findings.append(
                    Finding(
                        code="PYMC_NUTS_DIVERGENCE_EXCESS",
                        severity=Severity.ERROR,
                        message=(
                            f"HMC/NUTS post-warmup divergence rate {div_rate:.4f} "
                            f"({div_count}/{total_draws}) exceeds {max_divergence_rate:.4f}."
                        ),
                        subject="sample_stats.diverging",
                        measured=round(div_rate, 6),
                        threshold=max_divergence_rate,
                        remediation=(
                            "Reparameterize hierarchical funnels (non-centered parameterization) "
                            "or increase target_accept toward 0.95."
                        ),
                    )
                )

    min_chain_ebfmi = 1.0
    if sample_stats is not None:
        energy_arr = _extract_group_array(sample_stats, "energy")
        if energy_arr is not None and energy_arr.size >= 3:
            min_chain_ebfmi = _compute_min_chain_ebfmi(energy_arr)
            if min_chain_ebfmi < min_ebfmi:
                findings.append(
                    Finding(
                        code="PYMC_LOW_EBFMI_ENERGY_FUNNEL",
                        severity=Severity.ERROR,
                        message=(
                            f"Minimum chain E-BFMI {min_chain_ebfmi:.4f} < {min_ebfmi:.2f} "
                            f"indicates poor Hamiltonian energy exploration across posterior tails."
                        ),
                        subject="sample_stats.energy",
                        measured=round(min_chain_ebfmi, 6),
                        threshold=min_ebfmi,
                        remediation=(
                            "Reparameterize heavy-tailed or funnel geometry before trusting CIs."
                        ),
                    )
                )

    # CausalPy#1502 check: posterior['mu'] vs posterior_predictive['y_hat' / 'y' / first var]
    obs_noise_var_ratio = 1.0
    if posterior is not None and post_pred is not None:
        mu_arr = _extract_group_array(posterior, "mu")
        pp_vars = _list_group_vars(post_pred)
        pp_target_name = (
            "y_hat"
            if "y_hat" in pp_vars
            else ("y" if "y" in pp_vars else (pp_vars[0] if pp_vars else ""))
        )
        pp_arr = _extract_group_array(post_pred, pp_target_name) if pp_target_name else None
        if (
            mu_arr is not None
            and pp_arr is not None
            and mu_arr.shape == pp_arr.shape
            and mu_arr.size > 1
        ):
            residual = pp_arr - mu_arr
            res_rms = float(np.sqrt(np.mean(residual * residual)))
            mu_std = max(float(np.std(mu_arr)), 1.0e-12)
            obs_noise_var_ratio = float(np.var(pp_arr) / max(float(np.var(mu_arr)), 1.0e-18))
            if res_rms <= 1.0e-9 * max(1.0, mu_std):
                findings.append(
                    Finding(
                        code="CAUSALPY_OBSERVATION_NOISE_OMITTED",
                        severity=Severity.ERROR,
                        message=(
                            f"posterior_predictive['{pp_target_name}'] matches noiseless "
                            f"posterior['mu'] (residual RMS={res_rms:.3e}), omitting "
                            f"observation-level likelihood noise."
                        ),
                        subject=f"posterior_predictive.{pp_target_name}",
                        measured=round(res_rms, 10),
                        threshold="> 0 observation noise",
                        remediation=(
                            "Sample predictive bands from the full observation likelihood rather "
                            "than copying deterministic conditional mean mu."
                        ),
                    )
                )

    # Exact rational Frechet-Boole posterior probability & credible-interval consistency
    frechet_checked = False
    if check_prob_bounds and posterior is not None:
        p_vars = _list_group_vars(posterior)
        prob_candidates = [
            v for v in p_vars if v in ("p_a", "p_b", "p_ab", "p_union") or v.startswith("prob_")
        ]
        for v_name in prob_candidates:
            v_arr = _extract_group_array(posterior, v_name)
            if v_arr is not None and v_arr.size > 0:
                frechet_checked = True
                v_min = float(np.min(v_arr))
                v_max = float(np.max(v_arr))
                if not np.all(np.isfinite(v_arr)) or v_min < -1.0e-9 or v_max > 1.0 + 1.0e-9:
                    findings.append(
                        Finding(
                            code="PYMC_PROBABILITY_OUT_OF_UNIT_INTERVAL",
                            severity=Severity.ERROR,
                            message=(
                                f"Posterior probability variable '{v_name}' escaped [0, 1] "
                                f"(range=[{v_min:.4f}, {v_max:.4f}])."
                            ),
                            subject=f"posterior.{v_name}",
                            measured=round(v_max if v_max > 1.0 else v_min, 6),
                            threshold="[0.0, 1.0]",
                            remediation=(
                                "Constrain probability parameters via Beta/Dirichlet or invlogit."
                            ),
                        )
                    )

        pa_arr = _extract_group_array(posterior, "p_a")
        pb_arr = _extract_group_array(posterior, "p_b")
        pab_arr = _extract_group_array(posterior, "p_ab")
        pun_arr = _extract_group_array(posterior, "p_union")
        if (
            pa_arr is not None
            and pb_arr is not None
            and (pab_arr is not None or pun_arr is not None)
        ):
            frechet_checked = True

            def _interval_pair(arr: NDArray[np.float64]) -> tuple[float, float]:
                lo = round(max(0.0, min(1.0, float(np.quantile(arr, 0.05)))), 6)
                hi = round(max(lo, min(1.0, float(np.quantile(arr, 0.95)))), 6)
                return lo, hi

            pa_iv = _interval_pair(pa_arr)
            pb_iv = _interval_pair(pb_arr)
            pab_iv = _interval_pair(pab_arr) if pab_arr is not None else None
            pun_iv = _interval_pair(pun_arr) if pun_arr is not None else None

            fr_res = check_frechet_consistency(pa_iv, pb_iv, p_ab=pab_iv, p_union=pun_iv)
            # Also check draw-wise Frechet inequality P(A & B) <= min(P(A), P(B)) and >= P(A)+P(B)-1
            draw_violation = False
            if pab_arr is not None and pa_arr.shape == pb_arr.shape == pab_arr.shape:
                upper_breach = bool(np.any(pab_arr > np.minimum(pa_arr, pb_arr) + 1.0e-7))
                lower_breach = bool(
                    np.any(pab_arr < np.maximum(0.0, pa_arr + pb_arr - 1.0) - 1.0e-7)
                )
                draw_violation = upper_breach or lower_breach

            if not fr_res.consistent or draw_violation:
                reason_msg = (
                    "; ".join(fr_res.violations)
                    if fr_res.violations
                    else "Posterior draws violate P(A)+P(B)-1 <= P(A & B) <= min(P(A), P(B))."
                )
                findings.append(
                    Finding(
                        code="PYMC_FRECHET_POSTERIOR_INCONSISTENCY",
                        severity=Severity.ERROR,
                        message=(
                            f"Posterior event probabilities violate Frechet-Boole bounds: "
                            f"{reason_msg}"
                        ),
                        subject="posterior.p_ab",
                        remediation=(
                            "Parameterize joint probabilities on the 4-atom simplex (Dirichlet) "
                            "rather than independent marginal regressions."
                        ),
                    )
                )

    verdict = Verdict.FAIL if findings else Verdict.PASS
    return GateReport(
        gate_name=gate_name,
        domain=domain,
        verdict=verdict,
        summary=(
            f"PyMC InferenceData audit: divergence_rate={div_rate:.4f}, "
            f"min_ebfmi={min_chain_ebfmi:.3f}, findings={len(findings)}."
        ),
        metrics={
            "total_draws": total_draws,
            "divergence_count": div_count,
            "divergence_rate": round(div_rate, 6),
            "min_chain_ebfmi": round(min_chain_ebfmi, 6),
            "obs_noise_var_ratio": round(obs_noise_var_ratio, 6),
            "frechet_checked": frechet_checked,
        },
        findings=tuple(findings),
    )


def _eval_callable(fn: Callable[..., Any], sample: Any) -> NDArray[np.float64]:
    if isinstance(sample, tuple):
        return as_f64_array(fn(*sample))
    if isinstance(sample, dict):
        return as_f64_array(fn(**sample))
    return as_f64_array(fn(sample))


def audit_pytensor_rewrite(
    fn_before: Callable[..., Any],
    fn_after: Callable[..., Any],
    sample_inputs: Sequence[Any],
    *,
    rtol: float = 1.0e-6,
    atol: float = 1.0e-8,
) -> GateReport:
    """Verify numerical, NaN/Inf, shape, and signed-zero parity across a PyTensor graph rewrite."""
    gate_name = "adapters.pytensor_rewrite"
    domain = "precision"
    samples = list(sample_inputs)
    if not samples:
        finding = Finding(
            code="PYTENSOR_EMPTY_SAMPLES",
            severity=Severity.WARNING,
            message="No sample_inputs supplied to audit_pytensor_rewrite.",
            subject="sample_inputs",
            remediation="Pass representative edge-case and boundary tensor inputs.",
        )
        return GateReport(
            gate_name=gate_name,
            domain=domain,
            verdict=Verdict.INSUFFICIENT_POWER,
            summary="Cannot audit PyTensor rewrite on zero sample inputs.",
            findings=(finding,),
        )

    findings: list[Finding] = []
    max_abs_diff = 0.0
    max_rel_diff = 0.0
    mismatched_cases = 0

    for idx, sample in enumerate(samples):
        out_before = _eval_callable(fn_before, sample)
        out_after = _eval_callable(fn_after, sample)

        if out_before.shape != out_after.shape:
            mismatched_cases += 1
            findings.append(
                Finding(
                    code="PYTENSOR_REWRITE_SHAPE_MISMATCH",
                    severity=Severity.ERROR,
                    message=(
                        f"Sample {idx} shape changed after rewrite: "
                        f"{out_before.shape} vs {out_after.shape}."
                    ),
                    subject=f"sample_inputs[{idx}]",
                    remediation="Preserve broadcast and reduction dimensions in graph rewrite.",
                )
            )
            continue

        nan_parity = bool(np.array_equal(np.isnan(out_before), np.isnan(out_after)))
        inf_parity = bool(
            np.array_equal(np.isposinf(out_before), np.isposinf(out_after))
            and np.array_equal(np.isneginf(out_before), np.isneginf(out_after))
        )
        zero_mask = (out_before == 0.0) & (out_after == 0.0)
        signbit_parity = bool(
            np.array_equal(np.signbit(out_before[zero_mask]), np.signbit(out_after[zero_mask]))
        )

        finite_mask = np.isfinite(out_before) & np.isfinite(out_after)
        case_abs = 0.0
        case_rel = 0.0
        tol_exceeded = False
        if bool(np.any(finite_mask)):
            b_fin = out_before[finite_mask]
            a_fin = out_after[finite_mask]
            diffs = np.abs(a_fin - b_fin)
            case_abs = float(np.max(diffs))
            case_rel = float(np.max(diffs / np.maximum(np.abs(b_fin), 1.0e-15)))
            max_abs_diff = max(max_abs_diff, case_abs)
            max_rel_diff = max(max_rel_diff, case_rel)
            tol_exceeded = bool(np.any(diffs > (atol + rtol * np.abs(b_fin))))

        if not (nan_parity and inf_parity and signbit_parity) or tol_exceeded:
            mismatched_cases += 1
            findings.append(
                Finding(
                    code="PYTENSOR_REWRITE_DRIFT",
                    severity=Severity.ERROR,
                    message=(
                        f"Sample {idx} diverged across rewrite (max_abs={case_abs:.3e}, "
                        f"max_rel={case_rel:.3e}, nan_parity={nan_parity}, "
                        f"inf_parity={inf_parity}, signed_zero_parity={signbit_parity})."
                    ),
                    subject=f"sample_inputs[{idx}]",
                    measured=round(case_abs, 10),
                    threshold=atol,
                    remediation=(
                        "Guard algebraic rewrite against NaN absorption, cancellation, "
                        "or -0.0 sign loss."
                    ),
                )
            )

    verdict = Verdict.FAIL if findings else Verdict.PASS
    return GateReport(
        gate_name=gate_name,
        domain=domain,
        verdict=verdict,
        summary=(
            f"Audited {len(samples)} PyTensor rewrite input(s): "
            f"mismatches={mismatched_cases}, max_abs_diff={max_abs_diff:.2e}."
        ),
        metrics={
            "samples_evaluated": len(samples),
            "mismatched_cases": mismatched_cases,
            "max_abs_diff": round(max_abs_diff, 10),
            "max_rel_diff": round(max_rel_diff, 10),
        },
        findings=tuple(findings),
    )
