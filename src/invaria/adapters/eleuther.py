# Copyright 2026 Zuhal Karadavut
# SPDX-License-Identifier: Apache-2.0
"""EleutherAI lm-eval paired Clopper-Pearson/Tango comparison and SAE AuxK gradient audit."""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from invaria.core.array_io import as_f64_array
from invaria.core.models import Finding, GateReport, Severity, Verdict
from invaria.packs.stats_eval import clopper_pearson_ci, gate_paired_release


def _extract_lm_eval_scores(samples: Any) -> list[tuple[str, float]]:
    if (
        isinstance(samples, Sequence)
        and not isinstance(samples, (str, bytes))
        and samples
        and isinstance(samples[0], Mapping)
    ):
        parsed: list[tuple[str, float]] = []
        for idx, rec in enumerate(samples):
            doc_id = str(rec.get("doc_id", rec.get("id", idx)))
            val_raw: Any = 0.0
            for key in ("acc", "exact_match", "pass_at_1", "score", "correct"):
                if key in rec:
                    val_raw = rec[key]
                    break
            val = 1.0 if val_raw is True else (0.0 if val_raw is False else float(val_raw))
            parsed.append((doc_id, val))
        return parsed

    arr = as_f64_array(samples)
    if arr.ndim != 1:
        raise ValueError(
            f"Expected 1D sample score vector or list of sample dicts, got {arr.shape}."
        )
    return [(str(idx), float(val)) for idx, val in enumerate(arr)]


def compare_lm_eval_samples(
    samples_a: Any,
    samples_b: Any,
    *,
    min_effect: float = 0.02,
    alpha: float = 0.05,
    target_power: float = 0.80,
) -> GateReport:
    """Compare paired lm-eval per-item scores with exact Clopper-Pearson and Tango CIs."""
    gate_name = "adapters.eleuther_lm_eval_pair"
    domain = "stats_eval"

    list_a = _extract_lm_eval_scores(samples_a)
    list_b = _extract_lm_eval_scores(samples_b)
    map_a = dict(list_a)
    map_b = dict(list_b)
    shared = [doc_id for doc_id, _ in list_a if doc_id in map_b]

    if not shared or len(map_a) != len(map_b) or len(shared) != len(map_a):
        finding = Finding(
            code="LM_EVAL_SAMPLE_MISMATCH",
            severity=Severity.ERROR,
            message=(
                f"Mismatched or empty lm-eval sample sets: len(a)={len(list_a)}, "
                f"len(b)={len(list_b)}, shared={len(shared)}."
            ),
            subject="doc_id",
            remediation=(
                "Run lm-evaluation-harness with `--log_samples` over identical document IDs."
            ),
        )
        return GateReport(
            gate_name=gate_name,
            domain=domain,
            verdict=Verdict.FAIL,
            summary="Mismatched or empty lm-eval sample logs.",
            findings=(finding,),
        )

    n_total = len(shared)
    wins = 0
    losses = 0
    ties = 0
    k_a = 0
    k_b = 0
    scores_a: list[float] = []
    scores_b: list[float] = []

    for doc_id in shared:
        sa = map_a[doc_id]
        sb = map_b[doc_id]
        scores_a.append(sa)
        scores_b.append(sb)
        if sa >= 0.5:
            k_a += 1
        if sb >= 0.5:
            k_b += 1
        if sb > sa + 1.0e-9:
            wins += 1
        elif sb < sa - 1.0e-9:
            losses += 1
        else:
            ties += 1

    # Exact Clopper-Pearson intervals prevent stderr = 0.0 collapse at 0% and 100% (#4070)
    cp_a_low, cp_a_high = clopper_pearson_ci(k_a, n_total, alpha=alpha)
    cp_b_low, cp_b_high = clopper_pearson_ci(k_b, n_total, alpha=alpha)

    arr_a = np.asarray(scores_a, dtype=np.float64)
    arr_b = np.asarray(scores_b, dtype=np.float64)
    naive_unpaired_se = float(
        math.sqrt((np.var(arr_a, ddof=1) + np.var(arr_b, ddof=1)) / n_total) if n_total > 1 else 0.0
    )
    paired_se = float(math.sqrt(np.var(arr_b - arr_a, ddof=1) / n_total) if n_total > 1 else 0.0)

    base_rep = gate_paired_release(
        {
            "wins": wins,
            "losses": losses,
            "ties": ties,
            "min_effect": min_effect,
            "alpha": alpha,
            "target_power": target_power,
        },
        Path.cwd(),
    )

    metrics = dict(base_rep.metrics)
    metrics.update(
        {
            "acc_a": round(k_a / n_total, 6),
            "acc_b": round(k_b / n_total, 6),
            "clopper_pearson_a_low": round(cp_a_low, 6),
            "clopper_pearson_a_high": round(cp_a_high, 6),
            "clopper_pearson_b_low": round(cp_b_low, 6),
            "clopper_pearson_b_high": round(cp_b_high, 6),
            "clopper_pearson_b_width": round(cp_b_high - cp_b_low, 6),
            "naive_unpaired_se": round(naive_unpaired_se, 8),
            "paired_diff_se": round(paired_se, 8),
        }
    )

    return GateReport(
        gate_name=gate_name,
        domain=domain,
        verdict=base_rep.verdict,
        summary=(
            f"lm-eval paired audit (N={n_total}): acc_a={k_a / n_total:.3f}, "
            f"acc_b={k_b / n_total:.3f} (CP=[{cp_b_low:.3f}, {cp_b_high:.3f}]), "
            f"Tango CI=[{metrics['ci_low']}, {metrics['ci_high']}]."
        ),
        metrics=metrics,
        findings=base_rep.findings,
    )


def _extract_sae_scalar_loss_and_latents(
    out: Any,
    x: NDArray[np.float64],
) -> tuple[float, NDArray[np.float64] | None]:
    if isinstance(out, Mapping):
        latents = (
            as_f64_array(out["latents"])
            if "latents" in out and out["latents"] is not None
            else None
        )
        if "loss" in out:
            loss_arr = as_f64_array(out["loss"])
            base_loss = float(np.sum(loss_arr))
            aux_loss = float(np.sum(as_f64_array(out["auxk_loss"]))) if "auxk_loss" in out else 0.0
            return base_loss + aux_loss, latents
        if "reconstruction" in out:
            recon = as_f64_array(out["reconstruction"])
            mse = float(np.mean((recon - x) ** 2))
            aux = float(np.sum(as_f64_array(out["auxk_loss"]))) if "auxk_loss" in out else 0.0
            return mse + aux, latents
    if isinstance(out, tuple) and len(out) >= 2:
        first = as_f64_array(out[0])
        latents = as_f64_array(out[1])
        scalar = float(np.sum(first)) if first.size == 1 else float(np.mean((first - x) ** 2))
        return scalar, latents

    arr = as_f64_array(out)
    if arr.size == 1:
        return float(arr.reshape(-1)[0]), None
    if arr.shape == x.shape:
        return float(np.mean((arr - x) ** 2)), None
    return float(np.sum(arr)), None


def audit_sae_forward_backward(
    forward_fn: Callable[[NDArray[np.float64]], Any],
    backward_grad_fn: Callable[[NDArray[np.float64]], Any],
    activations: Any,
    *,
    k_active: int | None = None,
    fd_eps: float = 1.0e-4,
    rtol: float = 1.0e-2,
) -> GateReport:
    """Audit TopK/AuxK Sparse Autoencoder forward masks (non-pow2 widths) and encoder gradients."""
    gate_name = "adapters.eleuther_sae_kernel"
    domain = "precision"

    x = as_f64_array(activations)
    if x.ndim != 2 or x.size == 0 or not np.all(np.isfinite(x)):
        finding = Finding(
            code="SAE_INVALID_ACTIVATIONS",
            severity=Severity.ERROR,
            message=(
                f"SAE activations must be a finite non-empty 2D (batch, d_in) array, got {x.shape}."
            ),
            subject="activations",
            remediation="Supply a finite 2D activation batch.",
        )
        return GateReport(
            gate_name=gate_name,
            domain=domain,
            verdict=Verdict.FAIL,
            summary="Invalid activation batch for SAE forward/backward audit.",
            findings=(finding,),
        )

    findings: list[Finding] = []
    loss_center, latents = _extract_sae_scalar_loss_and_latents(forward_fn(x), x)
    grad = as_f64_array(backward_grad_fn(x))

    if not math.isfinite(loss_center) or grad.shape != x.shape or not np.all(np.isfinite(grad)):
        findings.append(
            Finding(
                code="SAE_NONFINITE_OR_MASK_OVERFLOW",
                severity=Severity.ERROR,
                message=(
                    f"SAE forward loss ({loss_center!r}) or backward gradient (shape={grad.shape} "
                    f"vs {x.shape}) is non-finite or shape-corrupted (check non-pow2 tile masks)."
                ),
                subject="sae_kernel",
                remediation=(
                    "Mask out-of-bounds feature indices when num_latents is not a power of two."
                ),
            )
        )
        return GateReport(
            gate_name=gate_name,
            domain=domain,
            verdict=Verdict.FAIL,
            summary="Non-finite or shape-mismatched SAE output or gradient.",
            metrics={"batch_size": int(x.shape[0]), "d_in": int(x.shape[1])},
            findings=tuple(findings),
        )

    if latents is not None:
        if not np.all(np.isfinite(latents)):
            findings.append(
                Finding(
                    code="SAE_NONFINITE_OR_MASK_OVERFLOW",
                    severity=Severity.ERROR,
                    message="SAE sparse latents contain NaN or Inf values.",
                    subject="latents",
                    remediation=(
                        "Mask padded Triton/CUDA block lanes to -inf before TopK selection."
                    ),
                )
            )
        elif k_active is not None and latents.ndim == 2:
            active_per_row = np.sum(np.abs(latents) > 0.0, axis=1)
            max_row_active = int(np.max(active_per_row))
            if max_row_active > k_active:
                findings.append(
                    Finding(
                        code="SAE_TOPK_MASK_LEAK",
                        severity=Severity.ERROR,
                        message=(
                            f"SAE row activated {max_row_active} features > k_active={k_active} "
                            f"(non-pow2 mask boundary leak)."
                        ),
                        subject="latents",
                        measured=max_row_active,
                        threshold=k_active,
                        remediation=(
                            "Guard column predicates `col < num_latents` in TopK mask kernel."
                        ),
                    )
                )

    grad_norm = float(np.linalg.norm(grad))
    rng = np.random.default_rng(0)
    probe_raw = rng.standard_normal(x.shape).astype(np.float64)
    probe = probe_raw / max(float(np.linalg.norm(probe_raw)), 1.0e-12)

    loss_plus, _ = _extract_sae_scalar_loss_and_latents(
        forward_fn(x + fd_eps * probe), x + fd_eps * probe
    )
    loss_minus, _ = _extract_sae_scalar_loss_and_latents(
        forward_fn(x - fd_eps * probe), x - fd_eps * probe
    )
    fd_dir = (loss_plus - loss_minus) / (2.0 * fd_eps)
    analytic_dir = float(np.sum(grad * probe))

    if grad_norm <= 1.0e-14 and abs(fd_dir) > 1.0e-8:
        findings.append(
            Finding(
                code="SAE_DETACHED_ENCODER_GRADIENT",
                severity=Severity.ERROR,
                message=(
                    f"Backward encoder gradient norm is zero (||grad||_2={grad_norm:.2e}) while "
                    f"directional loss sensitivity is {fd_dir:.4e} (detached AuxK pre-activations)."
                ),
                subject="backward_grad_fn",
                measured=round(grad_norm, 12),
                threshold="> 0",
                remediation=(
                    "Keep encoder pre-activations attached to the autograd graph when computing "
                    "AuxK dead-latent auxiliary loss."
                ),
            )
        )
    else:
        denom = max(abs(analytic_dir), abs(fd_dir), 1.0e-10)
        rel_grad_err = abs(analytic_dir - fd_dir) / denom
        if rel_grad_err > rtol and abs(analytic_dir - fd_dir) > 1.0e-6:
            findings.append(
                Finding(
                    code="SAE_ENCODER_GRADIENT_DRIFT",
                    severity=Severity.ERROR,
                    message=(
                        f"SAE encoder directional gradient {analytic_dir:.6e} disagrees with "
                        f"central finite difference {fd_dir:.6e} "
                        f"(rel_err={rel_grad_err:.3e} > {rtol:.3e})."
                    ),
                    subject="backward_grad_fn",
                    measured=round(rel_grad_err, 8),
                    threshold=rtol,
                    remediation=(
                        "Include AuxK and decoder transpose contributions in backward pass."
                    ),
                )
            )

    denom_final = max(abs(analytic_dir), abs(fd_dir), 1.0e-10)
    rel_err_metric = abs(analytic_dir - fd_dir) / denom_final
    verdict = Verdict.FAIL if findings else Verdict.PASS
    return GateReport(
        gate_name=gate_name,
        domain=domain,
        verdict=verdict,
        summary=(
            f"SAE kernel audit (shape={x.shape}): grad_norm={grad_norm:.3e}, "
            f"directional_rel_err={rel_err_metric:.3e}."
        ),
        metrics={
            "batch_size": int(x.shape[0]),
            "d_in": int(x.shape[1]),
            "is_non_pow2_width": (int(x.shape[1]) & (int(x.shape[1]) - 1)) != 0,
            "grad_l2_norm": round(grad_norm, 10),
            "analytic_directional_grad": round(analytic_dir, 10),
            "fd_directional_grad": round(fd_dir, 10),
            "directional_rel_error": round(rel_err_metric, 10),
        },
        findings=tuple(findings),
    )
