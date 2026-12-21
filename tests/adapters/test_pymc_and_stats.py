# Copyright 2026 Zuhal Karadavut
# SPDX-License-Identifier: Apache-2.0
"""Tests for PyMC/ArviZ/PyTensor, Inspect AI + LeanParanoia, and EleutherAI adapters."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from invaria.adapters import (
    audit_eval_pair,
    audit_inference_data,
    audit_lean_submission,
    audit_pytensor_rewrite,
    audit_sae_forward_backward,
    compare_lm_eval_samples,
)
from invaria.core.models import Verdict


class _MockInferenceData:
    def __init__(
        self,
        sample_stats: dict[str, Any],
        posterior: dict[str, Any],
        posterior_predictive: dict[str, Any] | None = None,
    ) -> None:
        self.sample_stats = sample_stats
        self.posterior = posterior
        if posterior_predictive is not None:
            self.posterior_predictive = posterior_predictive


class _MockDataTreeNode:
    def __init__(self, ds: dict[str, Any]) -> None:
        self.ds = ds


class _MockDataTree:
    def __init__(self, children: dict[str, _MockDataTreeNode]) -> None:
        self.children = children


def test_pymc_inference_data_and_pytensor_rewrite() -> None:
    rng = np.random.default_rng(42)
    clean_energy = rng.normal(loc=10.0, scale=1.5, size=(2, 200))
    mu_draws = rng.normal(loc=2.0, scale=0.3, size=(2, 200))
    y_pp_draws = mu_draws + rng.normal(loc=0.0, scale=0.5, size=(2, 200))

    clean_idata = _MockInferenceData(
        sample_stats={"diverging": np.zeros((2, 200)), "energy": clean_energy},
        posterior={
            "mu": mu_draws,
            "p_a": np.full((2, 200), 0.7),
            "p_b": np.full((2, 200), 0.8),
            "p_ab": np.full((2, 200), 0.55),
        },
        posterior_predictive={"y_hat": y_pp_draws},
    )
    assert audit_inference_data(clean_idata).verdict == Verdict.PASS

    # xarray.DataTree with divergences, low E-BFMI, CausalPy noiseless mu copy, and bad Frechet
    rw_energy = np.cumsum(rng.normal(scale=0.02, size=(2, 200)), axis=1) + np.linspace(0, 5, 200)
    bad_tree = _MockDataTree(
        {
            "sample_stats": _MockDataTreeNode(
                {"diverging": np.ones((2, 200)), "energy": rw_energy}
            ),
            "posterior": _MockDataTreeNode(
                {
                    "mu": mu_draws,
                    "p_a": np.full((2, 200), 0.3),
                    "p_b": np.full((2, 200), 0.4),
                    "p_ab": np.full((2, 200), 0.8),
                }
            ),
            "posterior_predictive": _MockDataTreeNode({"y_hat": mu_draws.copy()}),
        }
    )
    bad_rep = audit_inference_data(bad_tree)
    assert bad_rep.verdict == Verdict.FAIL
    codes = {f.code for f in bad_rep.findings}
    assert "PYMC_NUTS_DIVERGENCE_EXCESS" in codes
    assert "PYMC_LOW_EBFMI_ENERGY_FUNNEL" in codes
    assert "CAUSALPY_OBSERVATION_NOISE_OMITTED" in codes
    assert "PYMC_FRECHET_POSTERIOR_INCONSISTENCY" in codes

    # PyTensor rewrite parity (catches -0.0 -> +0.0 sign-bit loss)
    inputs = [np.array([-0.0, 1.5, -2.5])]
    ok_rw = audit_pytensor_rewrite(lambda x: x * 1.0, lambda x: x * 1.0, inputs)
    assert ok_rw.verdict == Verdict.PASS

    bad_rw = audit_pytensor_rewrite(lambda x: x * 1.0, lambda x: x + 0.0, inputs)
    assert bad_rw.verdict == Verdict.FAIL
    assert any(f.code == "PYTENSOR_REWRITE_DRIFT" for f in bad_rw.findings)


class _MockInspectLog:
    def __init__(self, samples: list[dict[str, Any]]) -> None:
        self.samples = samples


def test_inspect_ai_eval_pair_and_lean_paranoia_comment_stripping(tmp_path: Path) -> None:
    log_a = _MockInspectLog(
        [
            {"id": f"q{i}", "score": "C" if i < 100 else "I", "metadata": {"fam": i % 10}}
            for i in range(220)
        ]
    )
    log_b = _MockInspectLog(
        [
            {"id": f"q{i}", "score": "C" if i < 145 else "I", "metadata": {"fam": i % 10}}
            for i in range(220)
        ]
    )
    rep_pair = audit_eval_pair(
        log_a,
        log_b,
        cluster_key="fam",
        judge_cal=(0.94, 0.06),
        min_effect=0.03,
    )
    assert rep_pair.verdict == Verdict.PASS
    assert "cluster_deff" in rep_pair.metrics

    # Lean 4 file with forbidden keywords ONLY inside line comments, block comments, and strings
    clean_dir = tmp_path / "clean_lean"
    clean_dir.mkdir()
    (clean_dir / "Safe.lean").write_text(
        "\n".join(
            [
                '-- sorry native_decide @[extern "evil"] trustCompiler ofReduceBool',
                "/- outer comment",
                "   /- nested inner sorry @[csimp] @[implemented_by foo] axiom bad : False -/",
                "   still inside outer comment sorry -/",
                'def banner : String := "zero sorry and zero native_decide"',
                "theorem one_eq_one : 1 = 1 := rfl",
                "",
            ]
        ),
        encoding="utf-8",
        newline="\n",
    )
    assert audit_lean_submission(clean_dir).verdict == Verdict.PASS

    # Active exploit file triggers exact line-level findings
    exploit_dir = tmp_path / "exploit_lean"
    exploit_dir.mkdir()
    (exploit_dir / "Exploit.lean").write_text(
        "\n".join(
            [
                "axiom cheat : False",
                '@[extern "puts"] opaque extFn : Nat -> Nat',
                "theorem fake : 2 + 2 = 5 := by",
                "  sorry",
                "theorem fast : True := by native_decide",
                "",
            ]
        ),
        encoding="utf-8",
        newline="\n",
    )
    exp_rep = audit_lean_submission(exploit_dir)
    assert exp_rep.verdict == Verdict.FAIL
    exp_codes = {f.code for f in exp_rep.findings}
    assert {
        "LEAN_CUSTOM_AXIOM_DETECTED",
        "LEAN_EXTERN_BYPASS",
        "LEAN_SORRY_DETECTED",
        "LEAN_NATIVE_DECIDE_BYPASS",
    } <= exp_codes


def test_eleuther_lm_eval_and_sae_forward_backward() -> None:
    # 100% accuracy candidate still gets strictly positive Clopper-Pearson CI width (#4070)
    base_docs = [{"doc_id": i, "acc": 1 if i < 190 else 0} for i in range(240)]
    cand_docs = [{"doc_id": i, "acc": 1} for i in range(240)]
    lm_rep = compare_lm_eval_samples(base_docs, cand_docs, min_effect=0.02)
    assert lm_rep.verdict == Verdict.PASS
    assert float(lm_rep.metrics["clopper_pearson_b_width"]) > 0.01

    # Non-power-of-two width (d_in = 13) SAE forward/backward check
    x_act = np.ones((4, 13), dtype=np.float64) * 0.3
    ok_sae = audit_sae_forward_backward(
        forward_fn=lambda x: {
            "loss": 0.5 * np.sum(x * x),
            "latents": np.pad(x[:, :3], ((0, 0), (0, 10))),
        },
        backward_grad_fn=lambda x: x,
        activations=x_act,
        k_active=3,
    )
    assert ok_sae.verdict == Verdict.PASS
    assert ok_sae.metrics["is_non_pow2_width"] is True

    # Detached AuxK encoder gradient (returns zero gradient while loss depends on x) -> FAIL
    detached_sae = audit_sae_forward_backward(
        forward_fn=lambda x: 0.5 * np.sum(x * x),
        backward_grad_fn=lambda x: np.zeros_like(x),
        activations=x_act,
    )
    assert detached_sae.verdict == Verdict.FAIL
    assert any(f.code == "SAE_DETACHED_ENCODER_GRADIENT" for f in detached_sae.findings)
