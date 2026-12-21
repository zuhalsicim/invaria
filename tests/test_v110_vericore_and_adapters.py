"""Tests for `_vericore_bridge` exact rational arithmetic and all `invaria.adapters`."""

from __future__ import annotations

import math
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from invaria._vericore_bridge import (
    check_frechet_consistency,
    detect_vericore_backend,
    exact_rational_ldlt,
)
from invaria.adapters import (
    audit_arc_replay,
    audit_bio_design_batch,
    audit_eval_pair,
    audit_inference_data,
    audit_lean_submission,
    audit_prover_witness,
    audit_pytensor_rewrite,
    audit_ringtest_eval,
    audit_rollout,
    audit_sae_forward_backward,
    audit_tesseract_pipeline,
    audit_world_rollout,
    certify_polynomial_lyapunov,
    compare_lm_eval_samples,
    compute_arc_frame_hash,
    log_to_trackio,
    make_finite_reward,
)
from invaria.core.models import Verdict

# ---------------------------------------------------------------------------
# 1. _vericore_bridge: exact rational Frechet-Boole, LDL^T SOS, and CLI bridge
# ---------------------------------------------------------------------------


def test_vericore_bridge_frechet_consistency_ldlt_sos_and_optional_cli_bridge(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Exact rational Frechet conjunction & witness 4-atom joint distribution summing to 1
    ok_fr = check_frechet_consistency(
        (Fraction(3, 5), Fraction(4, 5)),
        (Fraction(7, 10), Fraction(9, 10)),
        p_ab=(Fraction(2, 5), Fraction(3, 5)),
        simplex_intervals=[(0.2, 0.4), (0.3, 0.5), (0.2, 0.4)],
    )
    assert ok_fr.consistent is True
    assert ok_fr.frechet_conjunction_bounds == (Fraction(3, 10), Fraction(4, 5))
    assert ok_fr.witness_joint is not None
    assert sum(ok_fr.witness_joint) == Fraction(1, 1)
    assert all(atom >= 0 for atom in ok_fr.witness_joint)
    assert ok_fr.witness_simplex is not None
    assert sum(ok_fr.witness_simplex) == Fraction(1, 1)

    # Impossible conjunction P(A)=0.4, P(B)=0.5, P(A & B)=0.6 > min(0.4, 0.5)
    bad_fr = check_frechet_consistency(0.4, 0.5, p_ab=0.6)
    assert bad_fr.consistent is False
    assert len(bad_fr.violations) >= 1

    # Rank-deficient decimal PSD [[1.0, 0.2], [0.2, 0.04]] has exact Schur complement 0
    psd_rank1 = exact_rational_ldlt([[1.0, 0.2], [0.2, 0.04]], require_strict_pd=False)
    assert psd_rank1.is_psd is True
    assert psd_rank1.is_strict_pd is False
    assert psd_rank1.d_diag == (Fraction(1, 1), Fraction(0, 1))

    # Indefinite zero-diagonal [[0, 1], [1, 2]] extracts exact rational witness w^T Q w = -1 < 0
    indef_zero = exact_rational_ldlt([[0, 1], [1, 2]])
    assert indef_zero.is_psd is False
    assert indef_zero.violation_witness is not None
    assert indef_zero.violation_quadratic_value == Fraction(-1, 1)

    # Optional external INVARIA_VERICORE_BIN CLI bridge
    mock_cli = tmp_path / "mock_vericore_cli.py"
    mock_cli.write_text(
        (
            "import json, sys\n"
            "_ = sys.stdin.read()\n"
            "sys.stdout.write(json.dumps({\n"
            '  "ok": True,\n'
            '  "command": "ldlt",\n'
            '  "isPsd": True,\n'
            '  "isStrictPd": True,\n'
            '  "lFactor": [["1/1", "0/1"], ["1/2", "1/1"]],\n'
            '  "dDiag": ["2/1", "3/2"],\n'
            '  "violationWitness": None,\n'
            '  "violationQuadraticValue": None,\n'
            '  "reason": "",\n'
            "}))\n"
        ),
        encoding="utf-8",
        newline="\n",
    )
    monkeypatch.setenv("INVARIA_VERICORE_BIN", str(mock_cli))
    detected = detect_vericore_backend()
    assert detected["active_backend"] == "vericore_cli"
    bridged_ldlt = exact_rational_ldlt([[2, 1], [1, 2]], require_strict_pd=True)
    assert bridged_ldlt.is_strict_pd is True
    assert bridged_ldlt.d_diag == (Fraction(2, 1), Fraction(3, 2))
    assert bridged_ldlt.backend == "vericore_cli"


# ---------------------------------------------------------------------------
# 2. CPS SOS Lyapunov + Constructive Lean 4 Certificate Audited by Lean Paranoia
# ---------------------------------------------------------------------------


def test_cps_lyapunov_certificate_lean4_emission_and_counterexample_physdeck(
    tmp_path: Path,
) -> None:
    cert = certify_polynomial_lyapunov(
        [[2, 1], [1, 3]],
        [[4, 1], [1, 2]],
        system_name="ReactorCore",
        require_strict_v=True,
        require_strict_neg_vdot=True,
    )
    assert cert.verified is True
    assert cert.asymptotically_stable is True
    assert cert.report.verdict == Verdict.PASS

    lean_path = tmp_path / "ReactorCore.lean"
    lean_src = cert.emit_lean4(lean_path)
    assert lean_path.is_file()
    assert "theorem lyapunov_v_sos_nonneg" in lean_src
    assert "theorem lyapunov_neg_vdot_sos_nonneg" in lean_src

    # Verify the emitted Lean 4 certificate passes our own LeanParanoia scanner with 0 findings
    lean_audit = audit_lean_submission(lean_path)
    assert lean_audit.verdict == Verdict.PASS
    assert lean_audit.findings == ()

    # Unstable plant where -dV/dt has a negative Schur pivot -> counterexample witness in PhysDeck
    bad_cert = certify_polynomial_lyapunov(
        [[2, 0], [0, 2]],
        [[1, 3], [3, 2]],
        system_name="UnstablePlant",
    )
    assert bad_cert.verified is False
    assert bad_cert.report.verdict == Verdict.FAIL
    assert bad_cert.violation_witness is not None
    with pytest.raises(ValueError):
        bad_cert.emit_lean4()

    trace_path = tmp_path / "unstable_trace.json"
    bad_trace = bad_cert.to_physdeck_trace(trace_path)
    assert trace_path.is_file()
    assert bad_trace["schema"] == "physdeck.trace.v1"
    assert bad_trace["verdict"] == "FAIL"
    assert "violation_witness_exact" in bad_trace["metrics"]


# ---------------------------------------------------------------------------
# 3. Pasteur Labs Tesseract Pipeline Adapter
# ---------------------------------------------------------------------------


class _LinearConservativeStage:
    name = "conservative_diffusion"

    def __init__(self, mat: np.ndarray) -> None:
        self._a = np.asarray(mat, dtype=np.float64)

    def apply(self, x: np.ndarray) -> np.ndarray:
        return self._a @ np.asarray(x, dtype=np.float64)

    def jvp(self, _x: np.ndarray, v: np.ndarray) -> np.ndarray:
        return self._a @ np.asarray(v, dtype=np.float64)

    def vjp(self, _x: np.ndarray, u: np.ndarray) -> np.ndarray:
        return self._a.T @ np.asarray(u, dtype=np.float64)


class _BrokenCustomVjpStage:
    name = "broken_vjp_advection"

    def __init__(self, mat: np.ndarray) -> None:
        self._a = np.asarray(mat, dtype=np.float64)

    def apply(self, x: np.ndarray) -> np.ndarray:
        return self._a @ np.asarray(x, dtype=np.float64)

    def jacobian_vector_product(self, _x: np.ndarray, v: np.ndarray) -> np.ndarray:
        return self._a @ np.asarray(v, dtype=np.float64)

    def vector_jacobian_product(self, _x: np.ndarray, u: np.ndarray) -> np.ndarray:
        # Bug: missing transpose (.T omitted on non-symmetric matrix)
        return self._a @ np.asarray(u, dtype=np.float64)


class _C0KinkStage:
    name = "relu_flux_limiter"

    def apply(self, x: np.ndarray) -> np.ndarray:
        arr = np.asarray(x, dtype=np.float64)
        return np.where(arr >= 0.0, arr, 0.0)

    def jvp(self, x: np.ndarray, v: np.ndarray) -> np.ndarray:
        mask = (np.asarray(x, dtype=np.float64) >= 0.0).astype(np.float64)
        return mask * np.asarray(v, dtype=np.float64)

    def vjp(self, x: np.ndarray, u: np.ndarray) -> np.ndarray:
        mask = (np.asarray(x, dtype=np.float64) >= 0.0).astype(np.float64)
        return mask * np.asarray(u, dtype=np.float64)


class _FourArgTesseractDictStage:
    name = "official_4arg_tesseract"

    def apply(self, inputs: dict[str, Any]) -> dict[str, np.ndarray]:
        u = np.asarray(inputs["u"], dtype=np.float64)
        return {"out": 2.0 * u * u}

    def jacobian_vector_product(
        self,
        inputs: dict[str, Any],
        jvp_inputs: list[str],
        jvp_outputs: list[str],
        tangent_vector: dict[str, Any],
    ) -> dict[str, np.ndarray]:
        assert jvp_inputs == ["u"] and jvp_outputs == ["out"]
        u = np.asarray(inputs["u"], dtype=np.float64)
        du = np.asarray(tangent_vector["u"], dtype=np.float64)
        return {"out": 4.0 * u * du}

    def vector_jacobian_product(
        self,
        inputs: dict[str, Any],
        vjp_inputs: list[str],
        vjp_outputs: list[str],
        cotangent_vector: dict[str, Any],
    ) -> dict[str, np.ndarray]:
        assert vjp_inputs == ["u"] and vjp_outputs == ["out"]
        u = np.asarray(inputs["u"], dtype=np.float64)
        dout = np.asarray(cotangent_vector["out"], dtype=np.float64)
        return {"u": 4.0 * u * dout}


def test_tesseract_pipeline_adjoint_duality_kink_and_stage_localization() -> None:
    # Column-stochastic matrix preserves sum(x)
    m_good = np.array([[0.7, 0.2], [0.3, 0.8]], dtype=np.float64)
    s0 = _LinearConservativeStage(m_good)
    s1_bad = _BrokenCustomVjpStage(m_good)

    ok = audit_tesseract_pipeline(
        [s0],
        np.array([1.2, 0.8]),
        conservation_fn=lambda xin, yout: float(np.sum(yout) - np.sum(xin)),
    )
    assert ok.verdict == Verdict.PASS

    # Multi-stage fault localization pinpoints stage index 1 ('broken_vjp_advection')
    bad = audit_tesseract_pipeline([s0, s1_bad], np.array([1.2, 0.8]))
    assert bad.verdict == Verdict.FAIL
    assert bad.metrics["faulty_stage_index"] == 1
    assert bad.metrics["faulty_stage_name"] == "broken_vjp_advection"
    assert any(f.code == "TESSERACT_CUSTOM_ADJOINT_MISMATCH" for f in bad.findings)

    # C0 kink at x = 0 satisfies <JVP(v), u> == <v, VJP(u)> -> HOLD rather than false transpose FAIL
    kink = audit_tesseract_pipeline(_C0KinkStage(), np.array([0.0, 0.0]))
    assert kink.verdict == Verdict.HOLD
    assert any(f.code == "TESSERACT_C0_KINK_DETECTED" for f in kink.findings)

    # Official 4-argument dict-based Tesseract module signature
    dict_ok = audit_tesseract_pipeline(
        _FourArgTesseractDictStage(), {"u": np.array([0.5, -1.2, 2.0])}
    )
    assert dict_ok.verdict == Verdict.PASS


# ---------------------------------------------------------------------------
# 4. PyMC / ArviZ / CausalPy / PyTensor Adapter
# ---------------------------------------------------------------------------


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


# ---------------------------------------------------------------------------
# 5. Inspect AI EvalLog & LeanParanoia Scanner
# ---------------------------------------------------------------------------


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


# ---------------------------------------------------------------------------
# 6. EleutherAI, SASH FP Witness, Genesis, Astera, and Prime/ARC/Trackio Adapters
# ---------------------------------------------------------------------------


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


def test_sash_fp_witness_genesis_astera_and_verifiers() -> None:
    # 1. SASH fp_witness
    a_mat = np.array([[1.0, 2.0], [3.0, 4.0]])
    b_mat = np.array([[2.0, 0.0], [1.0, 2.0]])
    c_good = a_mat @ b_mat
    c_tampered = c_good.copy()
    c_tampered[0, 1] += 0.5

    ref = np.linspace(0.5, 4.0, 16)
    ok_w = audit_prover_witness(
        ref, ref + 1.0e-5, freivalds_samples=64, matmul_triple=(a_mat, b_mat, c_good)
    )
    assert ok_w.verdict == Verdict.PASS
    assert ok_w.metrics["freivalds_error_bound_exact"] == f"1/{1 << 64}"

    bad_w = audit_prover_witness(
        ref, ref + 0.5, freivalds_samples=64, matmul_triple=(a_mat, b_mat, c_tampered)
    )
    assert bad_w.verdict == Verdict.FAIL
    assert {"WITNESS_BF16_ULP_DRIFT", "WITNESS_FREIVALDS_REJECTED"} <= {
        f.code for f in bad_w.findings
    }

    low_k = audit_prover_witness(ref, ref, freivalds_samples=8, min_freivalds_samples=32)
    assert low_k.verdict == Verdict.INSUFFICIENT_POWER

    # 2. Genesis rollout
    energies_ok = np.array([1.0, 1.001, 1.0, 0.999, 1.0, 1.001, 1.0, 0.999])
    pos_ok = np.stack([np.zeros(8), np.zeros(8), np.linspace(0.5, 0.2, 8)], axis=-1)
    assert (
        audit_rollout(energies_ok, pos_ok, min_z=0.0, jvp_dot_u=1.25, v_dot_vjp=1.25).verdict
        == Verdict.PASS
    )

    pos_tunneled = pos_ok.copy()
    pos_tunneled[-1, 2] = -0.05
    bad_gen = audit_rollout(
        np.linspace(1.0, 1.08, 8),
        pos_tunneled,
        min_z=0.0,
        jvp_dot_u=1.25,
        v_dot_vjp=-0.90,
    )
    assert bad_gen.verdict == Verdict.FAIL
    assert {
        "GENESIS_MESH_TUNNELING_DETECTED",
        "GENESIS_CONTACT_ADJOINT_MISMATCH",
    } <= {f.code for f in bad_gen.findings}

    # 3. Astera adapters (Ringtest, WarpCraft world rollout, Polytope Bio batch)
    ring_ok = audit_ringtest_eval(
        [[1, 1, 1, 1]] * 8,
        wins=48,
        losses=14,
        ties=188,
        judge_tpr=0.92,
        judge_fpr=0.08,
    )
    assert ring_ok.verdict == Verdict.PASS

    world_ok = audit_world_rollout(
        energies_ok,
        pos_ok,
        min_z=0.0,
        conserved_quantities={"total_mass": np.ones(8)},
    )
    assert world_ok.verdict == Verdict.PASS

    l_ala = {
        "name": "ALA",
        "res_id": 1,
        "N": [-0.525, 1.363, 0.0],
        "CA": [0.0, 0.0, 0.0],
        "C": [1.526, 0.0, 0.0],
        "CB": [-0.513, -0.774, -1.205],
    }
    d_ala = dict(l_ala, CB=[-0.513, -0.774, 1.205])
    assert audit_bio_design_batch([[l_ala], [l_ala]]).verdict == Verdict.PASS
    bio_fail = audit_bio_design_batch([[l_ala], [d_ala]])
    assert bio_fail.verdict == Verdict.FAIL
    assert bio_fail.metrics["total_chiral_flips"] == 1

    # 4. Prime Intellect finite reward, ARC Prize replay chain, Hugging Face Trackio logger
    reward_fn = make_finite_reward(
        "precision.float32_stagnation",
        lambda item: item["params"],
        hold_reward=float("nan"),
    )
    r_pass = reward_fn({"params": {"base_offset": 0.0, "updates": [1e-4, 2e-4]}})
    r_fail = reward_fn({"params": {"base_offset": 288.15, "updates": [float("nan")]}})
    r_crash = reward_fn("not-a-dict-raises-type-error")
    assert r_pass == 1.0
    assert r_fail == 0.0
    assert r_crash == 0.0
    assert all(
        isinstance(r, float) and math.isfinite(r) and 0.0 <= r <= 1.0
        for r in (r_pass, r_fail, r_crash)
    )

    g0 = [[0, 1], [1, 0]]
    g1 = [[1, 1], [1, 0]]
    h0 = compute_arc_frame_hash("0" * 64, 0, "INIT", g0)
    h1 = compute_arc_frame_hash(h0, 1, "CLICK", g1)
    arc_ok = audit_arc_replay(
        [
            {"step": 0, "action": "INIT", "grid": g0, "prev_hash": "0" * 64, "frame_hash": h0},
            {"step": 1, "action": "CLICK", "grid": g1, "prev_hash": h0, "frame_hash": h1},
        ]
    )
    assert arc_ok.verdict == Verdict.PASS

    arc_bad = audit_arc_replay(
        [
            {"step": 1, "action": "CLICK", "grid": g1, "frame_hash": "tampered"},
        ]
    )
    assert arc_bad.verdict == Verdict.FAIL
    assert {"ARC_MISSING_FRAME_ZERO", "ARC_HASH_CHAIN_BROKEN"} <= {f.code for f in arc_bad.findings}

    logged_calls: list[tuple[dict[str, float | int], int]] = []

    class _MockTrackioRun:
        def log(self, metrics: dict[str, float | int], *, step: int = 0) -> None:
            logged_calls.append((metrics, step))

    logged = log_to_trackio(_MockTrackioRun(), 7, arc_ok)
    assert len(logged_calls) == 1
    assert logged_calls[0][1] == 7
    assert all(isinstance(v, (int, float)) and math.isfinite(float(v)) for v in logged.values())


def test_vericore_c_abi_ffi_cli_and_gpu_suballoc_adapter(monkeypatch: pytest.MonkeyPatch) -> None:
    from pathlib import Path

    from invaria._vericore_bridge import check_frechet_consistency, exact_rational_ldlt
    from invaria.adapters.vericore import audit_gpu_suballoc, run_vericore_pipeline

    # Pure-Python fallback mode
    monkeypatch.setenv("INVARIA_VERICORE_DISABLE", "1")
    py_wedge = exact_rational_ldlt([[1, 1], [1, "999999/1000000"]])
    assert py_wedge.backend == "python_fraction"
    assert py_wedge.is_psd is False
    assert py_wedge.violation_quadratic_value is not None
    assert py_wedge.violation_quadratic_value < 0

    py_frechet = check_frechet_consistency("17/20", "17/20", p_ab="4/5")
    assert py_frechet.backend == "python_fraction"
    assert py_frechet.consistent is True

    gpu_ok = audit_gpu_suballoc(enforce_page_guard=True)
    assert gpu_ok.verdict == Verdict.PASS
    assert "#trace=" in gpu_ok.to_physdeck_permalink()

    gpu_bad = audit_gpu_suballoc(enforce_page_guard=False)
    assert gpu_bad.verdict == Verdict.FAIL

    # When sibling VeriCore release artifacts exist locally, verify live C11 ctypes FFI + CLI parity
    monkeypatch.delenv("INVARIA_VERICORE_DISABLE", raising=False)
    vericore_rel = Path(__file__).resolve().parents[2] / "vericore" / "target" / "release"
    dll_candidates = [
        vericore_rel / name
        for name in ("vericore_wasm.dll", "libvericore_wasm.so", "libvericore_wasm.dylib")
        if (vericore_rel / name).is_file()
    ]
    cli_candidates = [
        vericore_rel / name
        for name in ("vericore.exe", "vericore")
        if (vericore_rel / name).is_file()
    ]

    if dll_candidates:
        monkeypatch.setenv("INVARIA_VERICORE_FFI", str(dll_candidates[0]))
        monkeypatch.delenv("INVARIA_VERICORE_BIN", raising=False)
        ffi_wedge = exact_rational_ldlt([[1, 1], [1, "999999/1000000"]])
        assert ffi_wedge.backend == "vericore_ffi"
        assert ffi_wedge.is_psd is False
        assert ffi_wedge.violation_quadratic_value == py_wedge.violation_quadratic_value

        ffi_frechet = check_frechet_consistency("17/20", "17/20", p_ab="4/5")
        assert ffi_frechet.backend == "vericore_ffi"
        assert ffi_frechet.frechet_conjunction_bounds == py_frechet.frechet_conjunction_bounds
        assert ffi_frechet.frechet_disjunction_bounds == py_frechet.frechet_disjunction_bounds

        pipe_rep = run_vericore_pipeline()
        assert pipe_rep.verdict == Verdict.PASS
        assert pipe_rep.metrics["stages_passed"] == 5
        assert pipe_rep.metrics["backend"] == "vericore_ffi"

    if cli_candidates:
        monkeypatch.delenv("INVARIA_VERICORE_FFI", raising=False)
        monkeypatch.setenv("INVARIA_VERICORE_BIN", str(cli_candidates[0]))
        cli_wedge = exact_rational_ldlt([[1, 1], [1, "999999/1000000"]])
        assert cli_wedge.backend == "vericore_cli"
        assert cli_wedge.is_psd is False
        assert cli_wedge.violation_quadratic_value == py_wedge.violation_quadratic_value

        cli_frechet = check_frechet_consistency("17/20", "17/20", p_ab="4/5")
        assert cli_frechet.backend == "vericore_cli"
        assert cli_frechet.frechet_conjunction_bounds == py_frechet.frechet_conjunction_bounds
