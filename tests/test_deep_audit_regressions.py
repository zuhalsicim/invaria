"""Deep mathematical, numerical, biomolecular, statistical, security, and web audit regressions."""

from __future__ import annotations

import importlib.util
import json
import math
import sqlite3
import time
import tomllib
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from fastapi.testclient import TestClient

import invaria
from invaria.api.app import create_app
from invaria.core.catalog import GATE_CATALOG, get_catalog_entry
from invaria.core.models import INVARIA_VERSION, GateReport, SuiteReport, Verdict
from invaria.core.runner import run_single_gate
from invaria.packs import physics_sim, precision, stats_eval
from invaria.storage.ledger import GENESIS_HASH, SqliteAuditLedger

REPO_ROOT = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------------------
# 1. Pack 1 (precision.py): float32 rounding, ULP sign, zero-mean & NaN/Inf
# ---------------------------------------------------------------------------


def test_pack1_float32_ulp_sign_zero_mean_signed_zero_and_overflow_guards(
    tmp_path: Path,
) -> None:
    # Negative baseline must still report a strictly positive ULP magnitude.
    neg_base = precision.check_float32_stagnation(
        {"base_offset": -288.15, "updates": [5.0e-3] * 16},
        tmp_path,
    )
    assert neg_base.verdict == Verdict.PASS
    assert float(neg_base.metrics["ulp_at_base"]) == pytest.approx(3.0517578125e-5)

    # Zero-mean cancelling updates at base_offset=0.0 must not explode due to 1e-20 fp64 roundoff.
    zero_mean = precision.check_float32_stagnation(
        {"base_offset": 0.0, "updates": [1.0e-4, 2.0e-4, -3.0e-4]},
        tmp_path,
    )
    assert zero_mean.verdict == Verdict.PASS
    assert float(zero_mean.metrics["fp32_rel_error"]) < 1.0e-6

    # Signed zeros (-0.0 and +0.0) in updates are not miscounted as dropped nonzero steps.
    signed_zeros = precision.check_float32_stagnation(
        {"base_offset": -0.0, "updates": [-0.0, 0.0, 1.0e-4, -0.0]},
        tmp_path,
    )
    assert signed_zeros.verdict == Verdict.PASS
    assert signed_zeros.metrics["nonzero_steps"] == 1
    assert signed_zeros.metrics["dropped_steps"] == 0
    assert float(signed_zeros.metrics["ulp_at_base"]) > 0.0

    # NaN, Inf, and float32-overflowing float64 inputs (1e308) must FAIL with finite metrics.
    for bad_params in (
        {"base_offset": 288.15, "updates": [float("nan"), 1.0e-5]},
        {"base_offset": float("inf"), "updates": [1.0e-5]},
        {"base_offset": 1.0e308, "updates": [1.0e308, 1.0e308]},
    ):
        rep = precision.check_float32_stagnation(bad_params, tmp_path)
        assert rep.verdict == Verdict.FAIL
        assert all(math.isfinite(v) for v in rep.metrics.values() if isinstance(v, (int, float)))

    # Krylov CG float32 inner-product overflow (x0 = 1e20 -> r^T r = 1e40 > fp32 max) must FAIL.
    krylov_overflow = precision.check_krylov_defect(
        {"matrix_diag": [4.0] * 8, "rhs": [1.0] * 8, "base_background": 1.0e20},
        tmp_path,
    )
    assert krylov_overflow.verdict == Verdict.FAIL
    assert all(
        math.isfinite(v) for v in krylov_overflow.metrics.values() if isinstance(v, (int, float))
    )

    # Quantization collapse rejects NaN and 1D/ragged contact maps cleanly.
    quant_nan = precision.check_quantization_collapse(
        {"fp32_outputs": [0.1, float("nan")], "quant_outputs": [0.1, 0.2]},
        tmp_path,
    )
    assert quant_nan.verdict == Verdict.FAIL

    quant_1d_contacts = precision.check_quantization_collapse(
        {
            "fp32_outputs": [0.1, 0.2, 0.3],
            "quant_outputs": [0.1, 0.2, 0.3],
            "fp32_contacts": [1, 0, 1],
            "quant_contacts": [1, 0, 1],
        },
        tmp_path,
    )
    assert quant_1d_contacts.verdict == Verdict.FAIL
    assert any(f.code == "QUANT_CONTACT_SHAPE_MISMATCH" for f in quant_1d_contacts.findings)


# ---------------------------------------------------------------------------
# 2. Pack 2 (physics_sim.py): conservation, Gershgorin vs eigenvalues, RK4/Verlet, PDE order
# ---------------------------------------------------------------------------


def test_pack2_gershgorin_bound_hamiltonian_drift_pde_order_and_nan_guards(
    tmp_path: Path,
) -> None:
    # Verify nodal Gershgorin bound strictly upper-bounds true max eigenvalue of M^{-1} K.
    masses = np.array([1.2, 35.0, 42.0, 28.0, 50.0], dtype=np.float64)
    edges = [(0, 1, 8.0e5), (0, 2, 9.5e5), (0, 3, 7.0e5), (0, 4, 6.5e5), (1, 2, 3.0e5)]
    n_nodes = len(masses)
    k_mat = np.zeros((n_nodes, n_nodes), dtype=np.float64)
    for i, j, k_val in edges:
        k_mat[i, i] += k_val
        k_mat[j, j] += k_val
        k_mat[i, j] -= k_val
        k_mat[j, i] -= k_val
    dyn_mat = np.diag(1.0 / masses) @ k_mat
    true_omega_max = math.sqrt(float(np.max(np.linalg.eigvals(dyn_mat).real)))

    dt_s = 0.0005
    nodes = [{"id": f"n{idx}", "mass_kg": float(m)} for idx, m in enumerate(masses)]
    beams = [{"n1": f"n{i}", "n2": f"n{j}", "spring": k_val, "damp": 0.0} for i, j, k_val in edges]
    jbeam_rep = physics_sim.check_jbeam_2000hz_stability(
        {"nodes": nodes, "beams": beams, "dt_s": dt_s},
        tmp_path,
    )
    gershgorin_omega = float(jbeam_rep.metrics["max_gershgorin_omega_dt"]) / dt_s
    assert gershgorin_omega >= true_omega_max - 1.0e-9

    # Symplectic velocity-Verlet preserves bounded shadow Hamiltonian while RK4 drifts secularly.
    drift_short = physics_sim.compare_hamiltonian_integrator_drift(omega=2.0, dt_s=0.15, steps=100)
    drift_long = physics_sim.compare_hamiltonian_integrator_drift(
        omega=2.0, dt_s=0.15, steps=20_000
    )
    assert drift_long["verlet_max_rel_drift"] < 0.03
    assert drift_long["verlet_max_rel_drift"] == pytest.approx(
        drift_short["verlet_max_rel_drift"], rel=0.05
    )
    assert drift_long["rk4_final_rel_drift"] > 5.0 * drift_long["verlet_max_rel_drift"]

    # PDE grid-refinement order p = log(e1/e2) / log(h1/h2) and edge cases.
    assert physics_sim.compute_grid_refinement_order(0.04, 0.01, 0.2, 0.1) == pytest.approx(2.0)
    assert physics_sim.compute_grid_refinement_order(0.0, 0.0, 0.2, 0.1) == 0.0
    assert math.isinf(physics_sim.compute_grid_refinement_order(0.04, 0.0, 0.2, 0.1))
    for bad_args in (
        (0.04, -0.01, 0.2, 0.1),
        (0.04, 0.01, 0.2, 0.2),
        (0.04, 0.01, 0.0, 0.1),
        (float("nan"), 0.01, 0.2, 0.1),
    ):
        with pytest.raises(ValueError):
            physics_sim.compute_grid_refinement_order(*bad_args)

    # NaN guards and non-monotonic cycle_indices rejection.
    assert (
        physics_sim.check_thermal_conservation(
            {"temperatures": [float("nan"), 310.0], "source_watts": [10.0, 10.0]},
            tmp_path,
        ).verdict
        == Verdict.FAIL
    )
    assert (
        physics_sim.check_jbeam_2000hz_stability(
            {
                "nodes": [{"id": "a", "mass_kg": 10.0}, {"id": "b", "mass_kg": 10.0}],
                "beams": [{"n1": "a", "n2": "b", "spring": float("nan"), "damp": 0.0}],
            },
            tmp_path,
        ).verdict
        == Verdict.FAIL
    )
    rev_deg = physics_sim.check_degradation_window_drift(
        {
            "cycle_indices": [30.0, 20.0, 10.0, 0.0],
            "capacities": [1.80, 1.85, 1.90, 1.95],
        },
        tmp_path,
    )
    assert rev_deg.verdict == Verdict.FAIL
    assert any(f.code == "DEGRADATION_NONMONOTONIC_CYCLES" for f in rev_deg.findings)


# ---------------------------------------------------------------------------
# 3. Pack 3 (bio_imaging.py): Real PDB L-alanine vs D-alanine chirality & clashes
# ---------------------------------------------------------------------------


def _pairwise_distances_4x4(res: dict[str, Any]) -> np.ndarray:
    coords = np.asarray([res["N"], res["CA"], res["C"], res["CB"]], dtype=np.float64)
    diff = coords[:, None, :] - coords[None, :, :]
    return np.linalg.norm(diff, axis=-1)


def test_pack3_real_pdb_l_alanine_vs_mirror_d_alanine_chirality_and_steric_clashes() -> None:
    pdb_l_ala = {
        "name": "ALA",
        "res_id": 1,
        "N": [-0.525, 1.363, 0.000],
        "CA": [0.000, 0.000, 0.000],
        "C": [1.526, 0.000, 0.000],
        "CB": [-0.513, -0.774, -1.205],
    }
    pdb_d_ala = {
        "name": "ALA",
        "res_id": 1,
        "N": [-0.525, 1.363, 0.000],
        "CA": [0.000, 0.000, 0.000],
        "C": [1.526, 0.000, 0.000],
        "CB": [-0.513, -0.774, 1.205],
    }

    # Verify exact 4x4 distance-matrix equality (proving distance matrices cannot see chirality).
    np.testing.assert_allclose(
        _pairwise_distances_4x4(pdb_l_ala), _pairwise_distances_4x4(pdb_d_ala)
    )

    l_rep = run_single_gate("bio.structure_stereochemistry", {"residues": [pdb_l_ala]})
    assert l_rep.verdict == Verdict.PASS
    assert float(l_rep.metrics["min_chiral_det_a3"]) == pytest.approx(2.506325, rel=1e-5)

    d_rep = run_single_gate("bio.structure_stereochemistry", {"residues": [pdb_d_ala]})
    assert d_rep.verdict == Verdict.FAIL
    assert [f.code for f in d_rep.findings] == ["D_AMINO_ACID_CHIRAL_FLIP"]
    assert float(d_rep.metrics["min_chiral_det_a3"]) == pytest.approx(-2.506325, rel=1e-5)

    # Verify catalog passing_example and failing_example residues are exact mirror enantiomers.
    cat_entry = GATE_CATALOG["bio.structure_stereochemistry"]
    cat_pass_res = cat_entry.passing_example["residues"][0]
    cat_fail_res = cat_entry.failing_example["residues"][0]
    np.testing.assert_allclose(
        _pairwise_distances_4x4(cat_pass_res),
        _pairwise_distances_4x4(cat_fail_res),
    )

    # Verify CA-CB bond length violation and non-bonded heavy-atom steric clash detection.
    stretched_cb = dict(pdb_l_ala, CB=[-5.13, -7.74, -12.05])
    cb_rep = run_single_gate("bio.structure_stereochemistry", {"residues": [stretched_cb]})
    assert cb_rep.verdict == Verdict.FAIL
    assert any(f.code == "ABNORMAL_BACKBONE_BOND" and "CA-CB" in f.subject for f in cb_rep.findings)

    collapsed_gly = {
        "name": "GLY",
        "res_id": 1,
        "N": [1.46, 0.0, 0.0],
        "CA": [0.0, 0.0, 0.0],
        "C": [1.46, 0.0, 0.0],
    }
    clash_rep = run_single_gate("bio.structure_stereochemistry", {"residues": [collapsed_gly]})
    assert clash_rep.verdict == Verdict.FAIL
    assert any(f.code == "STERIC_CLASH_DETECTED" for f in clash_rep.findings)


# ---------------------------------------------------------------------------
# 4. Pack 4 (stats_eval.py): Brute-force Clopper-Pearson, Sign Test, Kish DEFF, Holm
# ---------------------------------------------------------------------------


def _brute_binomial_upper_tail(k: int, n: int, p: float) -> float:
    if k <= 0:
        return 1.0
    if k > n or p <= 0.0:
        return 0.0
    if p >= 1.0:
        return 1.0
    return float(
        math.fsum(math.comb(n, i) * (p**i) * ((1.0 - p) ** (n - i)) for i in range(k, n + 1))
    )


def test_pack4_clopper_pearson_and_sign_test_differential_against_exact_comb() -> None:
    alphas = [0.01, 0.05, 0.10]
    ns = [0, 1, 2, 5, 10, 20, 100, 1000]

    for alpha in alphas:
        assert stats_eval.clopper_pearson_ci(0, 0, alpha=alpha) == (0.0, 1.0)

    # All ties (d = 0) in paired sign test and paired release gate
    assert stats_eval.exact_sign_test_pvalues(0, 0) == (1.0, 1.0)
    ties_only = run_single_gate(
        "stats.paired_release_gate",
        {"wins": 0, "losses": 0, "ties": 25, "min_effect": 0.05, "alpha": 0.05},
    )
    assert ties_only.verdict in (Verdict.INSUFFICIENT_POWER, Verdict.HOLD)
    assert ties_only.metrics["cond_win_ci_low"] == 0.0
    assert ties_only.metrics["cond_win_ci_high"] == 1.0

    for n in ns:
        if n == 0:
            continue
        candidate_ks = sorted({0, 1, n // 2, n - 1, n})
        for alpha in alphas:
            half_alpha = 0.5 * alpha
            for k in candidate_ks:
                lo, hi = stats_eval.clopper_pearson_ci(k, n, alpha=alpha)
                assert 0.0 <= lo <= (k / n) + 1e-12
                assert (k / n) - 1e-12 <= hi <= 1.0
                if k == 0:
                    assert lo == 0.0
                else:
                    # Exact defining root equation: P(X >= k | n, lo) == alpha / 2
                    tail_lo = stats_eval._binomial_upper_tail(k, n, lo)
                    assert tail_lo == pytest.approx(half_alpha, rel=1e-11, abs=1e-14)
                    if n <= 100:
                        assert _brute_binomial_upper_tail(k, n, lo) == pytest.approx(
                            half_alpha, rel=1e-11, abs=1e-14
                        )
                if k == n:
                    assert hi == 1.0
                else:
                    # Exact defining root equation: P(X <= k | n, hi) == alpha / 2
                    lower_tail_hi = 1.0 - stats_eval._binomial_upper_tail(k + 1, n, hi)
                    assert lower_tail_hi == pytest.approx(half_alpha, rel=1e-11, abs=1e-14)
                    if n <= 100:
                        brute_le = 1.0 - _brute_binomial_upper_tail(k + 1, n, hi)
                        assert brute_le == pytest.approx(half_alpha, rel=1e-11, abs=1e-14)

                # Exact reflection symmetry: CI(n - k, n) == (1 - hi, 1 - lo)
                lo_sym, hi_sym = stats_eval.clopper_pearson_ci(n - k, n, alpha=alpha)
                assert lo_sym == pytest.approx(1.0 - hi, abs=1e-14)
                assert hi_sym == pytest.approx(1.0 - lo, abs=1e-14)

                # Differential sign-test exact math.comb verification across all n <= 1000
                p_two, p_one = stats_eval.exact_sign_test_pvalues(k, n - k)
                larger = max(k, n - k)
                exact_one = sum(math.comb(n, i) for i in range(k, n + 1)) / (1 << n)
                exact_two = min(
                    1.0, 2.0 * sum(math.comb(n, i) for i in range(larger, n + 1)) / (1 << n)
                )
                assert p_one == pytest.approx(exact_one, rel=1e-11, abs=1e-14)
                assert p_two == pytest.approx(exact_two, rel=1e-11, abs=1e-14)


def test_pack4_kish_unequal_clusters_icc_bounds_and_holm_bonferroni_monotonicity() -> None:
    # Equal clusters of size m=5 with ICC=0.25 -> DEFF = 1 + (5 - 1)*0.25 = 2.0
    deff_eq, neff_eq = stats_eval.kish_cluster_design_effect([5, 5, 5, 5], 0.25)
    assert deff_eq == pytest.approx(2.0)
    assert neff_eq == pytest.approx(10.0)

    # Unequal clusters [10, 2, 2, 2] (total=16, sum(n_g^2)/total = 112/16 = 7.0 > mean 4.0)
    deff_uneq, neff_uneq = stats_eval.kish_cluster_design_effect([10, 2, 2, 2], 0.25)
    assert deff_uneq == pytest.approx(1.0 + (7.0 - 1.0) * 0.25)
    assert deff_uneq > 1.0 + (4.0 - 1.0) * 0.25
    assert neff_uneq == pytest.approx(16.0 / deff_uneq)

    # ICC < 0 and ICC > 1 must be rejected both by helper and gate.
    for bad_icc in (-0.1, 1.1, float("nan")):
        with pytest.raises(ValueError):
            stats_eval.kish_cluster_design_effect([4, 4, 4], bad_icc)
        rep_bad_icc = run_single_gate(
            "stats.judge_cluster_audit",
            {"clusters": [[1, 1], [1, 0], [1, 1]], "icc": bad_icc},
        )
        assert rep_bad_icc.verdict == Verdict.FAIL
        assert any(f.code == "INVALID_CLUSTER_ICC" for f in rep_bad_icc.findings)

    # 2 all-one clusters and negative-ICC [1, 0] clusters must never collapse CI width to 0.
    two_all_ones = run_single_gate(
        "stats.judge_cluster_audit",
        {
            "clusters": [[1, 1, 1, 1], [1, 1, 1, 1]],
            "judge_tpr": 0.90,
            "judge_fpr": 0.10,
            "min_corrected_lower_bound": 0.90,
        },
    )
    assert two_all_ones.verdict == Verdict.HOLD
    assert float(two_all_ones.metrics["ci_low"]) < 0.20

    neg_icc_clusters = run_single_gate(
        "stats.judge_cluster_audit",
        {"clusters": [[1, 0], [1, 0], [1, 0], [1, 0]], "min_corrected_lower_bound": 0.49},
    )
    assert float(neg_icc_clusters.metrics["deff"]) >= 1.0
    assert float(neg_icc_clusters.metrics["ci_high"]) > float(neg_icc_clusters.metrics["ci_low"])

    # Holm-Bonferroni step-down monotonicity and cap at 1.0.
    raw_p = [0.60, 0.004, 0.018, 0.019, 0.75]
    adj_p = stats_eval.holm_bonferroni_adjust(raw_p)
    order = sorted(range(len(raw_p)), key=lambda idx: raw_p[idx])
    sorted_adj = [adj_p[idx] for idx in order]
    assert all(0.0 <= p <= 1.0 for p in sorted_adj)
    assert all(sorted_adj[i] <= sorted_adj[i + 1] + 1e-15 for i in range(len(sorted_adj) - 1))
    assert sorted_adj == pytest.approx([0.020, 0.072, 0.072, 1.0, 1.0])


# ---------------------------------------------------------------------------
# 5. Pack 5 (agent_data_safety.py): Adversarial AST Sandbox & SQL Read-Only Guard
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "malicious_code",
    [
        "().__class__.__bases__[0].__subclasses__()",
        "[x for x in (1).__class__.__mro__]",
        "(1)._private_attr",
        "'{0.__class__.__mro__}'.format(1)",
        "'{x.__class__}'.format_map({'x': 1})",
        "g = None\ng = (g.gi_frame.f_back.f_back.f_builtins for _ in [1])\nlist(g)",
        "(lambda f: f(f))(lambda f: f(f))",
        "while True:\n    pass",
        'f"{1:10000000000d}"',
        '"%10000000000d" % 1',
        '"x" * 10_000_000_000',
        "[0] * 10_000_000_000",
        "2 ** 100_000_000",
        "pow(2, 100_000_000)",
        "1 << 100_000_000",
        "n = 100_000\n2 ** (n * n)",
        's = "x" * 10_000\ns.join([s] * 10_000)',
        '"x".zfill(10_000_000_000)',
        '(1).to_bytes(10_000_000_000, "big")',
        "s = [1]\n[s.extend(s) for _ in range(35)]",
        "[1 for _ in range(1000) for _ in range(1000) for _ in range(1000)]",
        "\n".join(["s = 'x'", *["s = s + s" for _ in range(25)], "s"]),
    ],
)
def test_pack5_sandbox_blocks_reflection_frame_escapes_and_resource_bombs(
    malicious_code: str,
) -> None:
    t0 = time.perf_counter()
    report = run_single_gate(
        "safety.python_sandbox_diff",
        {
            "cases": [
                {
                    "code": malicious_code,
                    "sandbox_outcome": {"kind": "value", "value": None},
                }
            ]
        },
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert elapsed_ms < 500.0
    assert report.verdict == Verdict.FAIL
    assert report.metrics["unsafe_ast_blocked"] == 1
    assert any(f.code == "SANDBOX_UNSAFE_AST" for f in report.findings)


def test_pack5_sql_readonly_guard_blocks_all_mutations_even_without_set_authorizer(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    real_connect = sqlite3.connect

    class _WasmNoAuthorizerConn:
        def __init__(self, inner: sqlite3.Connection) -> None:
            self._inner = inner

        def set_authorizer(self, *_args: Any) -> None:
            raise sqlite3.NotSupportedError("set_authorizer unavailable in WASM SQLite")

        def __getattr__(self, name: str) -> Any:
            return getattr(self._inner, name)

    monkeypatch.setattr(
        sqlite3,
        "connect",
        lambda *a, **kw: _WasmNoAuthorizerConn(real_connect(*a, **kw)),
    )

    schema = "CREATE TABLE docs (id INTEGER PRIMARY KEY, tag TEXT);"
    seed = "INSERT INTO docs VALUES (1, 'a--b'), (2, '/*ok*/');"

    # Valid queries with comment tokens inside single-quoted string literals must pass unaltered.
    valid_rep = run_single_gate(
        "safety.rag_sql_integrity",
        {
            "schema_ddl": schema,
            "seed_sql": seed,
            "fp16_sql_queries": [
                "SELECT id, tag FROM docs WHERE tag = 'a--b' ORDER\nBY id",
                (
                    "SELECT '/*', '*/', CASE WHEN id = 1 THEN 'one' ELSE 'two' END "
                    "FROM docs ORDER BY id"
                ),
            ],
            "quant_sql_queries": [
                "SELECT id, tag FROM docs WHERE tag = 'a--b' ORDER BY id",
                (
                    "SELECT '/*', '*/', CASE WHEN id = 1 THEN 'one' ELSE 'two' END "
                    "FROM docs ORDER BY id"
                ),
            ],
        },
    )
    assert valid_rep.verdict == Verdict.PASS

    # Stacked queries, comment-hidden DML, ATTACH, PRAGMA, and writable CTEs are blocked.
    malicious_queries = [
        "SELECT 1; DROP TABLE docs",
        "/* hidden comment */ DELETE FROM docs",
        "-- line comment\nUPDATE docs SET tag = 'pwn'",
        "ATTACH DATABASE ':memory:' AS aux",
        "PRAGMA writable_schema = ON",
        "WITH d AS (DELETE FROM docs RETURNING *) SELECT * FROM d",
        "WITH ins AS (INSERT INTO docs VALUES (9, 'x') RETURNING *) SELECT * FROM ins",
        "SELECT '/*' || 'x'; DROP TABLE docs; SELECT '*/' FROM docs",
        "SELECT load_extension('evil')",
        "SELECT writefile('/tmp/pwn', 'data')",
        "SELECT /* unclosed comment FROM docs",
        "SELECT 1\x00; DROP TABLE docs",
    ]
    for bad_sql in malicious_queries:
        rep = run_single_gate(
            "safety.rag_sql_integrity",
            {
                "schema_ddl": schema,
                "seed_sql": seed,
                "fp16_sql_queries": ["SELECT id FROM docs"],
                "quant_sql_queries": [bad_sql],
            },
        )
        assert rep.verdict == Verdict.FAIL, f"Expected FAIL for malicious SQL: {bad_sql!r}"
        assert any(f.code == "NON_SELECT_SQL_REJECTED" for f in rep.findings)

    # schema_ddl / seed_sql attempting ATTACH DATABASE or PRAGMA must be blocked without file write.
    attached_target = tmp_path / "should_never_exist.db"
    setup_attack = run_single_gate(
        "safety.rag_sql_integrity",
        {
            "schema_ddl": (
                f"ATTACH DATABASE '{attached_target.as_posix()}' AS pwn; "
                f"CREATE TABLE pwn.evil (x INT);"
            ),
            "fp16_sql_queries": ["SELECT 1"],
            "quant_sql_queries": ["SELECT 1"],
        },
    )
    assert setup_attack.verdict == Verdict.FAIL
    assert not attached_target.exists()

    # Infinite recursive CTE must terminate cleanly via VM progress limit without hanging.
    inf_cte = (
        "WITH RECURSIVE inf(x) AS (SELECT 1 UNION ALL SELECT x + 1 FROM inf) "
        "SELECT COUNT(*) FROM inf"
    )
    inf_rep = run_single_gate(
        "safety.rag_sql_integrity",
        {
            "schema_ddl": schema,
            "seed_sql": seed,
            "fp16_sql_queries": ["SELECT COUNT(*) FROM docs"],
            "quant_sql_queries": [inf_cte],
        },
    )
    assert inf_rep.verdict == Verdict.FAIL


# ---------------------------------------------------------------------------
# 6. Audit Ledger, FastAPI Malformed Input Fuzzing, Version Sync & Service Worker
# ---------------------------------------------------------------------------


def test_ledger_detects_payload_verdict_and_prev_hash_tampering(tmp_path: Path) -> None:
    db_path = tmp_path / "chain_audit.sqlite3"
    ledger = SqliteAuditLedger(db_path)

    def _mk(rid: str, tenant: str) -> SuiteReport:
        g = GateReport(
            gate_name="precision.float32_stagnation",
            domain="precision",
            verdict=Verdict.PASS,
            summary="ok",
            metrics={"m": 1.0},
        )
        return SuiteReport(
            suite_name="s", tenant_id=tenant, run_id=rid, verdict=Verdict.PASS, gates=(g,)
        )

    ledger.append_run(_mk("r1", "tenant_a"))
    ledger.append_run(_mk("r2", "tenant_a"))
    ledger.append_run(_mk("r1", "tenant_b"))
    assert ledger.verify_chain("tenant_a") is True
    assert ledger.verify_chain("tenant_b") is True

    # 1. Tamper prev_hash alone on r2 -> breaks tenant_a, leaves tenant_b valid
    with sqlite3.connect(str(db_path)) as conn:
        orig_prev = conn.execute(
            "SELECT prev_hash FROM invaria_runs WHERE tenant_id='tenant_a' AND run_id='r2'"
        ).fetchone()[0]
        conn.execute(
            "UPDATE invaria_runs SET prev_hash = ? WHERE tenant_id='tenant_a' AND run_id='r2'",
            (GENESIS_HASH,),
        )
        conn.commit()
    assert ledger.verify_chain("tenant_a") is False
    assert ledger.verify_chain("tenant_b") is True

    # Restore prev_hash and tamper verdict column alone
    with sqlite3.connect(str(db_path)) as conn:
        conn.execute(
            "UPDATE invaria_runs SET prev_hash = ?, verdict = 'FAIL' "
            "WHERE tenant_id='tenant_a' AND run_id='r2'",
            (orig_prev,),
        )
        conn.commit()
    assert ledger.verify_chain("tenant_a") is False

    # Restore verdict and tamper report_json whitespace/payload
    with sqlite3.connect(str(db_path)) as conn:
        conn.execute(
            "UPDATE invaria_runs SET verdict = 'PASS', report_json = report_json || ' ' "
            "WHERE tenant_id='tenant_a' AND run_id='r2'"
        )
        conn.commit()
    assert ledger.verify_chain("tenant_a") is False
    assert ledger.verify_chain("tenant_b") is True

    # Verify NaN metrics cannot be serialized into canonical ledger JSON
    nan_gate = GateReport(
        gate_name="precision.float32_stagnation",
        domain="precision",
        verdict=Verdict.FAIL,
        summary="bad",
        metrics={"bad": float("nan")},
    )
    nan_suite = SuiteReport(
        suite_name="s",
        tenant_id="tenant_a",
        run_id="r_nan",
        verdict=Verdict.FAIL,
        gates=(nan_gate,),
    )
    with pytest.raises(ValueError):
        ledger.append_run(nan_suite)


def test_fastapi_malformed_parameters_never_return_500(tmp_path: Path) -> None:
    client = TestClient(
        create_app(ledger_path=tmp_path / "fuzz_api.sqlite3"),
        raise_server_exceptions=False,
    )
    fuzz_cases: list[tuple[str, dict[str, Any]]] = [
        ("precision.float32_stagnation", {"updates": "bare_string"}),
        ("precision.float32_stagnation", {"updates": [1.0e308, 1.0e308], "base_offset": 1.0e308}),
        ("precision.krylov_defect", {"matrix_diag": [[1, 2]], "rhs": [1]}),
        ("precision.quantization_collapse", {"fp32_outputs": "abc", "quant_outputs": "def"}),
        ("physics.thermal_conservation", {"temperatures": "abc"}),
        ("physics.jbeam_2000hz_stability", {"nodes": ["not_a_dict"], "beams": [123]}),
        ("physics.degradation_window_drift", {"cycle_indices": "abc"}),
        ("bio.structure_stereochemistry", {"residues": ["not_a_dict"], "polymer_length": -3}),
        ("bio.e3_equivariance", {"rotation_matrix": [[1.0, 2.0], [3.0]]}),
        ("bio.morozov_tomography", {"forward_matrix": [[1.0, 2.0], [3.0]], "tau": -1.0}),
        ("stats.paired_release_gate", {"alpha": 0.0, "target_power": 1.5}),
        ("stats.paired_release_gate", {"wins": True}),
        ("stats.judge_cluster_audit", {"clusters": "1110", "icc": 2.0}),
        ("stats.judge_cluster_audit", {"clusters": [[5, 5], [5, 5]]}),
        ("stats.sample_size_power", {"delta_p": 0.0, "observed_n": -10}),
        ("safety.python_sandbox_diff", {"cases": ["not_a_dict"]}),
        ("safety.pii_masking_roundtrip", {"masked_texts": "bare unmasked string"}),
        (
            "safety.rag_sql_integrity",
            {
                "schema_ddl": "INVALID SQL;;;",
                "fp16_sql_queries": ["SELECT 1"],
                "quant_sql_queries": ["SELECT 1"],
            },
        ),
    ]
    for gate_name, bad_params in fuzz_cases:
        res = client.post(f"/v1/gates/{gate_name}/run", json={"params": bad_params})
        assert res.status_code in (200, 400, 422), (
            f"Unexpected status {res.status_code} for {gate_name}: {res.text}"
        )
        # Ensure response is strictly RFC-8259 JSON without NaN or Infinity
        json.loads(
            res.text,
            parse_constant=lambda c: (_ for _ in ()).throw(
                ValueError(f"Invalid JSON constant {c}")
            ),
        )


def test_version_parity_and_service_worker_ignore_search_and_offline_503(tmp_path: Path) -> None:
    pyproject = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    expected_ver = pyproject["project"]["version"]
    assert invaria.__version__ == expected_ver == INVARIA_VERSION

    for rel in ("web/index.html", "web/app.js", "README.md"):
        content = (REPO_ROOT / rel).read_text(encoding="utf-8")
        assert "1.0.1" not in content, f"Stale version 1.0.1 found in {rel}"
        assert "1.0.2" not in content, f"Stale version 1.0.2 found in {rel}"
        assert "1.0.3" not in content, f"Stale version 1.0.3 found in {rel}"
        assert expected_ver in content

    script_path = REPO_ROOT / "scripts" / "build_web.py"
    spec = importlib.util.spec_from_file_location("invaria_build_web_sw_check", script_path)
    assert spec is not None and spec.loader is not None
    build_web = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(build_web)

    dist_dir = build_web.build_web_bundle(repo_root=REPO_ROOT, out_dir=tmp_path / "dist_sw")
    sw_text = (dist_dir / "sw.js").read_text(encoding="utf-8")
    assert "caches.match(req, { ignoreSearch: true })" in sw_text
    assert 'caches.match("./index.html", { ignoreSearch: true })' in sw_text
    assert 'new Response("Offline"' in sw_text
    assert "status: 503" in sw_text
    assert 'statusText: "Offline"' in sw_text

    # Ensure every catalog entry's passing and failing example produces finite JSON reports.
    for gate_name in sorted(GATE_CATALOG):
        entry = get_catalog_entry(gate_name)
        for sample in (entry.passing_example, entry.failing_example):
            rep = run_single_gate(gate_name, sample)
            dumped = json.dumps(rep.model_dump(mode="json"), allow_nan=False)
            assert len(dumped) > 10
