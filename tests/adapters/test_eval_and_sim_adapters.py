# Copyright 2026 Zuhal Karadavut
# SPDX-License-Identifier: Apache-2.0
"""Tests for FP witness, Genesis rollout, Astera suites, and RL/ARC/Trackio verifiers."""

from __future__ import annotations

import math

import numpy as np

from invaria.adapters import (
    audit_arc_replay,
    audit_bio_design_batch,
    audit_prover_witness,
    audit_ringtest_eval,
    audit_rollout,
    audit_world_rollout,
    compute_arc_frame_hash,
    log_to_trackio,
    make_finite_reward,
)
from invaria.core.models import Verdict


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
