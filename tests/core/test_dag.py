# Copyright 2026 Zuhal Karadavut
# SPDX-License-Identifier: Apache-2.0
"""Tests for SimulationDAG wave planning, canonical content-addressed caching, and TF32 audits."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np
import pytest

import invaria
from invaria.core.dag import DAGCache, DAGNode, SimulationDAG, canonical_digest
from invaria.core.models import Verdict
from invaria.packs.precision.tf32 import (
    audit_batch_size_tf32_cliff,
    audit_sheared_lattice_tf32,
    round_to_tf32_f32,
)


def test_canonical_digest_normalizes_signed_zero_and_dict_order() -> None:
    d1 = canonical_digest({"b": -0.0, "a": [1, 2], "arr": np.array([-0.0, 1.5], dtype=np.float64)})
    d2 = canonical_digest({"a": (1, 2), "b": 0.0, "arr": np.array([0.0, 1.5], dtype=np.float64)})
    assert d1 == d2

    # Different dtype changes digest even when numeric values match.
    d3 = canonical_digest({"a": [1, 2], "b": 0.0, "arr": np.array([0.0, 1.5], dtype=np.float32)})
    assert d1 != d3


def test_canonical_digest_rejects_nan_and_inf() -> None:
    with pytest.raises(ValueError, match="Non-finite"):
        canonical_digest({"x": float("nan")})
    with pytest.raises(ValueError, match="Non-finite"):
        canonical_digest({"x": float("inf")})
    with pytest.raises(ValueError, match="NaN or Inf"):
        canonical_digest({"arr": np.array([1.0, np.nan])})


def test_execution_waves_parallel_diamond_and_cycle_detection() -> None:
    noop = lambda _deps, _p: 1  # noqa: E731
    dag = SimulationDAG(
        "diamond",
        nodes=(
            DAGNode("vmecpp", compute=noop),
            DAGNode("raytrax", depends_on=("vmecpp",), compute=noop),
            DAGNode("boozer", depends_on=("vmecpp",), compute=noop),
            DAGNode("objective", depends_on=("raytrax", "boozer"), compute=noop),
        ),
    )
    assert dag.execution_waves() == (
        ("vmecpp",),
        ("boozer", "raytrax"),
        ("objective",),
    )

    cyclic = SimulationDAG(
        "cyclic",
        nodes=(
            DAGNode("a", depends_on=("b",), compute=noop),
            DAGNode("b", depends_on=("a",), compute=noop),
        ),
    )
    with pytest.raises(ValueError, match="Cycle detected"):
        cyclic.execution_waves()

    missing = SimulationDAG("missing", nodes=(DAGNode("a", depends_on=("ghost",), compute=noop),))
    with pytest.raises(ValueError, match="Unknown prerequisite"):
        missing.execution_waves()

    with pytest.raises(ValueError, match="cannot depend on itself"):
        SimulationDAG("self", nodes=(DAGNode("a", depends_on=("a",), compute=noop),))


def test_dag_cache_hits_and_upstream_invalidation() -> None:
    calls: dict[str, int] = {"prep": 0, "solve": 0}

    def prep(_deps: Mapping[str, Any], params: Mapping[str, Any]) -> float:
        calls["prep"] += 1
        return float(params["scale"]) * 2.0

    def solve(deps: Mapping[str, Any], _params: Mapping[str, Any]) -> float:
        calls["solve"] += 1
        return float(deps["prep"]) + 10.0

    cache = DAGCache(capacity=8)
    dag_v1 = SimulationDAG(
        "cache-test",
        nodes=(
            DAGNode("prep", params={"scale": 1.5, "offset": -0.0}, compute=prep),
            DAGNode("solve", depends_on=("prep",), compute=solve),
        ),
    )
    rep1 = dag_v1.run(cache=cache)
    assert rep1.verdict == Verdict.PASS
    assert rep1.cache_hits == 0
    assert calls == {"prep": 1, "solve": 1}

    # Identical semantic config (+0.0 instead of -0.0) hits cache for both nodes.
    dag_v1_equiv = SimulationDAG(
        "cache-test",
        nodes=(
            DAGNode("prep", params={"offset": 0.0, "scale": 1.5}, compute=prep),
            DAGNode("solve", depends_on=("prep",), compute=solve),
        ),
    )
    rep2 = dag_v1_equiv.run(cache=cache)
    assert rep2.cache_hits == 2
    assert rep2.outputs["solve"] == pytest.approx(13.0)
    assert calls == {"prep": 1, "solve": 1}

    # Changing upstream param invalidates both upstream and downstream digests.
    dag_v2 = SimulationDAG(
        "cache-test",
        nodes=(
            DAGNode("prep", params={"scale": 3.0, "offset": 0.0}, compute=prep),
            DAGNode("solve", depends_on=("prep",), compute=solve),
        ),
    )
    rep3 = dag_v2.run(cache=cache)
    assert rep3.cache_hits == 0
    assert rep3.outputs["solve"] == pytest.approx(16.0)
    assert calls == {"prep": 2, "solve": 2}


def test_dag_blocks_downstream_and_does_not_cache_failed_node() -> None:
    downstream_ran = False

    def upstream(_deps: Mapping[str, Any], _params: Mapping[str, Any]) -> dict[str, Any]:
        return {"base_offset": 288.15}

    def downstream(_deps: Mapping[str, Any], _params: Mapping[str, Any]) -> float:
        nonlocal downstream_ran
        downstream_ran = True
        return 1.0

    cache = DAGCache(capacity=8)
    dag = SimulationDAG(
        "blocking-gate",
        nodes=(
            DAGNode(
                "stencil",
                compute=upstream,
                gate_builder=lambda out: [
                    ("precision.float32_stagnation", {"base_offset": out["base_offset"]})
                ],
            ),
            DAGNode("postprocess", depends_on=("stencil",), compute=downstream),
        ),
    )
    rep = dag.run(cache=cache)
    assert rep.verdict == Verdict.FAIL
    assert rep.record_for("stencil").status == "FAILED"
    assert rep.record_for("postprocess").status == "BLOCKED"
    assert rep.record_for("postprocess").blocked_by == ("stencil",)
    assert downstream_ran is False
    assert len(cache) == 0


def test_tf32_rounding_and_sheared_lattice_and_batch_cliff_audits() -> None:
    # Exact powers of 2 survive TF32 rounding; lower 13 mantissa bits are rounded away.
    exact = np.array([1.0, -2.5, 0.125], dtype=np.float32)
    np.testing.assert_array_equal(round_to_tf32_f32(exact), exact)
    non_exact = np.array([1.0 + 2.0**-12], dtype=np.float32)
    assert float(round_to_tf32_f32(non_exact)[0]) == 1.0

    # Sheared Cu supercell reproduces the orb-models#185 TF32 truncation cliff.
    rng = np.random.default_rng(7)
    shifts = rng.integers(-2, 3, size=(512, 3)).astype(np.float64)
    sheared_cell = np.array([[1.0, 0.0, 0.0], [9.0, 2.0, 0.0], [13.0, 11.0, 6.0]]) * 3.615
    fail_rep = audit_sheared_lattice_tf32(shifts, sheared_cell, max_error_angstrom=1.0e-3)
    assert fail_rep.verdict == Verdict.FAIL
    assert fail_rep.findings[0].code == "TF32_SHEARED_CELL_CLIFF"
    assert float(fail_rep.metrics["tf32_max_abs_err"]) > 0.02
    assert float(fail_rep.metrics["elementwise_f32_max_abs_err"]) < 1.0e-4

    # Well-conditioned orthogonal cell passes.
    ortho_cell = np.diag([4.0, 4.0, 4.0])
    pass_rep = audit_sheared_lattice_tf32(shifts, ortho_cell, max_error_angstrom=1.0e-3)
    assert pass_rep.verdict == Verdict.PASS

    # Batch=1 IEEE GEMV vs batch=2 TF32 Tensor Core cliff reproduces >100x jump.
    w = rng.standard_normal((256, 256)) / np.sqrt(256.0)
    x = rng.standard_normal((2, 256))
    batch_rep = audit_batch_size_tf32_cliff(w, x, max_cliff_ratio=50.0)
    assert batch_rep.verdict == Verdict.FAIL
    assert batch_rep.findings[0].code == "TF32_BATCH_DISPATCH_CLIFF"
    assert float(batch_rep.metrics["cliff_ratio"]) > 100.0
    assert invaria.SimulationDAG is SimulationDAG
