# Copyright 2026 Zuhal Karadavut
# SPDX-License-Identifier: Apache-2.0
"""Content-addressed simulation DAG with per-node Invaria precision and TF32 gates."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np

from invaria import DAGCache, DAGNode, SimulationDAG, Verdict
from invaria.packs.precision.tf32 import (
    audit_sheared_lattice_tf32,
    elementwise_shifts_to_cartesian_f32,
)


def _build_lattice_pipeline(*, sheared: bool) -> SimulationDAG:
    """Build a three-stage physics pipeline: geometry -> periodic shifts -> energy objective."""
    cell_scale = 3.615
    if sheared:
        # Sheared Cu supercell reproducing the orbital-materials/orb-models#185 TF32 cliff.
        cell = (
            np.array(
                [[1.0, 0.0, 0.0], [9.0, 2.0, 0.0], [13.0, 11.0, 6.0]],
                dtype=np.float64,
            )
            * cell_scale
        )
    else:
        cell = np.diag([4.0, 4.0, 4.0]).astype(np.float64) * cell_scale

    def build_mesh(_deps: Mapping[str, Any], params: Mapping[str, Any]) -> dict[str, Any]:
        rng = np.random.default_rng(int(params["seed"]))
        shifts = rng.integers(-2, 3, size=(int(params["num_edges"]), 3)).astype(np.float64)
        return {"cell": params["cell"], "shifts": shifts}

    def contract_shifts(deps: Mapping[str, Any], _params: Mapping[str, Any]) -> dict[str, Any]:
        mesh = deps["equilibrium_mesh"]
        cart = elementwise_shifts_to_cartesian_f32(mesh["shifts"], mesh["cell"])
        return {"cell": mesh["cell"], "shifts": mesh["shifts"], "cartesian": cart}

    def eval_objective(deps: Mapping[str, Any], _params: Mapping[str, Any]) -> dict[str, Any]:
        cart = deps["periodic_shifts"]["cartesian"].astype(np.float64)
        norms = np.linalg.norm(cart, axis=1)
        return {"mean_edge_angstrom": float(np.mean(norms))}

    return SimulationDAG(
        name="sheared-cu-supercell" if sheared else "orthogonal-cu-cell",
        nodes=(
            DAGNode(
                name="equilibrium_mesh",
                params={"seed": 42, "num_edges": 512, "origin_shift": -0.0, "cell": cell},
                compute=build_mesh,
                gate_builder=lambda _out: [
                    (
                        "precision.float32_stagnation",
                        {"base_offset": 0.0, "updates": [1.0e-5, 2.0e-5, 3.0e-5]},
                    )
                ],
            ),
            DAGNode(
                name="periodic_shifts",
                depends_on=("equilibrium_mesh",),
                compute=contract_shifts,
                gate_builder=lambda out: [
                    audit_sheared_lattice_tf32(
                        out["shifts"],
                        out["cell"],
                        max_error_angstrom=1.0e-2,
                    )
                ],
            ),
            DAGNode(
                name="energy_objective",
                depends_on=("periodic_shifts",),
                compute=eval_objective,
            ),
        ),
    )


def main() -> None:
    cache = DAGCache(capacity=32)

    clean_dag = _build_lattice_pipeline(sheared=False)
    first = clean_dag.run(cache=cache)
    second = clean_dag.run(cache=cache)
    assert first.verdict == Verdict.PASS
    assert second.verdict == Verdict.PASS
    assert second.cache_hits == 3
    print(
        f"[PASS] {clean_dag.name}: waves={first.waves}, "
        f"run2_cache_hits={second.cache_hits}/3, "
        f"mean_edge={first.outputs['energy_objective']['mean_edge_angstrom']:.3f} A"
    )

    sheared_dag = _build_lattice_pipeline(sheared=True)
    blocked = sheared_dag.run(cache=cache)
    assert blocked.verdict == Verdict.FAIL
    assert blocked.record_for("periodic_shifts").status == "FAILED"
    assert blocked.record_for("energy_objective").status == "BLOCKED"
    tf32_err = blocked.record_for("periodic_shifts").gate_reports[0].metrics["tf32_max_abs_err"]
    print(
        f"[BLOCKED] {sheared_dag.name}: TF32 error={tf32_err} A blocked downstream "
        f"energy_objective before wasting solver steps."
    )


if __name__ == "__main__":
    main()
