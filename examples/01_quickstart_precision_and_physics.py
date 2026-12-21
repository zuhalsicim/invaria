# Copyright 2026 Zuhal Karadavut
# SPDX-License-Identifier: Apache-2.0
"""Example 01: Catching float32 baseline stagnation and thermal surrogate flux breaches."""

from __future__ import annotations

import invaria
from invaria.core.models import Verdict
from invaria.packs.physics_sim import certified_thermal_predict


def main() -> int:
    micro_updates = [8.0e-6, 9.5e-6, 1.1e-5, 1.25e-5, 1.4e-5, 1.55e-5]

    stalled = invaria.check(
        "precision.float32_stagnation",
        base_offset=288.15,
        updates=micro_updates,
        max_drop_fraction=0.05,
        suggest_shifted_origin=True,
    )
    assert stalled.verdict == Verdict.FAIL
    assert float(stalled.metrics["dropped_fraction"]) > 0.50

    shifted = invaria.check(
        "precision.float32_stagnation",
        base_offset=0.0,
        updates=micro_updates,
        max_drop_fraction=0.05,
    )
    assert shifted.verdict == Verdict.PASS

    rescued = certified_thermal_predict(
        temperatures=[338.0, 376.0, 393.0, 376.0, 338.0],
        source_watts=[10.0, 20.0, 30.0, 20.0, 10.0],
        conductivity=1.0,
        dx=1.0,
        t_left=300.0,
        t_right=300.0,
        max_energy_imbalance_rel=0.02,
        fallback_to_exact=True,
    )
    assert rescued.fallback_triggered is True
    assert rescued.report.verdict == Verdict.HOLD
    assert rescued.exact_solver_max_residual is not None
    assert rescued.exact_solver_max_residual < 1.0e-11

    print(f"float32 direct baseline (288.15 K): {stalled.verdict.value} ({stalled.summary})")
    print(f"float32 shifted-origin delta (0.0 K): {shifted.verdict.value} ({shifted.summary})")
    print(
        f"thermal surrogate with exact fallback: {rescued.report.verdict.value} "
        f"(rescued profile={[round(t, 2) for t in rescued.temperatures]})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
