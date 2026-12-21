# Copyright 2026 Zuhal Karadavut
# SPDX-License-Identifier: Apache-2.0
"""Benchmark all 22 deterministic Invaria checks and verify total suite latency budget."""

from __future__ import annotations

import statistics
import time

import invaria
from invaria.core.catalog import get_catalog_entry
from invaria.core.models import Verdict
from invaria.core.runner import run_single_gate

ITERATIONS = 5
MAX_SUITE_BUDGET_MS = 250.0


def main() -> int:
    specs = invaria.gates()
    assert len(specs) == 22

    # Warm-up pass across all 22 gates
    for spec in specs:
        entry = get_catalog_entry(spec.name)
        warm = run_single_gate(spec.name, entry.passing_example)
        assert warm.verdict == Verdict.PASS

    rows: list[tuple[str, str, float, float]] = []
    total_mean_ms = 0.0

    for spec in specs:
        entry = get_catalog_entry(spec.name)
        samples_ms: list[float] = []
        for _ in range(ITERATIONS):
            t0 = time.perf_counter()
            rep = run_single_gate(spec.name, entry.passing_example)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            assert rep.verdict == Verdict.PASS
            samples_ms.append(elapsed_ms)

        mean_ms = statistics.fmean(samples_ms)
        max_ms = max(samples_ms)
        total_mean_ms += mean_ms
        rows.append((spec.name, spec.domain, mean_ms, max_ms))

    header = f"{'Gate':<36} {'Domain':<18} {'Mean (ms)':>10} {'Max (ms)':>10}"
    rule = "-" * len(header)
    print(
        f"Invaria v{invaria.__version__} 22-Gate Deterministic Benchmark ({ITERATIONS} runs/gate)"
    )
    print(rule)
    print(header)
    print(rule)
    for gate_name, domain, mean_ms, max_ms in rows:
        print(f"{gate_name:<36} {domain:<18} {mean_ms:>10.3f} {max_ms:>10.3f}")
    print(rule)
    print(
        f"{'TOTAL (all 22 gates)':<55} {total_mean_ms:>10.3f} ms "
        f"(budget < {MAX_SUITE_BUDGET_MS:.0f} ms)"
    )

    assert total_mean_ms < MAX_SUITE_BUDGET_MS, (
        f"22-gate suite mean {total_mean_ms:.2f} ms exceeded {MAX_SUITE_BUDGET_MS:.1f} ms budget."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
