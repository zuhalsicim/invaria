# Copyright 2026 Zuhal Karadavut
# SPDX-License-Identifier: Apache-2.0

"""Tests for the 24-class silent production bugs & SARIF 2.1.0 benchmark."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "benchmarks") not in sys.path:
    sys.path.insert(0, str(ROOT / "benchmarks"))

import silent_production_bugs_24_bench as bench  # noqa: E402


def test_all_24_silent_bugs_caught_with_zero_false_positives() -> None:
    metrics, sarif = bench.evaluate_suite_and_build_sarif()
    assert metrics["total_bug_classes"] == 24
    assert metrics["true_positives_caught"] == 24
    assert metrics["false_negatives_missed"] == 0
    assert metrics["true_negatives_repaired_clean"] == 24
    assert metrics["false_positives_on_repaired"] == 0
    assert metrics["detection_recall"] == 1.0
    assert metrics["precision"] == 1.0
    assert metrics["f1_score"] == 1.0

    sarif_info = bench.validate_sarif_2_1_0(sarif)
    assert sarif_info["valid_sarif_2_1_0"] is True
    assert sarif_info["rules_count"] == 24
    assert sarif_info["findings_count"] == 24


def test_benchmark_latency_and_markdown_rendering() -> None:
    report, sarif = bench.run_all(warmup=1, repeats=5)
    assert report["latency_benchmark"]["p50_ms"] > 0.0
    assert report["sarif_validation"]["valid_sarif_2_1_0"] is True
    assert sarif["version"] == "2.1.0"

    md = bench.render_markdown(report)
    assert "24-Class Silent Production Bugs" in md
    assert "INV-024" in md
