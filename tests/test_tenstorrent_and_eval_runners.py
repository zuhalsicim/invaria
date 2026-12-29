# Copyright 2026 Zuhal Karadavut
# SPDX-License-Identifier: Apache-2.0
"""Tests for the Tenstorrent BFP precision audit and multi-provider API evaluation harness."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_module(name: str, rel_path: str) -> Any:
    path = REPO_ROOT / rel_path
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def test_tenstorrent_bfp_block_quantization_and_simulated_audit() -> None:
    mod = _load_module(
        "invaria_tenstorrent_audit",
        "benchmarks/tenstorrent_bfp_precision_audit.py",
    )

    block = np.full(16, 1.0e-2, dtype=np.float64)
    block[0] = 1024.0
    q_bfp8 = mod.quantize_bfp_block(block, mantissa_bits=7, block_size=16)
    assert float(q_bfp8[0]) == pytest.approx(1024.0, rel=1.0e-2)
    assert float(np.mean(q_bfp8[1:] == 0.0)) == 1.0

    report = mod._run_simulated_audit(gemm_dim=64)
    assert report["backend"] == "simulate"
    stencil = report["studies"]["shifted_origin_stencil_300K"]
    assert stencil["bfp8_b"]["raw_300K_absorbed_fraction"] == 1.0
    assert stencil["bfp8_b"]["centered_0K_absorbed_fraction"] == 0.0

    gemm = report["studies"]["gemm_tiled_bfp"]
    assert gemm["fp32"]["rel_fro_err_vs_fp64"] < gemm["bf16"]["rel_fro_err_vs_fp64"]
    assert gemm["bfp8_b"]["rel_fro_err_vs_fp64"] < gemm["bfp4_b"]["rel_fro_err_vs_fp64"]

    enriched = mod.attach_cross_vendor_summary(report)
    assert "tenstorrent" in enriched["cross_vendor_comparison"]
    assert "amd_mi300x_gfx942" in enriched["cross_vendor_comparison"]


def test_multi_provider_eval_harness_offline_and_paired_gate() -> None:
    mod = _load_module(
        "invaria_eval_multi_provider",
        "scripts/eval_multi_provider.py",
    )

    assert mod.extract_sql("```sql\nSELECT 1;\n```") == "SELECT 1"
    for required_provider in (
        "gemini-ai-studio",
        "vertex-ai",
        "nvidia-nim",
        "amd-token-lab",
        "groq",
        "cerebras",
        "sambanova",
        "openrouter",
    ):
        assert required_provider in mod.PROVIDERS

    base = mod.evaluate_provider("mock-baseline")
    cand = mod.evaluate_provider("mock-candidate")
    assert base["passed"] == 0
    assert cand["passed"] == len(mod.EVAL_CASES)
    assert cand["pass_rate"] == 1.0

    comparison = mod.compare_providers_with_gate(base, cand)
    assert comparison["wins"] == len(mod.EVAL_CASES)
    assert comparison["losses"] == 0
    assert comparison["gate_verdict"] in ("INSUFFICIENT_POWER", "PASS", "HOLD")


def test_multi_provider_missing_env_var_raises_cleanly(monkeypatch: pytest.MonkeyPatch) -> None:
    mod = _load_module(
        "invaria_eval_multi_provider",
        "scripts/eval_multi_provider.py",
    )
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="GEMINI_API_KEY"):
        mod.evaluate_provider("gemini-ai-studio")
