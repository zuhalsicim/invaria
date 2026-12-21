# Copyright 2026 Zuhal Karadavut
# SPDX-License-Identifier: Apache-2.0
"""Unit and numerical edge-case tests for `invaria.packs.precision`."""

from __future__ import annotations

import math
from pathlib import Path

import pytest

import invaria
from invaria.core.models import Severity, Verdict
from invaria.core.registry import _REGISTRY, ensure_builtin_packs_loaded
from invaria.packs import precision

ensure_builtin_packs_loaded()
precision_mod = precision


def test_precision_gates_registered_metadata() -> None:
    expected = {
        "precision.float32_stagnation": ("mixed-precision-stencils", "Scientia-finita/physics"),
        "precision.krylov_defect": ("warp-mixed-precision", "Scientia-finita/physics"),
        "precision.quantization_collapse": ("sciml-precision-audit", "esm2-precision-audit"),
    }
    for gate_name, repos in expected.items():
        assert gate_name in _REGISTRY
        spec = _REGISTRY[gate_name]
        assert spec.domain == "precision"
        assert spec.source_repos == repos


def test_float32_stagnation_passes_for_well_scaled_updates(tmp_path: Path) -> None:
    report = precision_mod.check_float32_stagnation(
        {
            "base_offset": 288.15,
            "updates": [2.5e-3] * 64,
            "max_drop_fraction": 0.05,
        },
        tmp_path,
    )
    assert report.verdict == Verdict.PASS
    assert report.findings == ()
    assert report.metrics["dropped_fraction"] == 0.0
    assert float(report.metrics["fp32_rel_error"]) < 0.01


def test_float32_stagnation_catches_micro_updates_and_proves_shifted_origin(
    tmp_path: Path,
) -> None:
    # Default params (288.15 K baseline + micro-updates 5e-6..5e-5) trigger partial stagnation
    default_report = precision_mod.check_float32_stagnation({}, tmp_path)
    assert default_report.verdict == Verdict.FAIL
    assert any(f.code == "FLOAT32_UPDATE_STAGNATION" for f in default_report.findings)

    # Pure sub-half-ULP updates (< 1.52e-5 at 288.15 K) lose 100% of updates in direct fp32
    report = precision_mod.check_float32_stagnation(
        {
            "base_offset": 288.15,
            "updates": [8.0e-6] * 100,
            "max_drop_fraction": 0.05,
            "suggest_shifted_origin": True,
        },
        tmp_path,
    )
    assert report.verdict == Verdict.FAIL
    assert len(report.findings) == 1
    finding = report.findings[0]
    assert finding.code == "FLOAT32_UPDATE_STAGNATION"
    assert finding.severity == Severity.ERROR
    assert report.metrics["dropped_fraction"] == pytest.approx(1.0)
    assert report.metrics["fp32_rel_error"] == pytest.approx(1.0)
    assert float(report.metrics["shifted_fp32_rel_error"]) < 1.0e-5


def test_float32_stagnation_empty_updates_returns_insufficient_power(tmp_path: Path) -> None:
    report = precision_mod.check_float32_stagnation({"updates": []}, tmp_path)
    assert report.verdict == Verdict.INSUFFICIENT_POWER
    assert report.findings[0].code == "PRECISION_EMPTY_UPDATES"


def test_krylov_defect_passes_on_zero_background(tmp_path: Path) -> None:
    report = precision_mod.check_krylov_defect(
        {
            "matrix_diag": [4.0] * 20,
            "off_diag": -1.0,
            "rhs": [1.0] * 20,
            "base_background": 0.0,
            "max_rel_residual": 1.0e-5,
        },
        tmp_path,
    )
    assert report.verdict == Verdict.PASS
    assert report.findings == ()
    assert float(report.metrics["fp32_rel_residual"]) <= 1.0e-5
    assert float(report.metrics["defect_corrected_rel_residual"]) <= 1.0e-5


def test_krylov_defect_catches_float32_cg_stall_and_recovers(tmp_path: Path) -> None:
    report = precision_mod.check_krylov_defect(
        {
            "matrix_diag": [4.0] * 24,
            "off_diag": -1.0,
            "rhs": [1.0] * 24,
            "base_background": 5000.0,
            "max_rel_residual": 1.0e-5,
        },
        tmp_path,
    )
    assert report.verdict == Verdict.FAIL
    assert len(report.findings) == 1
    assert report.findings[0].code == "FLOAT32_KRYLOV_RESIDUAL_STALL"
    fp32_res = float(report.metrics["fp32_rel_residual"])
    corr_res = float(report.metrics["defect_corrected_rel_residual"])
    assert fp32_res > 1.0e-5
    assert corr_res < 1.0e-6
    assert float(report.metrics["residual_improvement_factor"]) > 50.0


def test_krylov_defect_rejects_non_spd_operator(tmp_path: Path) -> None:
    report = precision_mod.check_krylov_defect(
        {
            "matrix_diag": [0.5] * 8,
            "off_diag": -1.0,
            "rhs": [1.0] * 8,
        },
        tmp_path,
    )
    assert report.verdict == Verdict.FAIL
    assert report.findings[0].code == "KRYLOV_NON_SPD_MATRIX"


def test_quantization_collapse_passes_clean_quantization_with_contacts(tmp_path: Path) -> None:
    fp32_out = [0.05 * idx for idx in range(20)]
    quant_out = [val + (0.001 if idx % 2 == 0 else -0.001) for idx, val in enumerate(fp32_out)]
    contacts = [
        [0, 1, 0, 1],
        [1, 0, 1, 0],
        [0, 1, 0, 1],
        [1, 0, 1, 0],
    ]
    report = precision_mod.check_quantization_collapse(
        {
            "fp32_outputs": fp32_out,
            "quant_outputs": quant_out,
            "max_rmse": 0.05,
            "min_spearman_rho": 0.95,
            "fp32_contacts": contacts,
            "quant_contacts": contacts,
            "max_contact_f1_drop": 0.10,
        },
        tmp_path,
    )
    assert report.verdict == Verdict.PASS
    assert report.findings == ()
    assert report.metrics["contact_f1"] == pytest.approx(1.0)
    assert report.metrics["silent_collapse_detected"] is False


def test_quantization_collapse_catches_silent_ranking_inversion_with_ties(tmp_path: Path) -> None:
    # Small spread [1.00 .. 1.07]: staircase/inverted bucket keeps RMSE ~ 0.03 < 0.15
    # while destroying rank order (with tied quantized levels).
    fp32_out = [1.00, 1.01, 1.02, 1.03, 1.04, 1.05, 1.06, 1.07]
    quant_out = [1.04, 1.04, 1.03, 1.03, 1.03, 1.02, 1.02, 1.02]
    report = precision_mod.check_quantization_collapse(
        {
            "fp32_outputs": fp32_out,
            "quant_outputs": quant_out,
            "max_rmse": 0.15,
            "min_spearman_rho": 0.90,
        },
        tmp_path,
    )
    assert report.verdict == Verdict.FAIL
    assert report.metrics["aggregate_rmse_passed"] is True
    assert report.metrics["silent_collapse_detected"] is True
    assert float(report.metrics["rmse"]) <= 0.15
    assert float(report.metrics["spearman_rho"]) < 0.0
    codes = {f.code for f in report.findings}
    assert "QUANT_RANKING_INVERSION" in codes
    assert "QUANT_RMSE_EXCEEDED" not in codes


def test_quantization_collapse_catches_silent_contact_map_collapse(tmp_path: Path) -> None:
    fp32_out = [0.1 * idx for idx in range(12)]
    quant_out = [0.1 * idx + 0.001 for idx in range(12)]
    fp32_contacts = [
        [0, 1, 1, 1],
        [1, 0, 1, 0],
        [1, 1, 0, 1],
        [1, 0, 1, 0],
    ]
    # INT4 quantized contact map loses most off-diagonal contacts
    quant_contacts = [
        [0, 1, 0, 0],
        [1, 0, 0, 0],
        [0, 0, 0, 0],
        [0, 0, 0, 0],
    ]
    report = precision_mod.check_quantization_collapse(
        {
            "fp32_outputs": fp32_out,
            "quant_outputs": quant_out,
            "max_rmse": 0.15,
            "min_spearman_rho": 0.90,
            "fp32_contacts": fp32_contacts,
            "quant_contacts": quant_contacts,
            "max_contact_f1_drop": 0.10,
        },
        tmp_path,
    )
    assert report.verdict == Verdict.FAIL
    assert report.metrics["aggregate_rmse_passed"] is True
    assert report.metrics["silent_collapse_detected"] is True
    assert float(report.metrics["contact_f1_drop"]) > 0.10
    codes = {f.code for f in report.findings}
    assert codes == {"QUANT_CONTACT_MAP_COLLAPSE"}


def test_gate_precision_reduction_determinism_fp32_and_bf16() -> None:
    pass_rep = invaria.check(
        "precision.reduction_determinism",
        values=[0.25, 0.5, 0.75, 1.0, -0.5, 0.125, 0.375, 0.5],
        dtype="float32",
    )
    assert pass_rep.verdict == Verdict.PASS

    # 2.0e7 + 64 * 1.0 - 2.0e7: sequential float32 -> 0.0, pairwise -> 62.0, KBN -> 64.0
    swallowed = [2.0e7, *([1.0] * 64), -2.0e7]
    fail_fp32 = invaria.check(
        "precision.reduction_determinism",
        values=swallowed,
        dtype="float32",
        max_rel_drift=1.0e-4,
    )
    assert fail_fp32.verdict == Verdict.FAIL
    assert fail_fp32.metrics["fp64_reference_sum"] == pytest.approx(64.0)
    assert fail_fp32.metrics["sequential_forward_sum"] == pytest.approx(0.0)
    assert fail_fp32.metrics["pairwise_tree_sum"] == pytest.approx(62.0)
    assert fail_fp32.metrics["kbn_compensated_sum"] == pytest.approx(64.0)
    assert any(f.code == "NON_ASSOCIATIVE_REDUCTION_DRIFT" for f in fail_fp32.findings)

    # BFloat16 has 7 mantissa bits (ULP at 256.0 is 2.0, so 256.0 + 0.75 rounds back to 256.0)
    bf16_fail = invaria.check(
        "precision.reduction_determinism",
        values=[256.0, *([0.75] * 32), -256.0],
        dtype="bfloat16",
        max_rel_drift=1.0e-3,
    )
    assert bf16_fail.verdict == Verdict.FAIL

    empty_rep = invaria.check("precision.reduction_determinism", values=[])
    assert empty_rep.verdict == Verdict.INSUFFICIENT_POWER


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
