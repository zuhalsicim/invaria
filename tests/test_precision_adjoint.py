# Copyright 2026 Zuhal Karadavut
# SPDX-License-Identifier: Apache-2.0
"""Tests for differentiable adjoint gradient precision and horizon audits."""

from __future__ import annotations

import numpy as np

from invaria.core.models import Verdict
from invaria.packs.precision import (
    audit_adjoint_gradient,
    audit_adjoint_horizon_curve,
)


def test_adjoint_gradient_passes_for_ieee_fp32_match() -> None:
    rng = np.random.default_rng(7)
    ref = rng.standard_normal(128)
    cand = ref.astype(np.float32).astype(np.float64)
    report = audit_adjoint_gradient(cand, ref)
    assert report.verdict is Verdict.PASS
    assert report.metrics["sign_flip_frac"] == 0.0
    assert float(report.metrics["cosine_similarity"]) > 0.999999


def test_adjoint_gradient_flags_bf16_sign_flip_collapse() -> None:
    ref = np.linspace(-1.0, 1.0, 128)
    cand = ref.copy()
    # Flip half the active signs (mirrors 500-step Burgers bf16 collapse on Blackwell sm_120).
    cand[::2] = -cand[::2]
    report = audit_adjoint_gradient(cand, ref)
    assert report.verdict is Verdict.FAIL
    codes = {f.code for f in report.findings}
    assert "ADJOINT_SIGN_FLIP_COLLAPSE" in codes
    assert "ADJOINT_COSINE_DRIFT" in codes
    assert "ADJOINT_REL_L2_EXCEEDED" in codes
    assert float(report.metrics["sign_flip_frac"]) >= 0.45


def test_adjoint_gradient_ignores_tiny_zero_noise_for_sign_flips() -> None:
    ref = np.array([1.0, -2.0, 1.0e-12, 0.5])
    cand = np.array([1.0, -2.0, -1.0e-12, 0.5])
    report = audit_adjoint_gradient(cand, ref)
    assert report.verdict is Verdict.PASS
    assert report.metrics["active_coords"] == 3
    assert report.metrics["sign_flip_frac"] == 0.0


def test_adjoint_gradient_rejects_non_finite_and_bad_shape() -> None:
    bad_nan = audit_adjoint_gradient(np.array([1.0, np.nan]), np.array([1.0, 2.0]))
    assert bad_nan.verdict is Verdict.FAIL
    assert bad_nan.findings[0].code == "ADJOINT_NON_FINITE"

    bad_shape = audit_adjoint_gradient(np.array([1.0]), np.array([1.0, 2.0]))
    assert bad_shape.verdict is Verdict.FAIL
    assert bad_shape.findings[0].code == "ADJOINT_INVALID_INPUT"


def test_adjoint_horizon_curve_locates_first_failing_horizon() -> None:
    ref = np.sin(np.linspace(0.1, 3.0, 64))
    t10 = ref * (1.0 + 1e-3)
    t50 = ref.copy()
    t50[:12] = -t50[:12]
    t300 = -ref
    report = audit_adjoint_horizon_curve([(300, t300, ref), (10, t10, ref), (50, t50, ref)])
    assert report.verdict is Verdict.FAIL
    assert report.metrics["max_safe_horizon"] == 10
    assert report.metrics["first_failing_horizon"] == 50

    clean = audit_adjoint_horizon_curve([(10, ref, ref), (50, ref, ref)])
    assert clean.verdict is Verdict.PASS
    assert clean.metrics["max_safe_horizon"] == 50
    assert clean.metrics["first_failing_horizon"] == -1
