# Copyright 2026 Zuhal Karadavut
# SPDX-License-Identifier: Apache-2.0
"""Tests for exact rational CPS Lyapunov -> Lean 4 certificates and Tesseract JVP/VJP audit."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest

from invaria.adapters import (
    audit_lean_submission,
    audit_tesseract_pipeline,
    certify_polynomial_lyapunov,
)
from invaria.core.models import Verdict


def test_cps_lyapunov_certificate_lean4_emission_and_counterexample_physdeck(
    tmp_path: Path,
) -> None:
    cert = certify_polynomial_lyapunov(
        [[2, 1], [1, 3]],
        [[4, 1], [1, 2]],
        system_name="ReactorCore",
        require_strict_v=True,
        require_strict_neg_vdot=True,
    )
    assert cert.verified is True
    assert cert.asymptotically_stable is True
    assert cert.report.verdict == Verdict.PASS

    lean_path = tmp_path / "ReactorCore.lean"
    lean_src = cert.emit_lean4(lean_path)
    assert lean_path.is_file()
    assert "theorem lyapunov_v_sos_nonneg" in lean_src
    assert "theorem lyapunov_neg_vdot_sos_nonneg" in lean_src

    # Verify the emitted Lean 4 certificate passes our own LeanParanoia scanner with 0 findings
    lean_audit = audit_lean_submission(lean_path)
    assert lean_audit.verdict == Verdict.PASS
    assert lean_audit.findings == ()

    # Unstable plant where -dV/dt has a negative Schur pivot -> counterexample witness in PhysDeck
    bad_cert = certify_polynomial_lyapunov(
        [[2, 0], [0, 2]],
        [[1, 3], [3, 2]],
        system_name="UnstablePlant",
    )
    assert bad_cert.verified is False
    assert bad_cert.report.verdict == Verdict.FAIL
    assert bad_cert.violation_witness is not None
    with pytest.raises(ValueError):
        bad_cert.emit_lean4()

    trace_path = tmp_path / "unstable_trace.json"
    bad_trace = bad_cert.to_physdeck_trace(trace_path)
    assert trace_path.is_file()
    assert bad_trace["schema"] == "physdeck.trace.v1"
    assert bad_trace["verdict"] == "FAIL"
    assert "violation_witness_exact" in bad_trace["metrics"]


class _LinearConservativeStage:
    name = "conservative_diffusion"

    def __init__(self, mat: np.ndarray[Any, Any]) -> None:
        self._a = np.asarray(mat, dtype=np.float64)

    def apply(self, x: np.ndarray[Any, Any]) -> np.ndarray[Any, Any]:
        return np.asarray(self._a @ np.asarray(x, dtype=np.float64), dtype=np.float64)

    def jvp(self, _x: np.ndarray[Any, Any], v: np.ndarray[Any, Any]) -> np.ndarray[Any, Any]:
        return np.asarray(self._a @ np.asarray(v, dtype=np.float64), dtype=np.float64)

    def vjp(self, _x: np.ndarray[Any, Any], u: np.ndarray[Any, Any]) -> np.ndarray[Any, Any]:
        return np.asarray(self._a.T @ np.asarray(u, dtype=np.float64), dtype=np.float64)


class _BrokenCustomVjpStage:
    name = "broken_vjp_advection"

    def __init__(self, mat: np.ndarray[Any, Any]) -> None:
        self._a = np.asarray(mat, dtype=np.float64)

    def apply(self, x: np.ndarray[Any, Any]) -> np.ndarray[Any, Any]:
        return np.asarray(self._a @ np.asarray(x, dtype=np.float64), dtype=np.float64)

    def jacobian_vector_product(
        self, _x: np.ndarray[Any, Any], v: np.ndarray[Any, Any]
    ) -> np.ndarray[Any, Any]:
        return np.asarray(self._a @ np.asarray(v, dtype=np.float64), dtype=np.float64)

    def vector_jacobian_product(
        self, _x: np.ndarray[Any, Any], u: np.ndarray[Any, Any]
    ) -> np.ndarray[Any, Any]:
        # Bug: missing transpose (.T omitted on non-symmetric matrix)
        return np.asarray(self._a @ np.asarray(u, dtype=np.float64), dtype=np.float64)


class _C0KinkStage:
    name = "relu_flux_limiter"

    def apply(self, x: np.ndarray[Any, Any]) -> np.ndarray[Any, Any]:
        arr = np.asarray(x, dtype=np.float64)
        return np.where(arr >= 0.0, arr, 0.0)

    def jvp(self, x: np.ndarray[Any, Any], v: np.ndarray[Any, Any]) -> np.ndarray[Any, Any]:
        mask = (np.asarray(x, dtype=np.float64) >= 0.0).astype(np.float64)
        return np.asarray(mask * np.asarray(v, dtype=np.float64), dtype=np.float64)

    def vjp(self, x: np.ndarray[Any, Any], u: np.ndarray[Any, Any]) -> np.ndarray[Any, Any]:
        mask = (np.asarray(x, dtype=np.float64) >= 0.0).astype(np.float64)
        return np.asarray(mask * np.asarray(u, dtype=np.float64), dtype=np.float64)


class _FourArgTesseractDictStage:
    name = "official_4arg_tesseract"

    def apply(self, inputs: dict[str, Any]) -> dict[str, np.ndarray]:
        u = np.asarray(inputs["u"], dtype=np.float64)
        return {"out": 2.0 * u * u}

    def jacobian_vector_product(
        self,
        inputs: dict[str, Any],
        jvp_inputs: list[str],
        jvp_outputs: list[str],
        tangent_vector: dict[str, Any],
    ) -> dict[str, np.ndarray]:
        assert jvp_inputs == ["u"] and jvp_outputs == ["out"]
        u = np.asarray(inputs["u"], dtype=np.float64)
        du = np.asarray(tangent_vector["u"], dtype=np.float64)
        return {"out": 4.0 * u * du}

    def vector_jacobian_product(
        self,
        inputs: dict[str, Any],
        vjp_inputs: list[str],
        vjp_outputs: list[str],
        cotangent_vector: dict[str, Any],
    ) -> dict[str, np.ndarray]:
        assert vjp_inputs == ["u"] and vjp_outputs == ["out"]
        u = np.asarray(inputs["u"], dtype=np.float64)
        dout = np.asarray(cotangent_vector["out"], dtype=np.float64)
        return {"u": 4.0 * u * dout}


def test_tesseract_pipeline_adjoint_duality_kink_and_stage_localization() -> None:
    # Column-stochastic matrix preserves sum(x)
    m_good = np.array([[0.7, 0.2], [0.3, 0.8]], dtype=np.float64)
    s0 = _LinearConservativeStage(m_good)
    s1_bad = _BrokenCustomVjpStage(m_good)

    ok = audit_tesseract_pipeline(
        [s0],
        np.array([1.2, 0.8]),
        conservation_fn=lambda xin, yout: float(np.sum(yout) - np.sum(xin)),
    )
    assert ok.verdict == Verdict.PASS

    # Multi-stage fault localization pinpoints stage index 1 ('broken_vjp_advection')
    bad = audit_tesseract_pipeline([s0, s1_bad], np.array([1.2, 0.8]))
    assert bad.verdict == Verdict.FAIL
    assert bad.metrics["faulty_stage_index"] == 1
    assert bad.metrics["faulty_stage_name"] == "broken_vjp_advection"
    assert any(f.code == "TESSERACT_CUSTOM_ADJOINT_MISMATCH" for f in bad.findings)

    # C0 kink at x = 0 satisfies <JVP(v), u> == <v, VJP(u)> -> HOLD rather than false transpose FAIL
    kink = audit_tesseract_pipeline(_C0KinkStage(), np.array([0.0, 0.0]))
    assert kink.verdict == Verdict.HOLD
    assert any(f.code == "TESSERACT_C0_KINK_DETECTED" for f in kink.findings)

    # Official 4-argument dict-based Tesseract module signature
    dict_ok = audit_tesseract_pipeline(
        _FourArgTesseractDictStage(), {"u": np.array([0.5, -1.2, 2.0])}
    )
    assert dict_ok.verdict == Verdict.PASS
