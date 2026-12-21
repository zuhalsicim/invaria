# Copyright 2026 Zuhal Karadavut
# SPDX-License-Identifier: Apache-2.0
"""Exact rational Frechet-Boole, LDL^T SOS, and VeriCore C11 FFI/CLI bridge tests."""

from __future__ import annotations

from fractions import Fraction
from pathlib import Path

import pytest

from invaria._vericore_bridge import (
    check_frechet_consistency,
    detect_vericore_backend,
    exact_rational_ldlt,
)
from invaria.core.models import Verdict


def test_vericore_bridge_frechet_consistency_ldlt_sos_and_optional_cli_bridge(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Exact rational Frechet conjunction & witness 4-atom joint distribution summing to 1
    ok_fr = check_frechet_consistency(
        (Fraction(3, 5), Fraction(4, 5)),
        (Fraction(7, 10), Fraction(9, 10)),
        p_ab=(Fraction(2, 5), Fraction(3, 5)),
        simplex_intervals=[(0.2, 0.4), (0.3, 0.5), (0.2, 0.4)],
    )
    assert ok_fr.consistent is True
    assert ok_fr.frechet_conjunction_bounds == (Fraction(3, 10), Fraction(4, 5))
    assert ok_fr.witness_joint is not None
    assert sum(ok_fr.witness_joint) == Fraction(1, 1)
    assert all(atom >= 0 for atom in ok_fr.witness_joint)
    assert ok_fr.witness_simplex is not None
    assert sum(ok_fr.witness_simplex) == Fraction(1, 1)

    # Impossible conjunction P(A)=0.4, P(B)=0.5, P(A & B)=0.6 > min(0.4, 0.5)
    bad_fr = check_frechet_consistency(0.4, 0.5, p_ab=0.6)
    assert bad_fr.consistent is False
    assert len(bad_fr.violations) >= 1

    # Rank-deficient decimal PSD [[1.0, 0.2], [0.2, 0.04]] has exact Schur complement 0
    psd_rank1 = exact_rational_ldlt([[1.0, 0.2], [0.2, 0.04]], require_strict_pd=False)
    assert psd_rank1.is_psd is True
    assert psd_rank1.is_strict_pd is False
    assert psd_rank1.d_diag == (Fraction(1, 1), Fraction(0, 1))

    # Indefinite zero-diagonal [[0, 1], [1, 2]] extracts exact rational witness w^T Q w = -1 < 0
    indef_zero = exact_rational_ldlt([[0, 1], [1, 2]])
    assert indef_zero.is_psd is False
    assert indef_zero.violation_witness is not None
    assert indef_zero.violation_quadratic_value == Fraction(-1, 1)

    # Optional external INVARIA_VERICORE_BIN CLI bridge
    mock_cli = tmp_path / "mock_vericore_cli.py"
    mock_cli.write_text(
        (
            "import json, sys\n"
            "_ = sys.stdin.read()\n"
            "sys.stdout.write(json.dumps({\n"
            '  "ok": True,\n'
            '  "command": "ldlt",\n'
            '  "isPsd": True,\n'
            '  "isStrictPd": True,\n'
            '  "lFactor": [["1/1", "0/1"], ["1/2", "1/1"]],\n'
            '  "dDiag": ["2/1", "3/2"],\n'
            '  "violationWitness": None,\n'
            '  "violationQuadraticValue": None,\n'
            '  "reason": "",\n'
            "}))\n"
        ),
        encoding="utf-8",
        newline="\n",
    )
    monkeypatch.setenv("INVARIA_VERICORE_BIN", str(mock_cli))
    detected = detect_vericore_backend()
    assert detected["active_backend"] == "vericore_cli"
    bridged_ldlt = exact_rational_ldlt([[2, 1], [1, 2]], require_strict_pd=True)
    assert bridged_ldlt.is_strict_pd is True
    assert bridged_ldlt.d_diag == (Fraction(2, 1), Fraction(3, 2))
    assert bridged_ldlt.backend == "vericore_cli"


def test_vericore_c_abi_ffi_cli_and_gpu_suballoc_adapter(monkeypatch: pytest.MonkeyPatch) -> None:
    from pathlib import Path

    from invaria._vericore_bridge import check_frechet_consistency, exact_rational_ldlt
    from invaria.adapters.vericore import audit_gpu_suballoc, run_vericore_pipeline

    # Pure-Python fallback mode
    monkeypatch.setenv("INVARIA_VERICORE_DISABLE", "1")
    py_wedge = exact_rational_ldlt([[1, 1], [1, "999999/1000000"]])
    assert py_wedge.backend == "python_fraction"
    assert py_wedge.is_psd is False
    assert py_wedge.violation_quadratic_value is not None
    assert py_wedge.violation_quadratic_value < 0

    py_frechet = check_frechet_consistency("17/20", "17/20", p_ab="4/5")
    assert py_frechet.backend == "python_fraction"
    assert py_frechet.consistent is True

    gpu_ok = audit_gpu_suballoc(enforce_page_guard=True)
    assert gpu_ok.verdict == Verdict.PASS
    assert "#trace=" in gpu_ok.to_physdeck_permalink()

    gpu_bad = audit_gpu_suballoc(enforce_page_guard=False)
    assert gpu_bad.verdict == Verdict.FAIL

    # When sibling VeriCore release artifacts exist locally, verify live C11 ctypes FFI + CLI parity
    monkeypatch.delenv("INVARIA_VERICORE_DISABLE", raising=False)
    vericore_rel = Path(__file__).resolve().parents[3] / "vericore" / "target" / "release"
    dll_candidates = [
        vericore_rel / name
        for name in ("vericore_wasm.dll", "libvericore_wasm.so", "libvericore_wasm.dylib")
        if (vericore_rel / name).is_file()
    ]
    cli_candidates = [
        vericore_rel / name
        for name in ("vericore.exe", "vericore")
        if (vericore_rel / name).is_file()
    ]

    if dll_candidates:
        monkeypatch.setenv("INVARIA_VERICORE_FFI", str(dll_candidates[0]))
        monkeypatch.delenv("INVARIA_VERICORE_BIN", raising=False)
        ffi_wedge = exact_rational_ldlt([[1, 1], [1, "999999/1000000"]])
        assert ffi_wedge.backend == "vericore_ffi"
        assert ffi_wedge.is_psd is False
        assert ffi_wedge.violation_quadratic_value == py_wedge.violation_quadratic_value

        ffi_frechet = check_frechet_consistency("17/20", "17/20", p_ab="4/5")
        assert ffi_frechet.backend == "vericore_ffi"
        assert ffi_frechet.frechet_conjunction_bounds == py_frechet.frechet_conjunction_bounds
        assert ffi_frechet.frechet_disjunction_bounds == py_frechet.frechet_disjunction_bounds

        pipe_rep = run_vericore_pipeline()
        assert pipe_rep.verdict == Verdict.PASS
        assert pipe_rep.metrics["stages_passed"] == 5
        assert pipe_rep.metrics["backend"] == "vericore_ffi"

    if cli_candidates:
        monkeypatch.delenv("INVARIA_VERICORE_FFI", raising=False)
        monkeypatch.setenv("INVARIA_VERICORE_BIN", str(cli_candidates[0]))
        cli_wedge = exact_rational_ldlt([[1, 1], [1, "999999/1000000"]])
        assert cli_wedge.backend == "vericore_cli"
        assert cli_wedge.is_psd is False
        assert cli_wedge.violation_quadratic_value == py_wedge.violation_quadratic_value

        cli_frechet = check_frechet_consistency("17/20", "17/20", p_ab="4/5")
        assert cli_frechet.backend == "vericore_cli"
        assert cli_frechet.frechet_conjunction_bounds == py_frechet.frechet_conjunction_bounds
