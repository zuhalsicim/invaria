# Copyright 2026 Zuhal Karadavut
# SPDX-License-Identifier: Apache-2.0
"""Example 05: Exact rational LDL^T Lyapunov SOS -> zero-sorry Lean 4 + PhysDeckTrace v1."""

from __future__ import annotations

import tempfile
from pathlib import Path

import invaria
from invaria.adapters.cps import certify_polynomial_lyapunov
from invaria.adapters.inspect_ai import audit_lean_submission
from invaria.core.models import Verdict


def main() -> int:
    cert = certify_polynomial_lyapunov(
        [[2, 1], [1, 3]],
        [[4, 1], [1, 2]],
        system_name="CoupledDampedOscillator",
        require_strict_v=True,
        require_strict_neg_vdot=True,
    )
    assert cert.verified is True
    assert cert.asymptotically_stable is True
    assert cert.report.verdict == Verdict.PASS

    with tempfile.TemporaryDirectory(prefix="invaria_lean4_example_") as tmp_dir:
        lean_file = Path(tmp_dir) / "CoupledDampedOscillator.lean"
        lean_code = cert.emit_lean4(lean_file)
        lean_audit = audit_lean_submission(lean_file)
        assert lean_audit.verdict == Verdict.PASS
        assert lean_audit.findings == ()

    coupled_suite = invaria.demo("coupled")
    assert coupled_suite.verdict == Verdict.PASS
    permalink = coupled_suite.to_physdeck_permalink()
    assert "#trace=" in permalink

    print(
        f"Lyapunov SOS certificate: {cert.report.verdict.value} "
        f"(backend={cert.v_ldlt.backend}, lean4_lines={len(lean_code.splitlines())})"
    )
    print(f"LeanParanoia audit on emitted .lean proof: {lean_audit.verdict.value}")
    print(f"Coupled PhysDeck permalink ({len(permalink)} chars): {permalink[:96]}...")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
