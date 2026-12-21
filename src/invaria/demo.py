# Copyright 2026 Zuhal Karadavut
# SPDX-License-Identifier: Apache-2.0
"""Built-in 6-domain 22-gate passing, silent-failure, and coupled demonstration suites."""

from __future__ import annotations

import time

from invaria._demo_presets import (
    _build_coupled_gate_steps,
    _build_passing_steps,
    _build_showcase_failure_steps,
)
from invaria._vericore_bridge import check_frechet_consistency
from invaria.adapters.cps import certify_polynomial_lyapunov
from invaria.core.config import SuiteManifest
from invaria.core.models import GateReport, SuiteReport, Verdict
from invaria.core.runner import run_manifest


def build_demo_manifest(mode: str = "passing") -> SuiteManifest:
    """Builds a validated demo SuiteManifest ('passing', 'showcase_failures', or 'coupled')."""
    normalized = mode.strip().lower()
    if normalized == "passing":
        return SuiteManifest(
            suite_name="invaria-6-domain-passing-baseline",
            tenant_id="default",
            steps=_build_passing_steps(),
        )
    if normalized == "showcase_failures":
        return SuiteManifest(
            suite_name="invaria-silent-bug-showcase",
            tenant_id="default",
            steps=_build_showcase_failure_steps(),
        )
    if normalized == "coupled":
        return SuiteManifest(
            suite_name="invaria-coupled-vericore-physdeck-showcase",
            tenant_id="default",
            steps=_build_coupled_gate_steps(),
        )
    raise ValueError(
        f"Unsupported demo mode '{mode}'. Expected 'passing', 'showcase_failures', or 'coupled'."
    )


def run_demo_suite(
    mode: str = "passing",
    *,
    tenant_id: str = "default",
    run_id: str | None = None,
) -> SuiteReport:
    """Execute 'passing', 'showcase_failures', or closed-loop 'coupled' verification showcase."""
    normalized = mode.strip().lower()
    manifest = build_demo_manifest(normalized).model_copy(update={"tenant_id": tenant_id})
    base_suite = run_manifest(manifest, run_id=run_id)
    if normalized != "coupled":
        return base_suite

    t0 = time.perf_counter()
    lyap = certify_polynomial_lyapunov(
        [[2, 1], [1, 3]],
        [[4, 1], [1, 2]],
        system_name="CoupledDampedOscillator",
        require_strict_v=True,
        require_strict_neg_vdot=True,
    )
    lean4_proof = lyap.emit_lean4()
    frechet = check_frechet_consistency(
        (0.60, 0.80),
        (0.70, 0.90),
        p_ab=(0.35, 0.65),
    )
    bridge_ms = round((time.perf_counter() - t0) * 1000.0, 3)

    vericore_ok = lyap.verified and frechet.consistent and "sorry" not in lean4_proof
    vericore_report = GateReport(
        gate_name="vericore.exact_rational_sos_frechet",
        domain="physics_sim",
        verdict=Verdict.PASS if vericore_ok else Verdict.FAIL,
        summary=(
            f"Exact rational LDL^T SOS (Lean 4 lines={len(lean4_proof.splitlines())}) "
            f"and Frechet-Boole interval consistency verified ({lyap.v_ldlt.backend})."
        ),
        metrics={
            "lyapunov_verified": lyap.verified,
            "asymptotically_stable": lyap.asymptotically_stable,
            "lean4_certificate_lines": len(lean4_proof.splitlines()),
            "frechet_consistent": frechet.consistent,
            "vericore_backend": lyap.v_ldlt.backend,
        },
        duration_ms=bridge_ms,
    )

    t1 = time.perf_counter()
    interim_gates = (*base_suite.gates, vericore_report)
    interim_suite = base_suite.model_copy(
        update={
            "gates": interim_gates,
            "verdict": SuiteReport.aggregate_verdict(interim_gates),
        }
    )
    trace_payload = interim_suite.to_physdeck_trace()
    permalink = interim_suite.to_physdeck_permalink()
    trace_ms = round((time.perf_counter() - t1) * 1000.0, 3)

    trace_ok = (
        trace_payload.get("schema") == "physdeck.trace.v1"
        and len(trace_payload.get("frames", [])) == len(interim_gates)
        and "#trace=" in permalink
    )
    physdeck_report = GateReport(
        gate_name="physdeck.trace_v1_export",
        domain="physics_sim",
        verdict=Verdict.PASS if trace_ok else Verdict.FAIL,
        summary=(
            f"Exported physdeck.trace.v1 bundle ({len(trace_payload['frames'])} frames, "
            f"permalink_chars={len(permalink)})."
        ),
        metrics={
            "schema": str(trace_payload["schema"]),
            "frame_count": len(trace_payload["frames"]),
            "permalink_chars": len(permalink),
        },
        duration_ms=trace_ms,
    )

    all_gates = (*interim_gates, physdeck_report)
    return base_suite.model_copy(
        update={
            "gates": all_gates,
            "verdict": SuiteReport.aggregate_verdict(all_gates),
            "total_duration_ms": round(base_suite.total_duration_ms + bridge_ms + trace_ms, 3),
        }
    )
