# Copyright 2026 Zuhal Karadavut
# SPDX-License-Identifier: Apache-2.0
"""Direct Python adapter into VeriCore's 10 Lean-verified safe Rust engines (C11 FFI or CLI)."""

from __future__ import annotations

import time
from typing import Any

from invaria._vericore_bridge import detect_vericore_backend, invoke_vericore_protocol
from invaria.core.models import Finding, GateReport, Severity, Verdict


def invoke_vericore_domain(domain: str, *args: str) -> dict[str, Any]:
    """Invoke any VeriCore Rust domain over C11 FFI or `vericore invoke` CLI."""
    resp = invoke_vericore_protocol(domain, *args)
    if resp is None:
        info = detect_vericore_backend()
        raise RuntimeError(
            "VeriCore native library or CLI not configured; set INVARIA_VERICORE_FFI to "
            "vericore_wasm.dll / libvericore_wasm.so / libvericore_wasm.dylib or "
            f"INVARIA_VERICORE_BIN to vericore (active={info['active_backend']})."
        )
    return resp


def audit_gpu_suballoc(
    specs: str = "linear:2048,optimal:2048,linear:4096,optimal:8192",
    *,
    granularity: int = 4096,
    enforce_page_guard: bool = True,
) -> GateReport:
    """Audit Vulkan `bufferImageGranularity` page separation via VeriCore Rust or fallback."""
    t0 = time.perf_counter()
    resp = invoke_vericore_protocol(
        "gpu_alloc",
        str(granularity),
        "1" if enforce_page_guard else "0",
        specs,
    )
    findings: list[Finding] = []
    if resp is not None and resp.get("ok") is True:
        ver_info = resp.get("verified", {})
        naive_info = resp.get("naive", {})
        ver_conflicts = int(ver_info.get("pageConflicts", 0))
        naive_conflicts = int(naive_info.get("pageConflicts", 0))
        coalesced = bool(ver_info.get("coalescedToSingleBlock", True))
        backend = str(resp.get("_transport", "vericore_ffi"))
    else:
        backend = "python_fallback"
        if granularity <= 0 or (granularity & (granularity - 1)) != 0:
            raise ValueError(f"granularity must be a positive power of two, got {granularity}.")
        cursor = 0
        last_kind: str | None = None
        last_page: int | None = None
        ver_conflicts = 0
        naive_conflicts = 0
        naive_cursor = 0
        naive_last_kind: str | None = None
        naive_last_page: int | None = None
        for token in specs.split(","):
            kind_raw, size_raw = token.strip().split(":", 1)
            kind = kind_raw.strip().lower()
            size = int(size_raw.strip())
            n_start_page = naive_cursor // granularity
            if (
                naive_last_kind is not None
                and naive_last_kind != kind
                and naive_last_page == n_start_page
            ):
                naive_conflicts += 1
            naive_last_kind = kind
            naive_last_page = (naive_cursor + max(size - 1, 0)) // granularity
            naive_cursor += size

            if enforce_page_guard and last_kind is not None and last_kind != kind:
                cur_page = cursor // granularity
                if last_page == cur_page:
                    cursor = (cur_page + 1) * granularity
            v_start_page = cursor // granularity
            if last_kind is not None and last_kind != kind and last_page == v_start_page:
                ver_conflicts += 1
            last_kind = kind
            last_page = (cursor + max(size - 1, 0)) // granularity
            cursor += size
        coalesced = True

    if ver_conflicts > 0 or not coalesced:
        verdict = Verdict.FAIL
        findings.append(
            Finding(
                code="VC_GPU_PAGE_ALIASING",
                severity=Severity.ERROR,
                message=(
                    f"Detected {ver_conflicts} linear/optimal page conflict(s) at "
                    f"bufferImageGranularity={granularity} B."
                ),
                remediation=(
                    "Enforce bufferImageGranularity page alignment between adjacent "
                    "linear and optimal allocations."
                ),
            )
        )
    else:
        verdict = Verdict.PASS

    dur_ms = (time.perf_counter() - t0) * 1000.0
    return GateReport(
        gate_name="vericore.gpu_alloc",
        domain="geometry_quantum",
        verdict=verdict,
        summary=(
            f"Vulkan bufferImageGranularity={granularity} B check ({backend}): "
            f"checked_conflicts={ver_conflicts}, unchecked_conflicts={naive_conflicts}."
        ),
        metrics={
            "granularity_bytes": granularity,
            "verified_page_conflicts": ver_conflicts,
            "unchecked_page_conflicts": naive_conflicts,
            "coalesced_single_block": coalesced,
            "backend": backend,
        },
        findings=tuple(findings),
        duration_ms=dur_ms,
    )


def run_vericore_pipeline() -> GateReport:
    """Execute VeriCore's 5-stage cross-domain `IFC -> SQL -> CPS -> VirtIO -> SHA-256` pipeline."""
    t0 = time.perf_counter()
    resp = invoke_vericore_protocol("pipeline")
    dur_ms = (time.perf_counter() - t0) * 1000.0
    if resp is not None and resp.get("ok") is True:
        ver = resp.get("verified", {})
        naive = resp.get("naive", {})
        passed = int(ver.get("stagesPassed", 0))
        bypassed = int(naive.get("stagesBypassed", 0))
        merkle = str(resp.get("merkleRootSha256", ""))
        backend = str(resp.get("_transport", "vericore_ffi"))
        verdict = Verdict.PASS if passed == 5 else Verdict.FAIL
        return GateReport(
            gate_name="vericore.pipeline",
            domain="agent_data_safety",
            verdict=verdict,
            summary=(
                f"VeriCore 5-stage pipeline ({backend}): {passed}/5 stages sealed "
                f"(naive bypassed {bypassed}), Merkle={merkle[:16]}."
            ),
            metrics={
                "stages_passed": passed,
                "naive_stages_bypassed": bypassed,
                "merkle_root_sha256": merkle,
                "backend": backend,
            },
            findings=(),
            duration_ms=dur_ms,
        )
    return GateReport(
        gate_name="vericore.pipeline",
        domain="agent_data_safety",
        verdict=Verdict.HOLD,
        summary=(
            "VeriCore native library or CLI not attached; "
            "set INVARIA_VERICORE_FFI or INVARIA_VERICORE_BIN."
        ),
        metrics={"stages_passed": 0, "backend": "python_fraction"},
        findings=(),
        duration_ms=dur_ms,
    )
