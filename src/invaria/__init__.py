# Copyright 2026 Zuhal Karadavut
# SPDX-License-Identifier: Apache-2.0
"""Invaria: Python checks for silent numerical, physical, geometric, and statistical bugs."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from invaria import adapters
from invaria.core.array_io import as_f64_array, preserve_namespace_info
from invaria.core.config import GateInvocationConfig, SuiteManifest
from invaria.core.dag import (
    DAGCache,
    DAGNode,
    DAGNodeRecord,
    DAGRunReport,
    SimulationDAG,
    canonical_digest,
)
from invaria.core.models import (
    INVARIA_VERSION,
    Finding,
    GateReport,
    Severity,
    SuiteReport,
    Verdict,
)
from invaria.core.registry import GateSpec, list_gates
from invaria.core.runner import run_manifest, run_single_gate
from invaria.demo import run_demo_suite

__version__ = INVARIA_VERSION


def check(
    gate_name: str,
    /,
    *,
    base_dir: Path | str | None = None,
    **params: Any,
) -> GateReport:
    """Run one verification gate in a single Python call and return its `GateReport`."""
    resolved_dir = Path(base_dir) if isinstance(base_dir, str) else base_dir
    return run_single_gate(gate_name, dict(params), resolved_dir)


def run(
    manifest: SuiteManifest | Path | str,
    *,
    checkpoint_file: Path | str | None = None,
    resume: bool = True,
) -> SuiteReport:
    """Execute a `SuiteManifest` object or a `TOML` manifest file path with optional resume."""
    if isinstance(manifest, (str, Path)):
        parsed_manifest, base_dir = SuiteManifest.from_toml_file(Path(manifest))
    else:
        parsed_manifest = manifest
        base_dir = None
    resolved_ckpt = Path(checkpoint_file) if checkpoint_file is not None else None
    return run_manifest(
        parsed_manifest,
        base_dir=base_dir,
        checkpoint_file=resolved_ckpt,
        resume=resume,
    )


def demo(mode: str = "passing") -> SuiteReport:
    """Execute a built-in demo suite ('passing', 'showcase_failures', or 'coupled')."""
    return run_demo_suite(mode)


def gates(domain: str | None = None) -> list[GateSpec]:
    """Return all registered gates, optionally filtered by `domain` or gate prefix."""
    specs = list_gates()
    if domain is not None and domain.strip():
        target = domain.strip()
        return [
            spec for spec in specs if spec.domain == target or spec.name.split(".", 1)[0] == target
        ]
    return specs


__all__ = [
    "DAGCache",
    "DAGNode",
    "DAGNodeRecord",
    "DAGRunReport",
    "Finding",
    "GateInvocationConfig",
    "GateReport",
    "GateSpec",
    "Severity",
    "SimulationDAG",
    "SuiteManifest",
    "SuiteReport",
    "Verdict",
    "__version__",
    "adapters",
    "as_f64_array",
    "canonical_digest",
    "check",
    "demo",
    "gates",
    "preserve_namespace_info",
    "run",
]
