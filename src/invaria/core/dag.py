# Copyright 2026 Zuhal Karadavut
# SPDX-License-Identifier: Apache-2.0
"""Declarative content-addressed simulation DAG runner with per-node Invaria verification gates."""

from __future__ import annotations

import hashlib
import json
import math
import time
from collections import OrderedDict, deque
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from invaria.core.models import GateReport, Verdict
from invaria.core.runner import run_single_gate

GateCheckSpec = GateReport | tuple[str, dict[str, Any]]
NodeComputeFn = Callable[[Mapping[str, Any], Mapping[str, Any]], Any]
NodeGateBuilderFn = Callable[[Any], Sequence[GateCheckSpec]]


def _canonical_array_token(arr: np.ndarray[Any, Any]) -> dict[str, Any]:
    """Canonicalize a NumPy array, rejecting NaN/Inf and normalizing -0.0 to +0.0."""
    contig = np.ascontiguousarray(arr)
    if np.issubdtype(contig.dtype, np.floating):
        if not np.all(np.isfinite(contig)):
            raise ValueError("Cannot content-address array containing NaN or Inf values.")
        contig = np.where(contig == 0.0, np.zeros_like(contig), contig)
    elif np.issubdtype(contig.dtype, np.complexfloating):
        if not np.all(np.isfinite(contig)):
            raise ValueError("Cannot content-address complex array containing NaN or Inf values.")
        real_clean = np.where(contig.real == 0.0, 0.0, contig.real)
        imag_clean = np.where(contig.imag == 0.0, 0.0, contig.imag)
        contig = np.ascontiguousarray(real_clean + 1j * imag_clean, dtype=contig.dtype)
    raw_sha = hashlib.sha256(contig.tobytes()).hexdigest()
    return {
        "__ndarray__": True,
        "dtype": str(contig.dtype),
        "shape": list(contig.shape),
        "sha256": raw_sha,
    }


def canonicalize_value(value: Any) -> Any:
    """Recursively normalize config/data structures for deterministic content-addressed hashing."""
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, np.generic):
        return canonicalize_value(value.item())
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"Non-finite float {value!r} cannot be hashed deterministically.")
        return 0.0 if value == 0.0 else value
    if isinstance(value, np.ndarray):
        return _canonical_array_token(value)
    if isinstance(value, Path):
        return {"__path__": value.as_posix()}
    if isinstance(value, Mapping):
        return {str(key): canonicalize_value(value[key]) for key in sorted(value.keys(), key=str)}
    if isinstance(value, (list, tuple)):
        return [canonicalize_value(item) for item in value]
    raise TypeError(f"Unsupported value type for canonical digest: {type(value).__name__}")


def canonical_digest(payload: Any) -> str:
    """Compute a deterministic SHA-256 hex digest over canonicalized parameters and arrays."""
    normalized = canonicalize_value(payload)
    encoded = json.dumps(
        normalized,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


class DAGCache:
    """Bounded LRU content-addressed cache storing verified simulation node outputs."""

    def __init__(self, capacity: int = 256) -> None:
        if capacity <= 0:
            raise ValueError("DAGCache capacity must be positive.")
        self.capacity = capacity
        self._store: OrderedDict[str, tuple[Any, tuple[GateReport, ...]]] = OrderedDict()

    def get(self, digest: str) -> tuple[Any, tuple[GateReport, ...]] | None:
        if digest not in self._store:
            return None
        self._store.move_to_end(digest)
        return self._store[digest]

    def put(self, digest: str, output: Any, gate_reports: tuple[GateReport, ...]) -> None:
        self._store[digest] = (output, gate_reports)
        self._store.move_to_end(digest)
        if len(self._store) > self.capacity:
            self._store.popitem(last=False)

    def __len__(self) -> int:
        return len(self._store)


@dataclass(frozen=True)
class DAGNode:
    """One declarative stage in a physics simulation DAG."""

    name: str
    compute: NodeComputeFn
    depends_on: tuple[str, ...] = ()
    params: dict[str, Any] = field(default_factory=dict)
    gate_builder: NodeGateBuilderFn | None = None


@dataclass(frozen=True)
class DAGNodeRecord:
    """Execution provenance and verification result for a single DAG node."""

    name: str
    wave_index: int
    digest: str
    status: str  # "PASSED" | "FAILED" | "BLOCKED"
    cache_hit: bool
    duration_ms: float
    gate_reports: tuple[GateReport, ...] = ()
    blocked_by: tuple[str, ...] = ()


@dataclass(frozen=True)
class DAGRunReport:
    """Full provenance, wave plan, outputs, and verification verdicts for a DAG run."""

    dag_name: str
    waves: tuple[tuple[str, ...], ...]
    records: tuple[DAGNodeRecord, ...]
    outputs: dict[str, Any]
    verdict: Verdict
    cache_hits: int
    total_duration_ms: float

    def record_for(self, name: str) -> DAGNodeRecord:
        for rec in self.records:
            if rec.name == name:
                return rec
        raise KeyError(f"Unknown node record: {name!r}")


class SimulationDAG:
    """Lazy, content-addressed physics simulation DAG with per-node invariant gates."""

    def __init__(self, name: str, nodes: Sequence[DAGNode] = ()) -> None:
        self.name = name
        self._nodes: dict[str, DAGNode] = {}
        for node in nodes:
            self.add_node(node)

    def add_node(self, node: DAGNode) -> None:
        if not node.name.strip():
            raise ValueError("DAG node name must be non-empty.")
        if node.name in self._nodes:
            raise ValueError(f"Duplicate DAG node name: {node.name!r}")
        if node.name in node.depends_on:
            raise ValueError(f"DAG node {node.name!r} cannot depend on itself.")
        self._nodes[node.name] = node

    def execution_waves(self) -> tuple[tuple[str, ...], ...]:
        """Compute deterministic parallel execution waves via Kahn topological sort."""
        in_degree: dict[str, int] = {name: 0 for name in self._nodes}
        dependents: dict[str, list[str]] = {name: [] for name in self._nodes}

        for name, node in self._nodes.items():
            seen_deps: set[str] = set()
            for dep in node.depends_on:
                if dep not in self._nodes:
                    raise ValueError(f"Unknown prerequisite {dep!r} for DAG node {name!r}")
                if dep in seen_deps:
                    continue
                seen_deps.add(dep)
                dependents[dep].append(name)
                in_degree[name] += 1

        queue: deque[str] = deque(sorted(n for n, deg in in_degree.items() if deg == 0))
        waves: list[tuple[str, ...]] = []
        visited = 0

        while queue:
            wave = tuple(queue)
            queue.clear()
            waves.append(wave)
            visited += len(wave)
            next_ready: list[str] = []
            for finished in wave:
                for nxt in dependents[finished]:
                    in_degree[nxt] -= 1
                    if in_degree[nxt] == 0:
                        next_ready.append(nxt)
            queue.extend(sorted(next_ready))

        if visited != len(self._nodes):
            cycle_nodes = sorted(n for n, deg in in_degree.items() if deg > 0)
            raise ValueError(
                f"Cycle detected in simulation DAG involving: {', '.join(cycle_nodes)}"
            )

        return tuple(waves)

    def run(
        self,
        *,
        cache: DAGCache | None = None,
        base_dir: Path | None = None,
        stop_on_failure: bool = True,
    ) -> DAGRunReport:
        """Execute all waves with canonical content-addressed caching and per-node gates."""
        waves = self.execution_waves()
        resolved_dir = (base_dir or Path.cwd()).resolve()
        t_start = time.perf_counter()

        digests: dict[str, str] = {}
        outputs: dict[str, Any] = {}
        failed_or_blocked: set[str] = set()
        records: list[DAGNodeRecord] = []
        all_gate_reports: list[GateReport] = []
        cache_hits = 0

        for wave_idx, wave in enumerate(waves):
            for name in wave:
                node = self._nodes[name]
                blocking_deps = tuple(dep for dep in node.depends_on if dep in failed_or_blocked)
                if blocking_deps and stop_on_failure:
                    failed_or_blocked.add(name)
                    records.append(
                        DAGNodeRecord(
                            name=name,
                            wave_index=wave_idx,
                            digest="blocked",
                            status="BLOCKED",
                            cache_hit=False,
                            duration_ms=0.0,
                            blocked_by=blocking_deps,
                        )
                    )
                    continue

                parent_digests = {dep: digests[dep] for dep in sorted(set(node.depends_on))}
                node_digest = canonical_digest(
                    {
                        "node": name,
                        "params": node.params,
                        "parents": parent_digests,
                    }
                )
                digests[name] = node_digest

                t_node = time.perf_counter()
                cached = cache.get(node_digest) if cache is not None else None
                if cached is not None:
                    node_out, gate_reports = cached
                    outputs[name] = node_out
                    all_gate_reports.extend(gate_reports)
                    cache_hits += 1
                    records.append(
                        DAGNodeRecord(
                            name=name,
                            wave_index=wave_idx,
                            digest=node_digest,
                            status="PASSED",
                            cache_hit=True,
                            duration_ms=round((time.perf_counter() - t_node) * 1000.0, 3),
                            gate_reports=gate_reports,
                        )
                    )
                    continue

                dep_inputs = {dep: outputs[dep] for dep in node.depends_on}
                node_out = node.compute(dep_inputs, node.params)

                evaluated_gates: list[GateReport] = []
                if node.gate_builder is not None:
                    for item in node.gate_builder(node_out):
                        if isinstance(item, GateReport):
                            evaluated_gates.append(item)
                        else:
                            g_name, g_params = item
                            evaluated_gates.append(run_single_gate(g_name, g_params, resolved_dir))

                gate_tuple = tuple(evaluated_gates)
                all_gate_reports.extend(gate_tuple)
                node_failed = any(rep.verdict.is_blocking for rep in gate_tuple)
                elapsed_ms = round((time.perf_counter() - t_node) * 1000.0, 3)

                if node_failed:
                    failed_or_blocked.add(name)
                    records.append(
                        DAGNodeRecord(
                            name=name,
                            wave_index=wave_idx,
                            digest=node_digest,
                            status="FAILED",
                            cache_hit=False,
                            duration_ms=elapsed_ms,
                            gate_reports=gate_tuple,
                        )
                    )
                else:
                    outputs[name] = node_out
                    if cache is not None:
                        cache.put(node_digest, node_out, gate_tuple)
                    records.append(
                        DAGNodeRecord(
                            name=name,
                            wave_index=wave_idx,
                            digest=node_digest,
                            status="PASSED",
                            cache_hit=False,
                            duration_ms=elapsed_ms,
                            gate_reports=gate_tuple,
                        )
                    )

        verdict = Verdict.PASS
        if any(rec.status in ("FAILED", "BLOCKED") for rec in records):
            verdict = Verdict.FAIL
        elif all_gate_reports:
            for rep in all_gate_reports:
                if rep.verdict.is_blocking:
                    verdict = rep.verdict
                    break

        total_ms = round((time.perf_counter() - t_start) * 1000.0, 3)
        return DAGRunReport(
            dag_name=self.name,
            waves=waves,
            records=tuple(records),
            outputs=outputs,
            verdict=verdict,
            cache_hits=cache_hits,
            total_duration_ms=total_ms,
        )


__all__ = [
    "DAGCache",
    "DAGNode",
    "DAGNodeRecord",
    "DAGRunReport",
    "SimulationDAG",
    "canonical_digest",
    "canonicalize_value",
]
