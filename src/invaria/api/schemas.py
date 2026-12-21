# Copyright 2026 Zuhal Karadavut
# SPDX-License-Identifier: Apache-2.0
"""Request/header helpers, ledger factory, and Prometheus metrics registry."""

from __future__ import annotations

import os
import re
import secrets
import threading
from collections import Counter
from pathlib import Path
from typing import Annotated, Any

from fastapi import Header, HTTPException

from invaria.core.catalog import suggest_gate_names
from invaria.core.models import GateReport, SuiteReport, Verdict
from invaria.core.registry import get_gate, list_gates
from invaria.storage.ledger import (
    AuditLedger,
    PostgresRlsAuditLedger,
    SqliteAuditLedger,
    validate_tenant_id,
)

_TRACEPARENT_RE = re.compile(r"^00-(?!0{32})[0-9a-f]{32}-(?!0{16})[0-9a-f]{16}-[0-9a-f]{2}$")


class _MetricsRegistry:
    """Thread-safe in-memory Prometheus counter store scoped to an application instance."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._runs_by_verdict: Counter[str] = Counter({v.value: 0 for v in Verdict})
        self._gates_by_domain_verdict: Counter[tuple[str, str]] = Counter()

    def observe_gate(self, report: GateReport) -> None:
        with self._lock:
            self._gates_by_domain_verdict[(report.domain, report.verdict.value)] += 1

    def observe_suite(self, report: SuiteReport) -> None:
        with self._lock:
            self._runs_by_verdict[report.verdict.value] += 1
            for gate in report.gates:
                self._gates_by_domain_verdict[(gate.domain, gate.verdict.value)] += 1

    def render_prometheus(self) -> str:
        with self._lock:
            runs_snapshot = dict(sorted(self._runs_by_verdict.items()))
            gates_snapshot = dict(sorted(self._gates_by_domain_verdict.items()))

        lines = [
            "# HELP invaria_runs_total Total verification suite runs grouped by aggregate verdict.",
            "# TYPE invaria_runs_total counter",
        ]
        for verdict, count in runs_snapshot.items():
            lines.append(f'invaria_runs_total{{verdict="{verdict}"}} {count}')

        lines.extend(
            [
                "# HELP invaria_gate_executions_total Total gate executions by domain and verdict.",
                "# TYPE invaria_gate_executions_total counter",
            ]
        )
        for (domain, verdict), count in gates_snapshot.items():
            lines.append(
                f'invaria_gate_executions_total{{domain="{domain}",verdict="{verdict}"}} {count}'
            )
        return "\n".join(lines) + "\n"


def _resolve_traceparent(incoming: str | None) -> str:
    if incoming is not None:
        candidate = incoming.strip().lower()
        if _TRACEPARENT_RE.fullmatch(candidate) is not None:
            return candidate
    return f"00-{secrets.token_hex(16)}-{secrets.token_hex(8)}-01"


def _extract_tenant_id(
    x_tenant_id: Annotated[str, Header(alias="X-Tenant-ID")] = "default",
) -> str:
    try:
        return validate_tenant_id(x_tenant_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


def _build_default_ledger(ledger_path: Path | None) -> AuditLedger:
    if ledger_path is not None:
        return SqliteAuditLedger(ledger_path)
    pg_dsn = os.environ.get("INVARIA_POSTGRES_DSN", "").strip()
    if pg_dsn:
        return PostgresRlsAuditLedger(pg_dsn)
    default_sqlite = Path(
        os.environ.get("INVARIA_LEDGER_PATH", ".invaria-state/audit_ledger.sqlite3")
    )
    return SqliteAuditLedger(default_sqlite)


def _lookup_gate_or_404(gate_name: str) -> Any:
    try:
        return get_gate(gate_name)
    except KeyError as exc:
        all_names = [g.name for g in list_gates()]
        suggestions = suggest_gate_names(gate_name, all_names)
        hint = f" Did you mean: {', '.join(suggestions)}?" if suggestions else ""
        raise HTTPException(
            status_code=404,
            detail=f"Unknown gate '{gate_name}'.{hint}",
        ) from exc
