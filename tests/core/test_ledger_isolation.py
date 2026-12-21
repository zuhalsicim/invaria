# Copyright 2026 Zuhal Karadavut
# SPDX-License-Identifier: Apache-2.0
"""Multi-tenant isolation, PostgreSQL RLS, and SHA-256 tamper-detection tests."""

from __future__ import annotations

import sqlite3
import sys
import types
from pathlib import Path
from typing import Any

import pytest

from invaria.core.models import Finding, GateReport, Severity, SuiteReport, Verdict
from invaria.storage.ledger import (
    GENESIS_HASH,
    PostgresRlsAuditLedger,
    SqliteAuditLedger,
    validate_tenant_id,
)


def _make_report(
    run_id: str,
    tenant_id: str,
    *,
    suite_name: str = "ledger-test-suite",
    verdict: Verdict = Verdict.PASS,
) -> SuiteReport:
    findings = (
        (
            Finding(
                code="SYNTHETIC_FAILURE",
                severity=Severity.ERROR,
                message="Synthetic failure finding for audit ledger verification.",
                subject="state",
            ),
        )
        if verdict == Verdict.FAIL
        else ()
    )
    gate = GateReport(
        gate_name="precision.float32_stagnation",
        domain="precision",
        verdict=verdict,
        summary=f"Synthetic {verdict.value} gate report.",
        metrics={"sample_metric": 1.0},
        findings=findings,
        duration_ms=1.25,
    )
    return SuiteReport(
        suite_name=suite_name,
        tenant_id=tenant_id,
        run_id=run_id,
        verdict=verdict,
        gates=(gate,),
        total_duration_ms=1.25,
    )


ADVERSARIAL_INVALID_TENANT_IDS: list[str] = [
    "",
    " ",
    "a" * 65,
    "tenant alpha",
    "tenant_alpha\n",
    "\ntenant_alpha",
    "tenant_alpha\r\n",
    "tenant/alpha",
    "../tenant_alpha",
    "..\\tenant_alpha",
    "tenant.alpha",
    "tenant:alpha",
    "tenant$alpha",
    "tenant@alpha",
    "tenant*alpha",
    "tenant%alpha",
    "tenant\x00alpha",
    "' OR '1'='1",
    "tenant_alpha' OR 1=1 --",
    "tenant_alpha; DROP TABLE invaria_runs;--",
    '" OR ""="',
    "tëst_non_ascii",
    "tenant_αλφα",
    "CURRENT_USER",
    "app.tenant_id",
]


def test_cross_tenant_isolation_and_hash_chain(tmp_path: Path) -> None:
    ledger = SqliteAuditLedger(tmp_path / "ledger.sqlite3")

    alpha_r1 = ledger.append_run(
        _make_report("run_alpha_001", "tenant_alpha", verdict=Verdict.PASS)
    )
    beta_r1 = ledger.append_run(_make_report("run_beta_001", "tenant_beta", verdict=Verdict.FAIL))
    alpha_r2 = ledger.append_run(
        _make_report("run_alpha_002", "tenant_alpha", verdict=Verdict.HOLD)
    )
    beta_r2 = ledger.append_run(_make_report("run_beta_002", "tenant_beta", verdict=Verdict.PASS))
    shared_alpha = ledger.append_run(
        _make_report("run_shared_id", "tenant_alpha", suite_name="alpha-only", verdict=Verdict.PASS)
    )
    shared_beta = ledger.append_run(
        _make_report("run_shared_id", "tenant_beta", suite_name="beta-only", verdict=Verdict.FAIL)
    )

    assert alpha_r1.prev_hash == GENESIS_HASH
    assert beta_r1.prev_hash == GENESIS_HASH
    assert alpha_r2.prev_hash == alpha_r1.entry_hash
    assert beta_r2.prev_hash == beta_r1.entry_hash
    assert shared_alpha.prev_hash == alpha_r2.entry_hash
    assert shared_beta.prev_hash == beta_r2.entry_hash

    assert ledger.verify_chain("tenant_alpha") is True
    assert ledger.verify_chain("tenant_beta") is True
    assert ledger.verify_chain("tenant_gamma_empty") is True

    alpha_runs = ledger.list_runs("tenant_alpha")
    beta_runs = ledger.list_runs("tenant_beta")
    gamma_runs = ledger.list_runs("tenant_gamma_empty")

    assert [r.run_id for r in alpha_runs] == ["run_shared_id", "run_alpha_002", "run_alpha_001"]
    assert all(r.tenant_id == "tenant_alpha" for r in alpha_runs)
    assert [r.run_id for r in beta_runs] == ["run_shared_id", "run_beta_002", "run_beta_001"]
    assert all(r.tenant_id == "tenant_beta" for r in beta_runs)
    assert gamma_runs == []

    # Cross-tenant get_run probes must strictly return None
    assert ledger.get_run("tenant_alpha", "run_beta_001") is None
    assert ledger.get_run("tenant_alpha", "run_beta_002") is None
    assert ledger.get_run("tenant_beta", "run_alpha_001") is None
    assert ledger.get_run("tenant_beta", "run_alpha_002") is None
    assert ledger.get_run("tenant_gamma_empty", "run_alpha_001") is None
    assert ledger.get_run("tenant_gamma_empty", "run_beta_001") is None

    # Colliding run_id across tenants remains strictly partitioned
    fetched_alpha_shared = ledger.get_run("tenant_alpha", "run_shared_id")
    fetched_beta_shared = ledger.get_run("tenant_beta", "run_shared_id")
    assert fetched_alpha_shared is not None
    assert fetched_beta_shared is not None
    assert fetched_alpha_shared.suite_name == "alpha-only"
    assert fetched_alpha_shared.verdict == Verdict.PASS
    assert fetched_beta_shared.suite_name == "beta-only"
    assert fetched_beta_shared.verdict == Verdict.FAIL


@pytest.mark.parametrize("bad_tenant", ADVERSARIAL_INVALID_TENANT_IDS)
def test_invalid_and_adversarial_tenant_ids_rejected(tmp_path: Path, bad_tenant: str) -> None:
    # Exclude valid ASCII alphanumeric identifier "CURRENT_USER" from regex rejection check
    if bad_tenant == "CURRENT_USER":
        assert validate_tenant_id(bad_tenant) == "CURRENT_USER"
        return

    ledger = SqliteAuditLedger(tmp_path / "validation.sqlite3")
    sample = _make_report("run_001", "tenant_alpha")

    with pytest.raises(ValueError, match="Invalid tenant_id"):
        validate_tenant_id(bad_tenant)
    with pytest.raises(ValueError, match="Invalid tenant_id"):
        ledger.append_run(sample, tenant_id=bad_tenant)
    with pytest.raises(ValueError, match="Invalid tenant_id"):
        ledger.get_run(bad_tenant, "run_001")
    with pytest.raises(ValueError, match="Invalid tenant_id"):
        ledger.list_runs(bad_tenant)
    with pytest.raises(ValueError, match="Invalid tenant_id"):
        ledger.verify_chain(bad_tenant)


def test_sqlite_json_row_mutation_breaks_verify_chain(tmp_path: Path) -> None:
    db_file = tmp_path / "tamper.sqlite3"
    ledger = SqliteAuditLedger(db_file)

    ledger.append_run(_make_report("run_a1", "tenant_alpha", verdict=Verdict.PASS))
    ledger.append_run(_make_report("run_a2", "tenant_alpha", verdict=Verdict.FAIL))
    ledger.append_run(_make_report("run_a3", "tenant_alpha", verdict=Verdict.PASS))
    ledger.append_run(_make_report("run_b1", "tenant_beta", verdict=Verdict.PASS))

    assert ledger.verify_chain("tenant_alpha") is True
    assert ledger.verify_chain("tenant_beta") is True

    # Tamper directly with the stored SQLite JSON payload on run_a2 (flipping FAIL -> PASS)
    with sqlite3.connect(str(db_file)) as conn:
        conn.execute(
            """
            UPDATE invaria_runs
            SET report_json = REPLACE(report_json, '"FAIL"', '"PASS"'),
                verdict = 'PASS'
            WHERE tenant_id = 'tenant_alpha' AND run_id = 'run_a2'
            """
        )
        conn.commit()

    assert ledger.verify_chain("tenant_alpha") is False
    # Untouched tenant_beta chain remains valid
    assert ledger.verify_chain("tenant_beta") is True


def test_postgres_rls_ledger_sets_local_tenant_in_every_transaction(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    executed_statements: list[tuple[str, Any]] = []
    stored_rows: list[tuple[str, str, str, str, str, str, str, str]] = []

    class FakeCursor:
        def __init__(self) -> None:
            self._results: list[tuple[Any, ...]] = []

        def __enter__(self) -> FakeCursor:
            return self

        def __exit__(self, *_args: object) -> None:
            return None

        def execute(self, query: Any, params: Any = None) -> None:
            q_str = str(query).strip()
            executed_statements.append((q_str, params))
            if "SELECT entry_hash" in q_str:
                tenant = params[0]
                matching = [r for r in stored_rows if r[1] == tenant]
                self._results = [(matching[-1][6],)] if matching else []
            elif "INSERT INTO invaria_runs" in q_str:
                stored_rows.append(tuple(str(p) for p in params))  # type: ignore[arg-type]
                self._results = []
            elif "WHERE tenant_id = %s AND run_id = %s" in q_str:
                tenant, rid = params
                self._results = [r for r in stored_rows if r[1] == tenant and r[0] == rid]
            elif "ORDER BY seq ASC" in q_str:
                tenant = params[0]
                self._results = [r[:7] for r in stored_rows if r[1] == tenant]
            elif "ORDER BY seq DESC" in q_str:
                tenant = params[0]
                self._results = list(reversed([r for r in stored_rows if r[1] == tenant]))

        def fetchone(self) -> tuple[Any, ...] | None:
            return self._results[0] if self._results else None

        def fetchall(self) -> list[tuple[Any, ...]]:
            return list(self._results)

    class FakeTx:
        def __enter__(self) -> FakeTx:
            return self

        def __exit__(self, *_args: object) -> None:
            return None

    class FakeConn:
        def __enter__(self) -> FakeConn:
            return self

        def __exit__(self, *_args: object) -> None:
            return None

        def transaction(self) -> FakeTx:
            return FakeTx()

        def cursor(self) -> FakeCursor:
            return FakeCursor()

    fake_psycopg = types.ModuleType("psycopg")
    fake_psycopg.connect = lambda _dsn: FakeConn()  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "psycopg", fake_psycopg)

    pg_ledger = PostgresRlsAuditLedger("postgresql://invaria:secret@localhost:5432/invaria")
    rec = pg_ledger.append_run(_make_report("pg_run_1", "tenant_alpha"))
    assert rec.prev_hash == GENESIS_HASH
    assert pg_ledger.get_run("tenant_alpha", "pg_run_1") is not None
    assert pg_ledger.get_run("tenant_beta", "pg_run_1") is None
    assert len(pg_ledger.list_runs("tenant_alpha")) == 1
    assert pg_ledger.verify_chain("tenant_alpha") is True

    set_local_calls = [(q, p) for (q, p) in executed_statements if "SET LOCAL app.tenant_id" in q]
    assert len(set_local_calls) == 5
    assert set_local_calls[0] == ("SET LOCAL app.tenant_id = %s", ("tenant_alpha",))
    assert set_local_calls[2] == ("SET LOCAL app.tenant_id = %s", ("tenant_beta",))


def test_ledger_detects_payload_verdict_and_prev_hash_tampering(tmp_path: Path) -> None:
    db_path = tmp_path / "chain_audit.sqlite3"
    ledger = SqliteAuditLedger(db_path)

    def _mk(rid: str, tenant: str) -> SuiteReport:
        g = GateReport(
            gate_name="precision.float32_stagnation",
            domain="precision",
            verdict=Verdict.PASS,
            summary="ok",
            metrics={"m": 1.0},
        )
        return SuiteReport(
            suite_name="s", tenant_id=tenant, run_id=rid, verdict=Verdict.PASS, gates=(g,)
        )

    ledger.append_run(_mk("r1", "tenant_a"))
    ledger.append_run(_mk("r2", "tenant_a"))
    ledger.append_run(_mk("r1", "tenant_b"))
    assert ledger.verify_chain("tenant_a") is True
    assert ledger.verify_chain("tenant_b") is True

    # 1. Tamper prev_hash alone on r2 -> breaks tenant_a, leaves tenant_b valid
    with sqlite3.connect(str(db_path)) as conn:
        orig_prev = conn.execute(
            "SELECT prev_hash FROM invaria_runs WHERE tenant_id='tenant_a' AND run_id='r2'"
        ).fetchone()[0]
        conn.execute(
            "UPDATE invaria_runs SET prev_hash = ? WHERE tenant_id='tenant_a' AND run_id='r2'",
            (GENESIS_HASH,),
        )
        conn.commit()
    assert ledger.verify_chain("tenant_a") is False
    assert ledger.verify_chain("tenant_b") is True

    # Restore prev_hash and tamper verdict column alone
    with sqlite3.connect(str(db_path)) as conn:
        conn.execute(
            "UPDATE invaria_runs SET prev_hash = ?, verdict = 'FAIL' "
            "WHERE tenant_id='tenant_a' AND run_id='r2'",
            (orig_prev,),
        )
        conn.commit()
    assert ledger.verify_chain("tenant_a") is False

    # Restore verdict and tamper report_json whitespace/payload
    with sqlite3.connect(str(db_path)) as conn:
        conn.execute(
            "UPDATE invaria_runs SET verdict = 'PASS', report_json = report_json || ' ' "
            "WHERE tenant_id='tenant_a' AND run_id='r2'"
        )
        conn.commit()
    assert ledger.verify_chain("tenant_a") is False
    assert ledger.verify_chain("tenant_b") is True

    # Verify NaN metrics cannot be serialized into canonical ledger JSON
    nan_gate = GateReport(
        gate_name="precision.float32_stagnation",
        domain="precision",
        verdict=Verdict.FAIL,
        summary="bad",
        metrics={"bad": float("nan")},
    )
    nan_suite = SuiteReport(
        suite_name="s",
        tenant_id="tenant_a",
        run_id="r_nan",
        verdict=Verdict.FAIL,
        gates=(nan_gate,),
    )
    with pytest.raises(ValueError):
        ledger.append_run(nan_suite)
