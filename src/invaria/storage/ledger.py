# Copyright 2026 Zuhal Karadavut
# SPDX-License-Identifier: Apache-2.0
"""Tamper-evident SHA-256 hash-chained audit ledger with strict tenant isolation."""

from __future__ import annotations

import hashlib
import hmac
import importlib
import json
import re
import sqlite3
from contextlib import closing
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Protocol

from pydantic import BaseModel, ConfigDict

from invaria.core.models import SuiteReport, Verdict

GENESIS_HASH: str = "0" * 64
_TENANT_RE = re.compile(r"[a-zA-Z0-9_-]{1,64}", flags=re.ASCII)


def validate_tenant_id(tenant_id: str) -> str:
    """Validates `tenant_id` against `^[a-zA-Z0-9_-]{1,64}$` (ASCII full match)."""
    if not isinstance(tenant_id, str) or _TENANT_RE.fullmatch(tenant_id) is None:
        raise ValueError(
            "Invalid tenant_id: must match ^[a-zA-Z0-9_-]{1,64}$ with ASCII characters only."
        )
    return tenant_id


def canonicalize_report_json(payload: dict[str, Any]) -> str:
    """Serializes a SuiteReport JSON dict deterministically for cryptographic hashing."""
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)


def compute_entry_hash(
    prev_hash: str,
    tenant_id: str,
    run_id: str,
    canonical_report_json: str,
) -> str:
    """Computes `SHA256(prev_hash || tenant_id || run_id || canonical_report_json)`."""
    material = f"{prev_hash}|{tenant_id}|{run_id}|{canonical_report_json}"
    return hashlib.sha256(material.encode("utf-8")).hexdigest()


class LedgerRecord(BaseModel):
    """Immutable stored audit ledger record with SHA-256 hash-chain links."""

    model_config = ConfigDict(frozen=True)

    run_id: str
    tenant_id: str
    suite_name: str
    verdict: Verdict
    report: SuiteReport
    prev_hash: str
    entry_hash: str
    created_at: str

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "tenant_id": self.tenant_id,
            "suite_name": self.suite_name,
            "verdict": self.verdict.value,
            "gate_count": len(self.report.gates),
            "total_duration_ms": self.report.total_duration_ms,
            "prev_hash": self.prev_hash,
            "entry_hash": self.entry_hash,
            "created_at": self.created_at,
        }


class AuditLedger(Protocol):
    """Protocol for tenant-isolated, tamper-evident verification run ledgers."""

    def append_run(
        self,
        report: SuiteReport,
        *,
        tenant_id: str | None = None,
    ) -> LedgerRecord: ...

    def get_run(self, tenant_id: str, run_id: str) -> LedgerRecord | None: ...

    def list_runs(self, tenant_id: str, *, limit: int = 100) -> list[LedgerRecord]: ...

    def verify_chain(self, tenant_id: str) -> bool: ...


def _verify_ordered_rows(
    tenant_id: str,
    rows: list[tuple[str, str, str, str, Any, str, str]],
    *,
    strict_raw_text: bool,
) -> bool:
    """Verifies chain links, canonical report hash, and column integrity across ordered rows."""
    expected_prev = GENESIS_HASH
    for (
        row_run_id,
        row_tenant_id,
        row_suite_name,
        row_verdict,
        raw_report,
        row_prev_hash,
        row_entry_hash,
    ) in rows:
        if row_tenant_id != tenant_id:
            return False
        if not hmac.compare_digest(row_prev_hash.strip(), expected_prev):
            return False
        try:
            if isinstance(raw_report, str):
                parsed = json.loads(raw_report)
            elif isinstance(raw_report, dict):
                parsed = raw_report
            else:
                return False
            if not isinstance(parsed, dict):
                return False
            SuiteReport.model_validate(parsed)
        except Exception:
            return False

        if (
            parsed.get("run_id") != row_run_id
            or parsed.get("tenant_id") != tenant_id
            or parsed.get("suite_name") != row_suite_name
            or parsed.get("verdict") != row_verdict
        ):
            return False

        canonical = canonicalize_report_json(parsed)
        if strict_raw_text and isinstance(raw_report, str) and raw_report != canonical:
            return False

        recomputed = compute_entry_hash(expected_prev, tenant_id, row_run_id, canonical)
        clean_entry_hash = row_entry_hash.strip()
        if not hmac.compare_digest(clean_entry_hash, recomputed):
            return False
        expected_prev = clean_entry_hash

    return True


class SqliteAuditLedger:
    """Zero-dependency SQLite audit ledger with per-tenant SHA-256 hash chaining."""

    def __init__(self, db_path: Path) -> None:
        self._db_path = db_path
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    @property
    def db_path(self) -> Path:
        return self._db_path

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self._db_path), timeout=5.0)
        conn.execute("PRAGMA synchronous=NORMAL;")
        conn.execute("PRAGMA busy_timeout=5000;")
        conn.execute("PRAGMA foreign_keys=ON;")
        return conn

    def _init_schema(self) -> None:
        with closing(sqlite3.connect(str(self._db_path), timeout=5.0)) as conn:
            conn.execute("PRAGMA journal_mode=WAL;")
            conn.execute("PRAGMA synchronous=NORMAL;")
            conn.execute("PRAGMA busy_timeout=5000;")
            conn.execute("PRAGMA foreign_keys=ON;")
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS invaria_runs (
                    seq INTEGER PRIMARY KEY AUTOINCREMENT,
                    run_id TEXT NOT NULL,
                    tenant_id TEXT NOT NULL,
                    suite_name TEXT NOT NULL,
                    verdict TEXT NOT NULL,
                    report_json TEXT NOT NULL,
                    prev_hash TEXT NOT NULL,
                    entry_hash TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    UNIQUE (tenant_id, run_id)
                )
                """
            )
            conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_invaria_runs_tenant_seq
                ON invaria_runs (tenant_id, seq ASC)
                """
            )
            conn.commit()

    def append_run(
        self,
        report: SuiteReport,
        *,
        tenant_id: str | None = None,
    ) -> LedgerRecord:
        valid_tenant = validate_tenant_id(tenant_id if tenant_id is not None else report.tenant_id)
        bound_report = (
            report
            if report.tenant_id == valid_tenant
            else report.model_copy(update={"tenant_id": valid_tenant})
        )
        canonical_json = canonicalize_report_json(bound_report.model_dump(mode="json"))
        created_at = datetime.now(UTC).isoformat()

        with closing(self._connect()) as conn:
            try:
                conn.execute("BEGIN IMMEDIATE")
                cur = conn.execute(
                    "SELECT entry_hash FROM invaria_runs "
                    "WHERE tenant_id = ? ORDER BY seq DESC LIMIT 1",
                    (valid_tenant,),
                )
                last_row = cur.fetchone()
                prev_hash = str(last_row[0]) if last_row is not None else GENESIS_HASH
                entry_hash = compute_entry_hash(
                    prev_hash,
                    valid_tenant,
                    bound_report.run_id,
                    canonical_json,
                )
                conn.execute(
                    """
                    INSERT INTO invaria_runs (
                        run_id, tenant_id, suite_name, verdict,
                        report_json, prev_hash, entry_hash, created_at
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        bound_report.run_id,
                        valid_tenant,
                        bound_report.suite_name,
                        bound_report.verdict.value,
                        canonical_json,
                        prev_hash,
                        entry_hash,
                        created_at,
                    ),
                )
                conn.commit()
            except Exception:
                conn.rollback()
                raise

        return LedgerRecord(
            run_id=bound_report.run_id,
            tenant_id=valid_tenant,
            suite_name=bound_report.suite_name,
            verdict=bound_report.verdict,
            report=bound_report,
            prev_hash=prev_hash,
            entry_hash=entry_hash,
            created_at=created_at,
        )

    def get_run(self, tenant_id: str, run_id: str) -> LedgerRecord | None:
        valid_tenant = validate_tenant_id(tenant_id)
        with closing(self._connect()) as conn:
            cur = conn.execute(
                """
                SELECT run_id, tenant_id, suite_name, verdict,
                       report_json, prev_hash, entry_hash, created_at
                FROM invaria_runs
                WHERE tenant_id = ? AND run_id = ?
                """,
                (valid_tenant, run_id),
            )
            row = cur.fetchone()
        if row is None:
            return None
        return self._row_to_record(row)

    def list_runs(self, tenant_id: str, *, limit: int = 100) -> list[LedgerRecord]:
        valid_tenant = validate_tenant_id(tenant_id)
        safe_limit = max(1, min(limit, 1000))
        with closing(self._connect()) as conn:
            cur = conn.execute(
                """
                SELECT run_id, tenant_id, suite_name, verdict,
                       report_json, prev_hash, entry_hash, created_at
                FROM invaria_runs
                WHERE tenant_id = ?
                ORDER BY seq DESC
                LIMIT ?
                """,
                (valid_tenant, safe_limit),
            )
            rows = cur.fetchall()
        return [self._row_to_record(r) for r in rows]

    def verify_chain(self, tenant_id: str) -> bool:
        valid_tenant = validate_tenant_id(tenant_id)
        with closing(self._connect()) as conn:
            cur = conn.execute(
                """
                SELECT run_id, tenant_id, suite_name, verdict,
                       report_json, prev_hash, entry_hash
                FROM invaria_runs
                WHERE tenant_id = ?
                ORDER BY seq ASC
                """,
                (valid_tenant,),
            )
            rows: list[tuple[str, str, str, str, Any, str, str]] = [
                (
                    str(r[0]),
                    str(r[1]),
                    str(r[2]),
                    str(r[3]),
                    r[4],
                    str(r[5]),
                    str(r[6]),
                )
                for r in cur.fetchall()
            ]
        return _verify_ordered_rows(valid_tenant, rows, strict_raw_text=True)

    @staticmethod
    def _row_to_record(row: tuple[Any, ...]) -> LedgerRecord:
        parsed_report = SuiteReport.model_validate(json.loads(str(row[4])))
        return LedgerRecord(
            run_id=str(row[0]),
            tenant_id=str(row[1]),
            suite_name=str(row[2]),
            verdict=Verdict(str(row[3])),
            report=parsed_report,
            prev_hash=str(row[5]),
            entry_hash=str(row[6]),
            created_at=str(row[7]),
        )


class PostgresRlsAuditLedger:
    """PostgreSQL 16 Row-Level Security audit ledger enforcing `SET LOCAL app.tenant_id`."""

    def __init__(self, dsn: str) -> None:
        if not dsn.strip():
            raise ValueError("PostgreSQL DSN must not be empty.")
        self._dsn = dsn

    def _load_psycopg(self) -> Any:
        try:
            return importlib.import_module("psycopg")
        except ModuleNotFoundError as exc:
            raise RuntimeError(
                "psycopg is required for PostgresRlsAuditLedger. "
                "Install with: pip install 'invaria[postgres]'"
            ) from exc

    @staticmethod
    def _set_tenant_context(psycopg_mod: Any, cur: Any, valid_tenant: str) -> None:
        sql_mod = getattr(psycopg_mod, "sql", None)
        if sql_mod is not None:
            stmt = sql_mod.SQL("SET LOCAL app.tenant_id = {}").format(sql_mod.Literal(valid_tenant))
            cur.execute(stmt)
        else:
            cur.execute("SET LOCAL app.tenant_id = %s", (valid_tenant,))

    def append_run(
        self,
        report: SuiteReport,
        *,
        tenant_id: str | None = None,
    ) -> LedgerRecord:
        valid_tenant = validate_tenant_id(tenant_id if tenant_id is not None else report.tenant_id)
        bound_report = (
            report
            if report.tenant_id == valid_tenant
            else report.model_copy(update={"tenant_id": valid_tenant})
        )
        canonical_json = canonicalize_report_json(bound_report.model_dump(mode="json"))
        created_at = datetime.now(UTC).isoformat()
        psycopg_mod = self._load_psycopg()

        with psycopg_mod.connect(self._dsn) as conn, conn.transaction(), conn.cursor() as cur:
            self._set_tenant_context(psycopg_mod, cur, valid_tenant)
            cur.execute(
                """
                SELECT entry_hash
                FROM invaria_runs
                WHERE tenant_id = %s
                ORDER BY seq DESC
                LIMIT 1
                FOR UPDATE
                """,
                (valid_tenant,),
            )
            last_row = cur.fetchone()
            prev_hash = str(last_row[0]).strip() if last_row is not None else GENESIS_HASH
            entry_hash = compute_entry_hash(
                prev_hash,
                valid_tenant,
                bound_report.run_id,
                canonical_json,
            )
            cur.execute(
                """
                INSERT INTO invaria_runs (
                    run_id, tenant_id, suite_name, verdict,
                    report_json, prev_hash, entry_hash, created_at
                )
                VALUES (%s, %s, %s, %s, %s::jsonb, %s, %s, %s)
                """,
                (
                    bound_report.run_id,
                    valid_tenant,
                    bound_report.suite_name,
                    bound_report.verdict.value,
                    canonical_json,
                    prev_hash,
                    entry_hash,
                    created_at,
                ),
            )

        return LedgerRecord(
            run_id=bound_report.run_id,
            tenant_id=valid_tenant,
            suite_name=bound_report.suite_name,
            verdict=bound_report.verdict,
            report=bound_report,
            prev_hash=prev_hash,
            entry_hash=entry_hash,
            created_at=created_at,
        )

    def get_run(self, tenant_id: str, run_id: str) -> LedgerRecord | None:
        valid_tenant = validate_tenant_id(tenant_id)
        psycopg_mod = self._load_psycopg()
        with psycopg_mod.connect(self._dsn) as conn, conn.transaction(), conn.cursor() as cur:
            self._set_tenant_context(psycopg_mod, cur, valid_tenant)
            cur.execute(
                """
                SELECT run_id, tenant_id, suite_name, verdict,
                       report_json, prev_hash, entry_hash, created_at
                FROM invaria_runs
                WHERE tenant_id = %s AND run_id = %s
                """,
                (valid_tenant, run_id),
            )
            row = cur.fetchone()
        if row is None:
            return None
        return self._pg_row_to_record(row)

    def list_runs(self, tenant_id: str, *, limit: int = 100) -> list[LedgerRecord]:
        valid_tenant = validate_tenant_id(tenant_id)
        safe_limit = max(1, min(limit, 1000))
        psycopg_mod = self._load_psycopg()
        with psycopg_mod.connect(self._dsn) as conn, conn.transaction(), conn.cursor() as cur:
            self._set_tenant_context(psycopg_mod, cur, valid_tenant)
            cur.execute(
                """
                SELECT run_id, tenant_id, suite_name, verdict,
                       report_json, prev_hash, entry_hash, created_at
                FROM invaria_runs
                WHERE tenant_id = %s
                ORDER BY seq DESC
                LIMIT %s
                """,
                (valid_tenant, safe_limit),
            )
            rows = cur.fetchall()
        return [self._pg_row_to_record(r) for r in rows]

    def verify_chain(self, tenant_id: str) -> bool:
        valid_tenant = validate_tenant_id(tenant_id)
        psycopg_mod = self._load_psycopg()
        with psycopg_mod.connect(self._dsn) as conn, conn.transaction(), conn.cursor() as cur:
            self._set_tenant_context(psycopg_mod, cur, valid_tenant)
            cur.execute(
                """
                SELECT run_id, tenant_id, suite_name, verdict,
                       report_json, prev_hash, entry_hash
                FROM invaria_runs
                WHERE tenant_id = %s
                ORDER BY seq ASC
                """,
                (valid_tenant,),
            )
            rows: list[tuple[str, str, str, str, Any, str, str]] = [
                (
                    str(r[0]),
                    str(r[1]),
                    str(r[2]),
                    str(r[3]),
                    r[4],
                    str(r[5]),
                    str(r[6]),
                )
                for r in cur.fetchall()
            ]
        return _verify_ordered_rows(valid_tenant, rows, strict_raw_text=False)

    @staticmethod
    def _pg_row_to_record(row: tuple[Any, ...]) -> LedgerRecord:
        raw_json = row[4]
        payload = json.loads(raw_json) if isinstance(raw_json, str) else raw_json
        parsed_report = SuiteReport.model_validate(payload)
        created_val = row[7]
        created_str = (
            created_val.isoformat() if hasattr(created_val, "isoformat") else str(created_val)
        )
        return LedgerRecord(
            run_id=str(row[0]),
            tenant_id=str(row[1]),
            suite_name=str(row[2]),
            verdict=Verdict(str(row[3])),
            report=parsed_report,
            prev_hash=str(row[5]).strip(),
            entry_hash=str(row[6]).strip(),
            created_at=created_str,
        )
