# Copyright 2026 Zuhal Karadavut
# SPDX-License-Identifier: Apache-2.0
"""Markdown pipe-table chunk integrity and read-only SQLite execution parity gate."""

from __future__ import annotations

import math
import re
import sqlite3
from contextlib import suppress
from pathlib import Path
from typing import Any

from invaria.core.models import Finding, GateReport, Severity, Verdict
from invaria.core.registry import register_gate
from invaria.packs.agent_data_safety._sandbox_guards import (
    _DOMAIN,
    _ensure_sequence_not_scalar_container,
)
from invaria.packs.agent_data_safety._sql_guard import (
    _canonicalize_sql_rows,
    _execute_bounded_select,
    _query_has_order_by,
    _readonly_sqlite_authorizer,
    _setup_sqlite_authorizer,
    _validate_readonly_select,
    _validate_setup_sql,
)


def _is_pipe_row(line: str) -> bool:
    stripped = line.strip()
    return (
        len(stripped) >= 3
        and stripped.startswith("|")
        and stripped.endswith("|")
        and stripped.count("|") >= 2
    )


def _is_separator_row(line: str) -> bool:
    if not _is_pipe_row(line):
        return False
    cells = line.strip()[1:-1].split("|")
    if not cells:
        return False
    return all(re.fullmatch(r"\s*:?-{2,}:?\s*", cell) is not None for cell in cells)


def _has_orphaned_pipe_table(chunk: str) -> tuple[bool, str]:
    """Detect Markdown pipe-table rows split away from their header + | --- | separator."""
    in_fence = False
    current_block: list[str] = []

    def _audit_block(block: list[str]) -> tuple[bool, str]:
        if not block:
            return False, ""
        sep_indices = [i for i, row in enumerate(block) if _is_separator_row(row)]
        if not sep_indices:
            return True, "pipe-table rows missing '| --- |' header separator"
        if sep_indices[0] == 0:
            return True, "pipe-table starts with '| --- |' separator missing its header row"
        expected_cols = len(block[sep_indices[0]].strip()[1:-1].split("|"))
        for row in block:
            cols = len(row.strip()[1:-1].split("|"))
            if cols != expected_cols:
                return True, f"truncated table row has {cols} column(s), expected {expected_cols}"
        return False, ""

    for raw_line in chunk.splitlines():
        stripped = raw_line.strip()
        if stripped.startswith("```"):
            if current_block:
                bad, reason = _audit_block(current_block)
                if bad:
                    return True, reason
                current_block = []
            in_fence = not in_fence
            continue
        if in_fence:
            continue

        if _is_pipe_row(stripped):
            current_block.append(stripped)
        else:
            if stripped.startswith("|") and stripped.count("|") >= 2:
                return True, "mid-row character truncation cut off trailing '|'"
            if current_block:
                bad, reason = _audit_block(current_block)
                if bad:
                    return True, reason
                current_block = []

    if current_block:
        return _audit_block(current_block)
    return False, ""


@register_gate(
    name="safety.rag_sql_integrity",
    domain=_DOMAIN,
    description=(
        "Audits RAG chunks for orphaned Markdown pipe-table splits and executes FP16 vs "
        "quantized read-only SELECT queries in an in-memory SQLite database to measure drift."
    ),
    source_repos=(
        "table-aware-chunking",
        "retrieval-model-choice",
        "sql-under-compression",
        "Text-2-SQL",
    ),
)
def gate_rag_sql_integrity(params: dict[str, Any], base_dir: Path) -> GateReport:
    """Verify table-aware chunk boundaries and SQLite execution parity under compression."""
    del base_dir
    chunks: list[str] = [
        str(c) for c in _ensure_sequence_not_scalar_container(params.get("chunks", []), "chunks")
    ]
    schema_ddl = str(params.get("schema_ddl", ""))
    seed_sql = str(params.get("seed_sql", ""))
    fp16_sql_queries: list[str] = [
        str(q)
        for q in _ensure_sequence_not_scalar_container(
            params.get("fp16_sql_queries", []),
            "fp16_sql_queries",
        )
    ]
    quant_sql_queries: list[str] = [
        str(q)
        for q in _ensure_sequence_not_scalar_container(
            params.get("quant_sql_queries", []),
            "quant_sql_queries",
        )
    ]
    max_exec_drift = float(params.get("max_exec_drift", 0.05))

    findings: list[Finding] = []
    if not math.isfinite(max_exec_drift) or not (0.0 <= max_exec_drift <= 1.0):
        findings.append(
            Finding(
                code="SQL_QUANTIZATION_EXEC_DRIFT",
                severity=Severity.ERROR,
                message=(
                    f"max_exec_drift ({max_exec_drift!r}) must be a finite float in [0.0, 1.0]."
                ),
                subject="max_exec_drift",
                remediation="Specify max_exec_drift within [0.0, 1.0].",
            )
        )
        return GateReport(
            gate_name="safety.rag_sql_integrity",
            domain=_DOMAIN,
            verdict=Verdict.FAIL,
            summary="Invalid max_exec_drift threshold.",
            findings=tuple(findings),
        )

    for setup_label, setup_sql in (("schema_ddl", schema_ddl), ("seed_sql", seed_sql)):
        if setup_sql.strip():
            setup_ok, setup_err = _validate_setup_sql(setup_sql, setup_label)
            if not setup_ok:
                findings.append(
                    Finding(
                        code="NON_SELECT_SQL_REJECTED",
                        severity=Severity.ERROR,
                        message=f"Unsafe {setup_label} rejected: {setup_err}.",
                        subject=setup_label,
                        remediation="Use only in-memory CREATE TABLE / INSERT setup statements.",
                    )
                )
                return GateReport(
                    gate_name="safety.rag_sql_integrity",
                    domain=_DOMAIN,
                    verdict=Verdict.FAIL,
                    summary=f"Unsafe SQL setup script rejected ({setup_label}).",
                    findings=tuple(findings),
                )
    split_chunks = 0
    for idx, chunk in enumerate(chunks):
        is_orphaned, reason = _has_orphaned_pipe_table(chunk)
        if is_orphaned:
            split_chunks += 1
            findings.append(
                Finding(
                    code="SPLIT_TABLE_CHUNK_DETECTED",
                    severity=Severity.ERROR,
                    message=f"Chunk {idx} broke Markdown table structure: {reason}.",
                    subject=f"chunks[{idx}]",
                    measured=reason,
                    threshold="intact header + '| --- |' separator on every table chunk",
                    remediation=(
                        "Use table-aware structural chunking that repeats table headers "
                        "and separator lines across row splits."
                    ),
                )
            )

    exec_drift_rate = 0.0
    drifted_queries = 0
    rejected_non_select = 0
    total_queries = max(len(fp16_sql_queries), len(quant_sql_queries))

    if total_queries > 0:
        if len(fp16_sql_queries) != len(quant_sql_queries):
            exec_drift_rate = 1.0
            findings.append(
                Finding(
                    code="SQL_QUANTIZATION_EXEC_DRIFT",
                    severity=Severity.ERROR,
                    message=(
                        f"Mismatched query list lengths: fp16={len(fp16_sql_queries)} vs "
                        f"quant={len(quant_sql_queries)}."
                    ),
                    subject="quant_sql_queries",
                    measured=len(quant_sql_queries),
                    threshold=len(fp16_sql_queries),
                    remediation="Evaluate identical prompt batches for FP16 and quantized models.",
                )
            )
        else:
            conn = sqlite3.connect(":memory:")
            try:
                if hasattr(conn, "set_authorizer"):
                    with suppress(sqlite3.NotSupportedError):
                        conn.set_authorizer(_setup_sqlite_authorizer)
                try:
                    if schema_ddl.strip():
                        conn.executescript(schema_ddl)
                    if seed_sql.strip():
                        conn.executescript(seed_sql)
                    conn.commit()
                except sqlite3.Error as exc:
                    findings.append(
                        Finding(
                            code="NON_SELECT_SQL_REJECTED",
                            severity=Severity.ERROR,
                            message=f"SQLite schema/seed setup failed or was denied: {exc}.",
                            subject="schema_ddl",
                            remediation="Provide valid in-memory CREATE TABLE and INSERT SQL.",
                        )
                    )
                    return GateReport(
                        gate_name="safety.rag_sql_integrity",
                        domain=_DOMAIN,
                        verdict=Verdict.FAIL,
                        summary="SQLite schema or seed execution failed.",
                        findings=tuple(findings),
                    )
                if hasattr(conn, "set_authorizer"):
                    with suppress(sqlite3.NotSupportedError):
                        conn.set_authorizer(_readonly_sqlite_authorizer)

                for q_idx, (q_fp16, q_quant) in enumerate(
                    zip(fp16_sql_queries, quant_sql_queries, strict=True)
                ):
                    ok_fp16, cleaned_fp16 = _validate_readonly_select(q_fp16)
                    ok_quant, cleaned_quant = _validate_readonly_select(q_quant)
                    if not ok_fp16 or not ok_quant:
                        rejected_non_select += 1
                        drifted_queries += 1
                        bad_side = "fp16" if not ok_fp16 else "quant"
                        bad_reason = cleaned_fp16 if not ok_fp16 else cleaned_quant
                        findings.append(
                            Finding(
                                code="NON_SELECT_SQL_REJECTED",
                                severity=Severity.ERROR,
                                message=(
                                    f"Query pair {q_idx} ({bad_side}) rejected for safety: "
                                    f"{bad_reason}."
                                ),
                                subject=f"sql_queries[{q_idx}].{bad_side}",
                                remediation="Restrict generated SQL strictly to read-only SELECT.",
                            )
                        )
                        continue

                    try:
                        rows_fp16 = _execute_bounded_select(conn, cleaned_fp16)
                    except sqlite3.Error as exc:
                        drifted_queries += 1
                        findings.append(
                            Finding(
                                code="SQL_QUANTIZATION_EXEC_DRIFT",
                                severity=Severity.ERROR,
                                message=(
                                    f"FP16 baseline SQL query {q_idx} failed execution: {exc}."
                                ),
                                subject=f"fp16_sql_queries[{q_idx}]",
                                remediation=(
                                    "Ensure baseline reference SQL queries execute cleanly."
                                ),
                            )
                        )
                        continue

                    try:
                        rows_quant = _execute_bounded_select(conn, cleaned_quant)
                    except sqlite3.Error:
                        drifted_queries += 1
                        continue

                    ordered = _query_has_order_by(cleaned_fp16)
                    if _canonicalize_sql_rows(rows_fp16, ordered=ordered) != _canonicalize_sql_rows(
                        rows_quant, ordered=ordered
                    ):
                        drifted_queries += 1
            finally:
                conn.close()

            exec_drift_rate = drifted_queries / len(fp16_sql_queries)
            if exec_drift_rate > max_exec_drift:
                findings.append(
                    Finding(
                        code="SQL_QUANTIZATION_EXEC_DRIFT",
                        severity=Severity.ERROR,
                        message=(
                            f"Quantized SQL execution drift {exec_drift_rate:.4f} "
                            f"({drifted_queries}/{len(fp16_sql_queries)}) exceeds "
                            f"max_exec_drift={max_exec_drift:.4f}."
                        ),
                        subject="quant_sql_queries",
                        measured=round(exec_drift_rate, 6),
                        threshold=max_exec_drift,
                        remediation=(
                            "Use higher-bit quantization or schema-constrained grammar decoding "
                            "to preserve SQL execution accuracy."
                        ),
                    )
                )

    verdict = Verdict.FAIL if findings else Verdict.PASS
    return GateReport(
        gate_name="safety.rag_sql_integrity",
        domain=_DOMAIN,
        verdict=verdict,
        summary=(
            f"Audited {len(chunks)} chunk(s) ({split_chunks} split) and "
            f"{total_queries} SQL pair(s) (drift={exec_drift_rate:.3f})."
        ),
        metrics={
            "chunks_checked": len(chunks),
            "split_table_chunks": split_chunks,
            "sql_pairs_checked": total_queries,
            "drifted_sql_queries": drifted_queries,
            "rejected_non_select": rejected_non_select,
            "sql_exec_drift_rate": round(exec_drift_rate, 6),
            "max_exec_drift": max_exec_drift,
        },
        findings=tuple(findings),
    )
