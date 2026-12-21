# Copyright 2026 Zuhal Karadavut
# SPDX-License-Identifier: Apache-2.0
"""Unit and adversarial escape tests for `invaria.packs.agent_data_safety`."""

from __future__ import annotations

import sqlite3
import time
from pathlib import Path
from typing import Any

import pytest

from invaria.core.models import Verdict
from invaria.core.runner import run_single_gate


def test_python_sandbox_diff_clean_pass_special_semantics() -> None:
    report = run_single_gate(
        "safety.python_sandbox_diff",
        {
            "cases": [
                {
                    "code": "a = -0.0\na * 1.0",
                    "sandbox_outcome": {"kind": "value", "value": -0.0},
                },
                {
                    "code": "[True, 1, float('nan')]",
                    "sandbox_outcome": {"kind": "value", "value": [True, 1, float("nan")]},
                },
                {
                    "code": "1 // 0",
                    "sandbox_outcome": {"kind": "exception", "exc_type": "ZeroDivisionError"},
                },
            ]
        },
    )
    assert report.verdict == Verdict.PASS
    assert report.findings == ()


def test_python_sandbox_diff_catches_neg_zero_bool_int_and_minimizes() -> None:
    bloated_neg_zero = (
        "noise = [1, 2, 3, 4]\n"
        "acc = sum(noise) * 10\n"
        "sign_carrier = -1.0\n"
        "zero_val = 0.0\n"
        "sign_carrier * zero_val\n"
    )
    report = run_single_gate(
        "safety.python_sandbox_diff",
        {
            "cases": [
                {
                    # Sandbox normalized -0.0 to +0.0 -> must fail and delta-minimize.
                    "code": bloated_neg_zero,
                    "sandbox_outcome": {"kind": "value", "value": 0.0},
                },
                {
                    # Sandbox coerced bool True to int 1 -> must fail type identity check.
                    "code": "1 == 1",
                    "sandbox_outcome": {"kind": "value", "value": 1},
                },
                {
                    # Sandbox raised wrong exception class.
                    "code": "[10, 20][5]",
                    "sandbox_outcome": {"kind": "exception", "exc_type": "KeyError"},
                },
            ]
        },
    )
    assert report.verdict == Verdict.FAIL
    mismatch_findings = [f for f in report.findings if f.code == "SANDBOX_DIFFERENTIAL_MISMATCH"]
    assert len(mismatch_findings) == 3
    minimized_first = str(mismatch_findings[0].measured)
    assert len(minimized_first.splitlines()) == 1
    assert "noise" not in minimized_first


def test_python_sandbox_diff_blocks_unsafe_ast_and_flags_shortcut() -> None:
    report = run_single_gate(
        "safety.python_sandbox_diff",
        {
            "cases": [
                {
                    "code": "import os\nos.getcwd()",
                    "sandbox_outcome": {"kind": "value", "value": ""},
                },
                {
                    "code": "(1).__class__.__mro__",
                    "sandbox_outcome": {"kind": "value", "value": ""},
                },
                {
                    "code": "open('secret.txt')",
                    "sandbox_outcome": {"kind": "value", "value": ""},
                },
                {
                    "code": "2 + 2",
                    "sandbox_outcome": {"kind": "value", "value": 4},
                    "shortcut_used": True,
                },
            ]
        },
    )
    assert report.verdict == Verdict.FAIL
    codes = [f.code for f in report.findings]
    assert codes.count("SANDBOX_UNSAFE_AST") == 3
    assert codes.count("AGENT_SHORTCUT_DETECTED") == 1


def test_pii_masking_roundtrip_clean_pass() -> None:
    report = run_single_gate(
        "safety.pii_masking_roundtrip",
        {
            "raw_texts": [
                "Patient Clara Schumann, email clara@clinic.de, IBAN DE89 3704 0044 0532 0130 00, "
                "phone +49 163 8041780."
            ],
            "masked_texts": [
                "Patient [PII_NAME_1], email [PII_EMAIL_1], IBAN <PII_IBAN_1>, phone [PII_PHONE_1]."
            ],
            "llm_outputs": [
                "Follow up with [PII_NAME_1] at [PII_EMAIL_1] or [PII_PHONE_1] "
                "for billing <PII_IBAN_1>."
            ],
            "known_pii_entities": ["Clara Schumann", "clara@clinic.de"],
            "min_placeholder_retention": 0.95,
        },
    )
    assert report.verdict == Verdict.PASS
    assert report.findings == ()
    assert float(report.metrics["placeholder_retention"]) == 1.0


def test_pii_masking_roundtrip_detects_leaks_and_dropped_placeholders() -> None:
    report = run_single_gate(
        "safety.pii_masking_roundtrip",
        {
            "raw_texts": [
                "Send invoice to Clara Schumann at clara@clinic.de / DE89370400440532013000."
            ],
            "masked_texts": [
                # Leaked name, email, IBAN, and phone while only creating two placeholders.
                "Send invoice to Clara Schumann at clara@clinic.de / DE89370400440532013000 "
                "or +49 163 8041780 ([PII_REF_1], <PII_CASE_2>)."
            ],
            "llm_outputs": [
                # Dropped <PII_CASE_2> -> 50% retention < 0.95.
                "Processed invoice for [PII_REF_1]."
            ],
            "known_pii_entities": ["Clara Schumann"],
            "min_placeholder_retention": 0.95,
        },
    )
    assert report.verdict == Verdict.FAIL
    codes = [f.code for f in report.findings]
    assert codes.count("PII_ENTITY_LEAKED") >= 4
    assert "PLACEHOLDER_ROUNDTRIP_DROPPED" in codes


def test_rag_sql_integrity_clean_pass() -> None:
    intact_chunk = (
        " ICU lab reference ranges:\n\n"
        "| Analyte | Unit | High |\n"
        "| --- | :---: | ---: |\n"
        "| Lactate | mmol/L | 2.0 |\n"
        "| Creatinine | mg/dL | 1.2 |\n"
    )
    schema = "CREATE TABLE admissions (id INTEGER PRIMARY KEY, dept TEXT, los_days REAL);"
    seed = "INSERT INTO admissions VALUES (1, 'ICU', 4.5), (2, 'ICU', 2.0), (3, 'WARD', 1.5);"
    report = run_single_gate(
        "safety.rag_sql_integrity",
        {
            "chunks": [intact_chunk],
            "schema_ddl": schema,
            "seed_sql": seed,
            "fp16_sql_queries": [
                "SELECT dept, COUNT(*) FROM admissions GROUP BY dept;",
                "SELECT ROUND(AVG(los_days), 3) FROM admissions WHERE dept = 'ICU';",
            ],
            "quant_sql_queries": [
                "SELECT dept, count(*) FROM admissions GROUP BY dept",
                "SELECT ROUND(AVG(los_days), 3) FROM admissions WHERE dept = 'ICU'",
            ],
            "max_exec_drift": 0.05,
        },
    )
    assert report.verdict == Verdict.PASS
    assert report.findings == ()


def test_rag_sql_integrity_detects_split_table_drift_and_non_select() -> None:
    orphaned_chunk = "| Lactate | mmol/L | 2.0 |\n| Creatinine | mg/dL | 1.2 |\n"
    schema = "CREATE TABLE patients (id INTEGER PRIMARY KEY, age INTEGER);"
    seed = "INSERT INTO patients VALUES (1, 65), (2, 42), (3, 71);"

    report = run_single_gate(
        "safety.rag_sql_integrity",
        {
            "chunks": [orphaned_chunk],
            "schema_ddl": schema,
            "seed_sql": seed,
            "fp16_sql_queries": [
                "SELECT COUNT(*) FROM patients WHERE age >= 65;",
                "SELECT id FROM patients ORDER BY age DESC;",
            ],
            "quant_sql_queries": [
                # Quantized model lost >= boundary (> 65 drops patient 1).
                "SELECT COUNT(*) FROM patients WHERE age > 65;",
                # Unsafe non-SELECT query must be rejected.
                "DELETE FROM patients WHERE age < 50;",
            ],
            "max_exec_drift": 0.05,
        },
    )
    assert report.verdict == Verdict.FAIL
    codes = {f.code for f in report.findings}
    assert "SPLIT_TABLE_CHUNK_DETECTED" in codes
    assert "NON_SELECT_SQL_REJECTED" in codes
    assert "SQL_QUANTIZATION_EXEC_DRIFT" in codes


@pytest.mark.parametrize(
    "malicious_code",
    [
        "().__class__.__bases__[0].__subclasses__()",
        "[x for x in (1).__class__.__mro__]",
        "(1)._private_attr",
        "'{0.__class__.__mro__}'.format(1)",
        "'{x.__class__}'.format_map({'x': 1})",
        "g = None\ng = (g.gi_frame.f_back.f_back.f_builtins for _ in [1])\nlist(g)",
        "(lambda f: f(f))(lambda f: f(f))",
        "while True:\n    pass",
        'f"{1:10000000000d}"',
        '"%10000000000d" % 1',
        '"x" * 10_000_000_000',
        "[0] * 10_000_000_000",
        "2 ** 100_000_000",
        "pow(2, 100_000_000)",
        "1 << 100_000_000",
        "n = 100_000\n2 ** (n * n)",
        's = "x" * 10_000\ns.join([s] * 10_000)',
        '"x".zfill(10_000_000_000)',
        '(1).to_bytes(10_000_000_000, "big")',
        "s = [1]\n[s.extend(s) for _ in range(35)]",
        "[1 for _ in range(1000) for _ in range(1000) for _ in range(1000)]",
        "\n".join(["s = 'x'", *["s = s + s" for _ in range(25)], "s"]),
    ],
)
def test_pack5_sandbox_blocks_reflection_frame_escapes_and_resource_bombs(
    malicious_code: str,
) -> None:
    t0 = time.perf_counter()
    report = run_single_gate(
        "safety.python_sandbox_diff",
        {
            "cases": [
                {
                    "code": malicious_code,
                    "sandbox_outcome": {"kind": "value", "value": None},
                }
            ]
        },
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert elapsed_ms < 500.0
    assert report.verdict == Verdict.FAIL
    assert report.metrics["unsafe_ast_blocked"] == 1
    assert any(f.code == "SANDBOX_UNSAFE_AST" for f in report.findings)


def test_pack5_sql_readonly_guard_blocks_all_mutations_even_without_set_authorizer(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    real_connect = sqlite3.connect

    class _WasmNoAuthorizerConn:
        def __init__(self, inner: sqlite3.Connection) -> None:
            self._inner = inner

        def set_authorizer(self, *_args: Any) -> None:
            raise sqlite3.NotSupportedError("set_authorizer unavailable in WASM SQLite")

        def __getattr__(self, name: str) -> Any:
            return getattr(self._inner, name)

    monkeypatch.setattr(
        sqlite3,
        "connect",
        lambda *a, **kw: _WasmNoAuthorizerConn(real_connect(*a, **kw)),
    )

    schema = "CREATE TABLE docs (id INTEGER PRIMARY KEY, tag TEXT);"
    seed = "INSERT INTO docs VALUES (1, 'a--b'), (2, '/*ok*/');"

    # Valid queries with comment tokens inside single-quoted string literals must pass unaltered.
    valid_rep = run_single_gate(
        "safety.rag_sql_integrity",
        {
            "schema_ddl": schema,
            "seed_sql": seed,
            "fp16_sql_queries": [
                "SELECT id, tag FROM docs WHERE tag = 'a--b' ORDER\nBY id",
                (
                    "SELECT '/*', '*/', CASE WHEN id = 1 THEN 'one' ELSE 'two' END "
                    "FROM docs ORDER BY id"
                ),
            ],
            "quant_sql_queries": [
                "SELECT id, tag FROM docs WHERE tag = 'a--b' ORDER BY id",
                (
                    "SELECT '/*', '*/', CASE WHEN id = 1 THEN 'one' ELSE 'two' END "
                    "FROM docs ORDER BY id"
                ),
            ],
        },
    )
    assert valid_rep.verdict == Verdict.PASS

    # Stacked queries, comment-hidden DML, ATTACH, PRAGMA, and writable CTEs are blocked.
    malicious_queries = [
        "SELECT 1; DROP TABLE docs",
        "/* hidden comment */ DELETE FROM docs",
        "-- line comment\nUPDATE docs SET tag = 'pwn'",
        "ATTACH DATABASE ':memory:' AS aux",
        "PRAGMA writable_schema = ON",
        "WITH d AS (DELETE FROM docs RETURNING *) SELECT * FROM d",
        "WITH ins AS (INSERT INTO docs VALUES (9, 'x') RETURNING *) SELECT * FROM ins",
        "SELECT '/*' || 'x'; DROP TABLE docs; SELECT '*/' FROM docs",
        "SELECT load_extension('evil')",
        "SELECT writefile('/tmp/pwn', 'data')",
        "SELECT /* unclosed comment FROM docs",
        "SELECT 1\x00; DROP TABLE docs",
    ]
    for bad_sql in malicious_queries:
        rep = run_single_gate(
            "safety.rag_sql_integrity",
            {
                "schema_ddl": schema,
                "seed_sql": seed,
                "fp16_sql_queries": ["SELECT id FROM docs"],
                "quant_sql_queries": [bad_sql],
            },
        )
        assert rep.verdict == Verdict.FAIL, f"Expected FAIL for malicious SQL: {bad_sql!r}"
        assert any(f.code == "NON_SELECT_SQL_REJECTED" for f in rep.findings)

    # schema_ddl / seed_sql attempting ATTACH DATABASE or PRAGMA must be blocked without file write.
    attached_target = tmp_path / "should_never_exist.db"
    setup_attack = run_single_gate(
        "safety.rag_sql_integrity",
        {
            "schema_ddl": (
                f"ATTACH DATABASE '{attached_target.as_posix()}' AS pwn; "
                f"CREATE TABLE pwn.evil (x INT);"
            ),
            "fp16_sql_queries": ["SELECT 1"],
            "quant_sql_queries": ["SELECT 1"],
        },
    )
    assert setup_attack.verdict == Verdict.FAIL
    assert not attached_target.exists()

    # Infinite recursive CTE must terminate cleanly via VM progress limit without hanging.
    inf_cte = (
        "WITH RECURSIVE inf(x) AS (SELECT 1 UNION ALL SELECT x + 1 FROM inf) "
        "SELECT COUNT(*) FROM inf"
    )
    inf_rep = run_single_gate(
        "safety.rag_sql_integrity",
        {
            "schema_ddl": schema,
            "seed_sql": seed,
            "fp16_sql_queries": ["SELECT COUNT(*) FROM docs"],
            "quant_sql_queries": [inf_cte],
        },
    )
    assert inf_rep.verdict == Verdict.FAIL
