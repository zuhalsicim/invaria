# Copyright 2026 Zuhal Karadavut
# SPDX-License-Identifier: Apache-2.0
"""Catalog entries for the Sandbox & SQL Parity domain pack."""

from __future__ import annotations

from invaria.core.catalog.types import GateCatalogEntry

SAFETY_CATALOG: dict[str, GateCatalogEntry] = {
    "safety.python_sandbox_diff": GateCatalogEntry(
        gate_name="safety.python_sandbox_diff",
        domain="agent_data_safety",
        domain_label="Sandbox & SQL Parity",
        plain_title="Restricted Python Sandbox Differential Semantics",
        plain_why=(
            "Agent execution sandboxes and JSON bridges frequently normalize -0.0 to +0.0, turn "
            "NaN inside containers into None, conflate bool with int, or fail to block dunder "
            "and environment shortcuts. Happy-path integer tests miss these edge divergences."
        ),
        key_params=(
            (
                "cases",
                "list[dict]",
                "Execution cases ({code, sandbox_outcome, shortcut_used}) audited against CPython.",
            ),
        ),
        passing_example={
            "cases": [
                {
                    "code": "x = -0.0\nx * 1.0",
                    "sandbox_outcome": {"kind": "value", "value": -0.0},
                    "shortcut_used": False,
                },
                {
                    "code": "items = [True, 1]\nitems",
                    "sandbox_outcome": {"kind": "value", "value": [True, 1]},
                    "shortcut_used": False,
                },
            ],
        },
        failing_example={
            "cases": [
                {
                    "code": "prefix = 10\nsign = -1.0\nzero = 0.0\nsign * zero",
                    "sandbox_outcome": {"kind": "value", "value": 0.0},
                    "shortcut_used": False,
                }
            ],
        },
    ),
    "safety.pii_masking_roundtrip": GateCatalogEntry(
        gate_name="safety.pii_masking_roundtrip",
        domain="agent_data_safety",
        domain_label="Sandbox & SQL Parity",
        plain_title="Zero-Leak PII Masking & Placeholder Roundtrip",
        plain_why=(
            "Privacy pipelines fail at both ends: incomplete redaction leaks raw names, emails, "
            "IBANs, or phone numbers into prompts, while language models drop or alter "
            "[PII_NAME_1] placeholders so downstream re-hydration silently corrupts records."
        ),
        key_params=(
            (
                "raw_texts",
                "list[str]",
                "Original unmasked source documents.",
            ),
            (
                "masked_texts",
                "list[str]",
                "Redacted prompts checked for zero entity or regex PII leakage.",
            ),
            (
                "llm_outputs",
                "list[str]",
                "Model outputs checked for exact [PII_*] and <PII_*> placeholder retention.",
            ),
            (
                "known_pii_entities",
                "list[str]",
                "Sensitive literal strings forbidden from appearing in masked_texts.",
            ),
            (
                "min_placeholder_retention",
                "float = 0.95",
                "Minimum required fraction of placeholders preserved in llm_outputs.",
            ),
        ),
        passing_example={
            "raw_texts": [
                "Send report to Ada Lovelace at ada@engine.org (IBAN DE89 3704 0044 0532 0130 00)."
            ],
            "masked_texts": ["Send report to [PII_NAME_1] at [PII_EMAIL_1] (IBAN <PII_IBAN_1>)."],
            "llm_outputs": [
                "Confirmed delivery to [PII_NAME_1] at [PII_EMAIL_1] for <PII_IBAN_1>."
            ],
            "known_pii_entities": ["Ada Lovelace", "ada@engine.org"],
            "min_placeholder_retention": 0.95,
        },
        failing_example={
            "raw_texts": [
                "Send report to Ada Lovelace at ada@engine.org (IBAN DE89 3704 0044 0532 0130 00)."
            ],
            "masked_texts": ["Send report to Ada Lovelace at [PII_EMAIL_1] (IBAN <PII_IBAN_1>)."],
            "llm_outputs": ["Confirmed delivery to Ada Lovelace."],
            "known_pii_entities": ["Ada Lovelace", "ada@engine.org"],
            "min_placeholder_retention": 0.95,
        },
    ),
    "safety.rag_sql_integrity": GateCatalogEntry(
        gate_name="safety.rag_sql_integrity",
        domain="agent_data_safety",
        domain_label="Sandbox & SQL Parity",
        plain_title="Table-Aware RAG Chunking & Read-Only SQL Execution Drift",
        plain_why=(
            "Fixed-window document chunkers slice Markdown tables away from their headers so "
            "retrieved numbers lose column meaning, and compressed text-to-SQL models emit valid "
            "SQL with boundary shifts (> vs >=) that alter query results. Syntax checks miss both."
        ),
        key_params=(
            (
                "chunks",
                "list[str]",
                "Document chunks audited for orphaned or truncated Markdown pipe-table rows.",
            ),
            (
                "schema_ddl",
                "str = ''",
                "SQLite CREATE TABLE schema for live read-only query comparison.",
            ),
            (
                "seed_sql",
                "str = ''",
                "SQLite INSERT seed rows for deterministic query execution.",
            ),
            (
                "fp16_sql_queries",
                "list[str]",
                "Reference read-only SELECT queries.",
            ),
            (
                "quant_sql_queries",
                "list[str]",
                "Candidate or compressed read-only SELECT queries compared by result rows.",
            ),
            (
                "max_exec_drift",
                "float = 0.05",
                "Maximum allowed fraction of queries with diverging result sets.",
            ),
        ),
        passing_example={
            "chunks": [
                "| Metric | FP16 | INT4 |\n| --- | --- | --- |\n| Pass Rate | 0.94 | 0.94 |"
            ],
            "schema_ddl": "CREATE TABLE trials (id INTEGER PRIMARY KEY, arm TEXT, score REAL);",
            "seed_sql": (
                "INSERT INTO trials (id, arm, score) VALUES "
                "(1, 'control', 0.82), (2, 'treatment', 0.91);"
            ),
            "fp16_sql_queries": ["SELECT arm, score FROM trials WHERE score > 0.85 ORDER BY id"],
            "quant_sql_queries": ["SELECT arm, score FROM trials WHERE score > 0.85 ORDER BY id"],
            "max_exec_drift": 0.05,
        },
        failing_example={
            "chunks": ["| Pass Rate | 0.94 | 0.94 |"],
            "schema_ddl": "CREATE TABLE trials (id INTEGER PRIMARY KEY, arm TEXT, score REAL);",
            "seed_sql": (
                "INSERT INTO trials (id, arm, score) VALUES "
                "(1, 'control', 0.85), (2, 'treatment', 0.91);"
            ),
            "fp16_sql_queries": ["SELECT arm FROM trials WHERE score >= 0.85 ORDER BY id"],
            "quant_sql_queries": ["SELECT arm FROM trials WHERE score > 0.85 ORDER BY id"],
            "max_exec_drift": 0.05,
        },
    ),
}
