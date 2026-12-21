# Copyright 2026 Zuhal Karadavut
# SPDX-License-Identifier: Apache-2.0
"""SQLite read-only SQL lexer, authorizer callbacks, and row canonicalization."""

from __future__ import annotations

import math
import sqlite3
from contextlib import suppress
from typing import Any

from invaria.packs.agent_data_safety._sandbox_guards import (
    _MAX_SQL_RESULT_ROWS,
    _MAX_SQL_VM_STEPS,
)

_FORBIDDEN_SELECT_KEYWORDS: frozenset[str] = frozenset(
    {
        "ALTER",
        "ANALYZE",
        "ATTACH",
        "BEGIN",
        "COMMIT",
        "CREATE",
        "DELETE",
        "DETACH",
        "DROP",
        "EXPLAIN",
        "INSERT",
        "PRAGMA",
        "REINDEX",
        "RELEASE",
        "REPLACE",
        "ROLLBACK",
        "SAVEPOINT",
        "UPDATE",
        "VACUUM",
    }
)


_FORBIDDEN_SETUP_KEYWORDS: frozenset[str] = frozenset(
    {
        "ATTACH",
        "DETACH",
        "PRAGMA",
        "VACUUM",
    }
)


_FORBIDDEN_SQL_FUNCTIONS: frozenset[str] = frozenset(
    {
        "EDIT",
        "FTS3_TOKENIZER",
        "LOAD_EXTENSION",
        "READFILE",
        "WRITEFILE",
    }
)


def _lex_sql(sql_text: str) -> tuple[bool, list[tuple[str, str]], str]:
    """Single-pass SQL lexer preserving string literals and rejecting unclosed comments/quotes."""
    if "\x00" in sql_text:
        return False, [], "NUL byte in SQL text rejected"

    tokens: list[tuple[str, str]] = []
    n = len(sql_text)
    i = 0
    while i < n:
        ch = sql_text[i]
        if ch.isspace():
            i += 1
            continue
        if ch == "-" and i + 1 < n and sql_text[i + 1] == "-":
            nl = sql_text.find("\n", i + 2)
            i = n if nl == -1 else nl + 1
            continue
        if ch == "/" and i + 1 < n and sql_text[i + 1] == "*":
            end = sql_text.find("*/", i + 2)
            if end == -1:
                return False, [], "unclosed SQL block comment rejected"
            i = end + 2
            continue
        if ch == "'":
            j = i + 1
            while j < n:
                if sql_text[j] == "'":
                    if j + 1 < n and sql_text[j + 1] == "'":
                        j += 2
                        continue
                    break
                j += 1
            if j >= n:
                return False, [], "unclosed SQL string literal rejected"
            tokens.append(("STRING", sql_text[i : j + 1]))
            i = j + 1
            continue
        if ch in ('"', "`"):
            quote = ch
            j = i + 1
            chars: list[str] = []
            while j < n:
                if sql_text[j] == quote:
                    if j + 1 < n and sql_text[j + 1] == quote:
                        chars.append(quote)
                        j += 2
                        continue
                    break
                chars.append(sql_text[j])
                j += 1
            if j >= n:
                return False, [], "unclosed quoted SQL identifier rejected"
            tokens.append(("IDENT", "".join(chars).upper()))
            i = j + 1
            continue
        if ch == "[":
            end_br = sql_text.find("]", i + 1)
            if end_br == -1:
                return False, [], "unclosed bracketed SQL identifier rejected"
            tokens.append(("IDENT", sql_text[i + 1 : end_br].upper()))
            i = end_br + 1
            continue
        if ch == ";":
            tokens.append(("SEMI", ";"))
            i += 1
            continue
        if ch.isalpha() or ch == "_":
            j = i + 1
            while j < n and (sql_text[j].isalnum() or sql_text[j] in ("_", "$")):
                j += 1
            tokens.append(("WORD", sql_text[i:j].upper()))
            i = j
            continue
        tokens.append(("OTHER", ch))
        i += 1
    return True, tokens, ""


def _execute_bounded_select(conn: sqlite3.Connection, sql_query: str) -> list[tuple[Any, ...]]:
    step_batches = [0]

    def _progress_cb() -> int:
        step_batches[0] += 1
        return 1 if step_batches[0] > 50 else 0

    has_progress = hasattr(conn, "set_progress_handler")
    if has_progress:
        with suppress(sqlite3.NotSupportedError):
            conn.set_progress_handler(_progress_cb, _MAX_SQL_VM_STEPS // 50)
    try:
        cur = conn.execute(sql_query)
        rows = cur.fetchmany(_MAX_SQL_RESULT_ROWS + 1)
        if len(rows) > _MAX_SQL_RESULT_ROWS:
            raise sqlite3.OperationalError(f"Query exceeded {_MAX_SQL_RESULT_ROWS} row limit")
        return rows
    finally:
        if has_progress:
            with suppress(sqlite3.NotSupportedError):
                conn.set_progress_handler(None, 0)


def _query_has_order_by(query: str) -> bool:
    ok, tokens, _ = _lex_sql(query)
    if not ok:
        return False
    return any(
        tokens[idx] == ("WORD", "ORDER") and tokens[idx + 1] == ("WORD", "BY")
        for idx in range(len(tokens) - 1)
    )


def _validate_setup_sql(sql_script: str, role: str) -> tuple[bool, str]:
    """Ensure schema_ddl and seed_sql cannot ATTACH host files, run PRAGMA, or load extensions."""
    ok, tokens, err = _lex_sql(sql_script)
    if not ok:
        return False, f"{role} rejected: {err}"
    for idx, (kind, val) in enumerate(tokens):
        if kind == "WORD" and val in _FORBIDDEN_SETUP_KEYWORDS:
            return False, f"{role} forbidden keyword '{val}' rejected"
        if kind in ("WORD", "IDENT") and val in _FORBIDDEN_SQL_FUNCTIONS:
            nxt = tokens[idx + 1] if idx + 1 < len(tokens) else ("", "")
            if kind == "WORD" or nxt == ("OTHER", "("):
                return False, f"{role} forbidden function '{val}' rejected"
    return True, ""


def _validate_readonly_select(query: str) -> tuple[bool, str]:
    """Verify SQL query is a single read-only SELECT / WITH...SELECT statement."""
    ok, tokens, err = _lex_sql(query)
    if not ok:
        return False, err

    while tokens and tokens[-1] == ("SEMI", ";"):
        tokens.pop()
    if not tokens:
        return False, "empty SQL query"
    if any(kind == "SEMI" for kind, _ in tokens):
        return False, "multi-statement SQL query rejected"

    first_kind, first_val = tokens[0]
    if first_kind != "WORD" or first_val not in ("SELECT", "WITH"):
        return False, f"non-SELECT statement starting with '{first_val}' rejected"

    has_select = first_val == "SELECT"
    for idx, (kind, val) in enumerate(tokens):
        if kind == "WORD":
            if val == "SELECT":
                has_select = True
            if val in _FORBIDDEN_SELECT_KEYWORDS:
                return False, f"write/DDL keyword '{val}' rejected"
            if val in _FORBIDDEN_SQL_FUNCTIONS:
                return False, f"unsafe SQL function '{val}' rejected"
        elif kind == "IDENT" and val in _FORBIDDEN_SQL_FUNCTIONS:
            nxt = tokens[idx + 1] if idx + 1 < len(tokens) else ("", "")
            if nxt == ("OTHER", "("):
                return False, f"unsafe SQL function '{val}' rejected"

    if not has_select:
        return False, "CTE query missing terminal SELECT statement"

    cleaned = query.strip()
    while cleaned.endswith(";"):
        cleaned = cleaned[:-1].strip()
    return True, cleaned


_SETUP_ALLOWED_ACTIONS: frozenset[int] = frozenset(
    getattr(sqlite3, name)
    for name in (
        "SQLITE_CREATE_INDEX",
        "SQLITE_CREATE_TABLE",
        "SQLITE_CREATE_TEMP_INDEX",
        "SQLITE_CREATE_TEMP_TABLE",
        "SQLITE_FUNCTION",
        "SQLITE_INSERT",
        "SQLITE_READ",
        "SQLITE_SELECT",
        "SQLITE_TRANSACTION",
        "SQLITE_UPDATE",
    )
    if hasattr(sqlite3, name)
)


def _setup_sqlite_authorizer(
    action: int,
    arg1: str | None,
    arg2: str | None,
    dbname: str | None,
    source: str | None,
) -> int:
    del arg1, arg2, source
    if dbname not in (None, "main", "temp"):
        return sqlite3.SQLITE_DENY
    if action in _SETUP_ALLOWED_ACTIONS:
        return sqlite3.SQLITE_OK
    return sqlite3.SQLITE_DENY


def _readonly_sqlite_authorizer(
    action: int,
    arg1: str | None,
    arg2: str | None,
    dbname: str | None,
    source: str | None,
) -> int:
    del arg2, source
    if dbname not in (None, "main", "temp"):
        return sqlite3.SQLITE_DENY
    if (
        action == sqlite3.SQLITE_FUNCTION
        and arg1 is not None
        and arg1.upper() in _FORBIDDEN_SQL_FUNCTIONS
    ):
        return sqlite3.SQLITE_DENY
    if action in (sqlite3.SQLITE_SELECT, sqlite3.SQLITE_READ, sqlite3.SQLITE_FUNCTION):
        return sqlite3.SQLITE_OK
    return sqlite3.SQLITE_DENY


def _canonicalize_sql_rows(
    rows: list[tuple[Any, ...]],
    *,
    ordered: bool,
) -> list[tuple[Any, ...]]:
    normalized: list[tuple[Any, ...]] = []
    for row in rows:
        cells: list[Any] = []
        for cell in row:
            if isinstance(cell, float):
                cells.append(("float", "nan" if math.isnan(cell) else round(cell, 9)))
            elif cell is None:
                cells.append(("null", ""))
            else:
                cells.append((type(cell).__name__, str(cell)))
        normalized.append(tuple(cells))
    if not ordered:
        normalized.sort()
    return normalized
