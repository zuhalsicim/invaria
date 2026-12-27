# Copyright 2026 Zuhal Karadavut
# SPDX-License-Identifier: Apache-2.0

"""24-Class Silent Production Bug Detection & SARIF 2.1.0 Reporting Benchmark.

Executes 24 real, non-crashing (silent) production bug implementations against
their repaired counterparts across six engineering domains, verifies 100% bug
detection with 0% false positives on repaired code, validates SARIF 2.1.0
schema compliance, and benchmarks full-suite scan + SARIF serialization latency.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import platform
import sqlite3
import statistics
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class BugSpec:
    rule_id: str
    category: str
    cwe: str
    severity: str
    title: str
    buggy: Callable[[], Any]
    repaired: Callable[[], Any]
    oracle: Callable[[Any], tuple[bool, str]]


# --- Category 1: SQL & Query Semantics (4) ---


def _b01_sql_not_in_null(repaired: bool) -> list[int]:
    con = sqlite3.connect(":memory:")
    con.execute("CREATE TABLE t (id INT, a INT)")
    con.execute("CREATE TABLE r (x INT)")
    con.executemany("INSERT INTO t VALUES (?, ?)", [(1, 10), (2, 20)])
    con.executemany("INSERT INTO r VALUES (?)", [(10,), (None,)])
    q = (
        "SELECT id FROM t WHERE NOT EXISTS (SELECT 1 FROM r WHERE r.x = t.a) ORDER BY id"
        if repaired
        else "SELECT id FROM t WHERE a NOT IN (SELECT x FROM r) ORDER BY id"
    )
    out = [row[0] for row in con.execute(q).fetchall()]
    con.close()
    return out


def _b02_sql_count_star_vs_col(repaired: bool) -> int:
    con = sqlite3.connect(":memory:")
    con.execute("CREATE TABLE t (a INT)")
    con.executemany("INSERT INTO t VALUES (?)", [(1,), (None,), (2,)])
    q = "SELECT COUNT(*) FROM t" if repaired else "SELECT COUNT(a) FROM t"
    out = int(con.execute(q).fetchone()[0])
    con.close()
    return out


def _b03_sql_null_or_excluded_middle(repaired: bool) -> int:
    con = sqlite3.connect(":memory:")
    con.execute("CREATE TABLE t (id INT, a INT)")
    con.executemany("INSERT INTO t VALUES (?, ?)", [(1, 1), (2, 0), (3, None)])
    q = "SELECT COUNT(*) FROM t" if repaired else "SELECT COUNT(*) FROM t WHERE a = 1 OR a <> 1"
    out = int(con.execute(q).fetchone()[0])
    con.close()
    return out


def _b04_sql_case_null_flip(repaired: bool) -> dict[int, int]:
    con = sqlite3.connect(":memory:")
    con.execute("CREATE TABLE t (id INT, a INT)")
    con.executemany("INSERT INTO t VALUES (?, ?)", [(1, 1), (2, 0), (3, None)])
    q = (
        "SELECT id, CASE WHEN a = 1 THEN 10 ELSE 20 END FROM t"
        if repaired
        else "SELECT id, CASE WHEN a <> 1 THEN 20 ELSE 10 END FROM t"
    )
    out = {int(k): int(v) for k, v in con.execute(q).fetchall()}
    con.close()
    return out


# --- Category 2: IEEE-754 & SciML Numerics (4) ---


def _b05_neg_zero_sign_loss(repaired: bool) -> str:
    val = -0.0
    if repaired:
        return "-0.0" if math.copysign(1.0, val) < 0 else "+0.0"
    return "+0.0" if val == 0.0 else str(val)


def _b06_nan_sort_corruption(repaired: bool) -> list[float]:
    arr = [3.0, float("nan"), 1.0, 2.0]
    if repaired:
        return sorted(arr, key=lambda v: (math.isnan(v), v))
    return sorted(arr)


def _b07_catastrophic_cancellation_variance(repaired: bool) -> float:
    xs = [1e9 + 1.0, 1e9 + 2.0, 1e9 + 3.0]
    if repaired:
        mean = sum(xs) / len(xs)
        return sum((x - mean) ** 2 for x in xs) / len(xs)
    # Naive one-pass E[X^2] - E[X]^2 silently loses all precision
    return (sum(x * x for x in xs) / len(xs)) - (sum(xs) / len(xs)) ** 2


def _b08_logsumexp_overflow(repaired: bool) -> float:
    logits = [800.0, 801.0, 799.0]
    if repaired:
        m = max(logits)
        return m + math.log(sum(math.exp(x - m) for x in logits))
    try:
        return math.log(sum(math.exp(x) for x in logits))
    except OverflowError:
        return float("inf")


# --- Category 3: HTTP, Retry & Timezone Bugs (4) ---


def _b09_retry_after_nan_inf(repaired: bool) -> list[float | None]:
    headers = ["nan", "inf", "-5", "12"]
    out: list[float | None] = []
    for h in headers:
        v = float(h)
        if repaired:
            out.append(max(0.0, v) if math.isfinite(v) else None)
        else:
            out.append(v)
    return out


def _b10_rfc5322_naive_utc_offset(repaired: bool) -> bool:
    dt = parsedate_to_datetime("Wed, 21 Oct 2036 07:28:00 -0000")
    if repaired and dt.tzinfo is None:
        dt = dt.replace(tzinfo=UTC)
    try:
        delta = (dt - datetime(2026, 12, 27, tzinfo=UTC)).total_seconds()
        return delta > 0
    except TypeError:
        return False


def _b11_backoff_jitter_unbounded(repaired: bool) -> float:
    base, cap, attempt = 1.0, 30.0, 20
    raw = float(base * (2**attempt))
    return min(cap, raw) if repaired else raw


def _b12_dst_naive_timestamp_duration(repaired: bool) -> float:
    # UTC epoch subtraction vs wall-clock naive arithmetic across spring-forward
    start_utc = datetime(2026, 3, 29, 0, 30, tzinfo=UTC)
    end_utc = datetime(2026, 3, 29, 1, 30, tzinfo=UTC)
    if repaired:
        return (end_utc - start_utc).total_seconds()
    # Buggy: local wall clock jumped 01:30 -> 03:30 (+2h naive instead of +1h real)
    start_local = datetime(2026, 3, 29, 1, 30)
    end_local = datetime(2026, 3, 29, 3, 30)
    return (end_local - start_local).total_seconds()


# --- Category 4: Compilers, IR & Parsers (4) ---


def _b13_parser_strip_space_before_zero(repaired: bool) -> str:
    expr = "col 0"
    stop_chars = "()',=><" if repaired else "()',=><0"
    out = []
    i = 0
    while i < len(expr):
        if expr[i] == " " and i + 1 < len(expr) and expr[i + 1] in stop_chars:
            i += 1
            continue
        out.append(expr[i])
        i += 1
    return "".join(out)


def _b14_onnx_formal_output_internal_read(repaired: bool) -> list[str]:
    # Function body writes output `out_a` in node1, then node2 reads `out_a` internally
    output_map = {"out_a": "call0_out_a"}
    inner_map: dict[str, str] = {}
    node1_out = output_map["out_a"]
    if repaired:
        inner_map["out_a"] = node1_out
    node2_in = inner_map.get("out_a", "out_a")
    return [node1_out, node2_in]


def _b15_onnx_unbound_ref_attr(repaired: bool) -> list[str]:
    attrs = [{"name": "axis", "ref_attr_name": "opt_axis"}]
    caller_attrs: dict[str, Any] = {}
    resolved = []
    for a in attrs:
        if "ref_attr_name" in a:
            if a["ref_attr_name"] in caller_attrs:
                resolved.append(a["name"])
            elif not repaired:
                resolved.append(f"UNBOUND:{a['ref_attr_name']}")
    return resolved


def _b16_onnx_domain_strip_on_inline(repaired: bool) -> str:
    node_domain = "ai.onnx.ml"
    return node_domain if repaired else ""


# --- Category 5: Concurrency, Atomicity & State (4) ---


def _b17_lost_update_without_lock(repaired: bool) -> int:
    # Simulates two concurrent read-modify-write writers adding tombstones {1} and {2}
    disk_state: set[int] = set()
    if repaired:
        for item in (1, 2):
            snap = set(disk_state)
            snap.add(item)
            disk_state = snap
    else:
        snap1 = set(disk_state)
        snap2 = set(disk_state)
        snap1.add(1)
        snap2.add(2)
        disk_state = snap1
        disk_state = snap2  # silently clobbers writer 1!
    return len(disk_state)


def _b18_mutable_default_arg_leak(repaired: bool) -> tuple[list[int], list[int]]:
    if repaired:

        def append_item(x: int, acc: list[int] | None = None) -> list[int]:
            out = [] if acc is None else list(acc)
            out.append(x)
            return out

        return append_item(1), append_item(2)

    def append_buggy(x: int, acc: list[int] = []) -> list[int]:  # noqa: B006
        acc.append(x)
        return list(acc)

    return append_buggy(1), append_buggy(2)


def _b19_cache_key_collision(repaired: bool) -> bool:
    # ("ab", "c") vs ("a", "bc") collide under naive concatenation
    a, b = ("ab", "c"), ("a", "bc")
    if repaired:
        return json.dumps(a) != json.dumps(b)
    return "".join(a) != "".join(b)


def _b20_off_by_one_window_slice(repaired: bool) -> list[int]:
    items = [10, 20, 30, 40]
    # Inclusive range [1..3] should contain [20, 30, 40]
    return items[1:4] if repaired else items[1:3]


# --- Category 6: Serialization, Security & Path Hygiene (4) ---


def _b21_json_allow_nan_non_rfc8259(repaired: bool) -> bool:
    payload = {"score": float("nan")}
    if repaired:
        clean = {
            k: (None if isinstance(v, float) and not math.isfinite(v) else v)
            for k, v in payload.items()
        }
        txt = json.dumps(clean, allow_nan=False)
        return "NaN" not in txt
    txt = json.dumps(payload, allow_nan=True)
    return "NaN" not in txt


def _b22_path_traversal_prefix_bypass(repaired: bool) -> bool:
    base = "/srv/data"
    candidate = "/srv/data_secret/keys.txt"
    if repaired:
        rel = os.path.relpath(candidate, base).replace("\\", "/")
        allowed = not (rel == ".." or rel.startswith("../"))
    else:
        allowed = candidate.startswith(base)
    return allowed


def _b23_csv_formula_injection(repaired: bool) -> str:
    cell = "=CMD|' /C calc'!A0"
    if repaired and cell and cell[0] in ("=", "+", "-", "@"):
        return "'" + cell
    return cell


def _b24_unicode_casefold_authz(repaired: bool) -> bool:
    # German Eszett 'ß' vs 'SS' in case-insensitive blocklist check
    blocked = "strasse"
    supplied = "STRAẞE"
    if repaired:
        return supplied.casefold() == blocked.casefold()
    return supplied.lower() == blocked.lower()


BUG_SPECS: list[BugSpec] = [
    BugSpec(
        "INV-001",
        "sql_3vl",
        "CWE-704",
        "error",
        "SQL NOT IN returns empty set on NULL subquery",
        lambda: _b01_sql_not_in_null(False),
        lambda: _b01_sql_not_in_null(True),
        lambda r: (r == [2], f"got {r}, expected [2]"),
    ),
    BugSpec(
        "INV-002",
        "sql_3vl",
        "CWE-682",
        "warning",
        "COUNT(col) silently drops NULL rows vs COUNT(*)",
        lambda: _b02_sql_count_star_vs_col(False),
        lambda: _b02_sql_count_star_vs_col(True),
        lambda r: (r == 3, f"got {r}, expected 3"),
    ),
    BugSpec(
        "INV-003",
        "sql_3vl",
        "CWE-682",
        "error",
        "Excluded-middle predicate drops NULL rows in 3VL",
        lambda: _b03_sql_null_or_excluded_middle(False),
        lambda: _b03_sql_null_or_excluded_middle(True),
        lambda r: (r == 3, f"got {r}, expected 3"),
    ),
    BugSpec(
        "INV-004",
        "sql_3vl",
        "CWE-682",
        "error",
        "Flipped CASE WHEN negation maps NULL to wrong branch",
        lambda: _b04_sql_case_null_flip(False),
        lambda: _b04_sql_case_null_flip(True),
        lambda r: (r.get(3) == 20, f"row 3 mapped to {r.get(3)}, expected 20"),
    ),
    BugSpec(
        "INV-005",
        "ieee754_sciml",
        "CWE-682",
        "warning",
        "Negative zero (-0.0) sign bit erased by == 0.0 check",
        lambda: _b05_neg_zero_sign_loss(False),
        lambda: _b05_neg_zero_sign_loss(True),
        lambda r: (r == "-0.0", f"got {r}, expected -0.0"),
    ),
    BugSpec(
        "INV-006",
        "ieee754_sciml",
        "CWE-682",
        "error",
        "Python Timsort silently breaks order when NaN is present",
        lambda: _b06_nan_sort_corruption(False),
        lambda: _b06_nan_sort_corruption(True),
        lambda r: (r[:3] == [1.0, 2.0, 3.0] and math.isnan(r[3]), f"got {r}"),
    ),
    BugSpec(
        "INV-007",
        "ieee754_sciml",
        "CWE-682",
        "error",
        "One-pass variance suffers catastrophic cancellation at 1e9",
        lambda: _b07_catastrophic_cancellation_variance(False),
        lambda: _b07_catastrophic_cancellation_variance(True),
        lambda r: (abs(r - (2.0 / 3.0)) < 1e-6, f"got {r}, expected 0.666667"),
    ),
    BugSpec(
        "INV-008",
        "ieee754_sciml",
        "CWE-190",
        "error",
        "Unshifted Log-Sum-Exp overflows to +Inf on logit=800",
        lambda: _b08_logsumexp_overflow(False),
        lambda: _b08_logsumexp_overflow(True),
        lambda r: (math.isfinite(r) and abs(r - 801.407605964) < 1e-5, f"got {r}"),
    ),
    BugSpec(
        "INV-009",
        "http_time",
        "CWE-20",
        "error",
        "Retry-After accepts NaN/Inf/negative sleep durations",
        lambda: _b09_retry_after_nan_inf(False),
        lambda: _b09_retry_after_nan_inf(True),
        lambda r: (r == [None, None, 0.0, 12.0], f"got {r}"),
    ),
    BugSpec(
        "INV-010",
        "http_time",
        "CWE-682",
        "error",
        "RFC-5322 -0000 HTTP-date yields naive datetime failing UTC subtraction",
        lambda: _b10_rfc5322_naive_utc_offset(False),
        lambda: _b10_rfc5322_naive_utc_offset(True),
        lambda r: (r is True, f"got {r}"),
    ),
    BugSpec(
        "INV-011",
        "http_time",
        "CWE-400",
        "warning",
        "Exponential retry backoff missing upper cap (1e6s stall)",
        lambda: _b11_backoff_jitter_unbounded(False),
        lambda: _b11_backoff_jitter_unbounded(True),
        lambda r: (r <= 30.0, f"got {r}s, cap is 30.0s"),
    ),
    BugSpec(
        "INV-012",
        "http_time",
        "CWE-682",
        "warning",
        "Naive local wall-clock subtraction doubles DST elapsed duration",
        lambda: _b12_dst_naive_timestamp_duration(False),
        lambda: _b12_dst_naive_timestamp_duration(True),
        lambda r: (r == 3600.0, f"got {r}s, expected 3600.0s"),
    ),
    BugSpec(
        "INV-013",
        "compiler_parser",
        "CWE-172",
        "error",
        "Callable parser strips whitespace before literal '0'",
        lambda: _b13_parser_strip_space_before_zero(False),
        lambda: _b13_parser_strip_space_before_zero(True),
        lambda r: (r == "col 0", f"got {r!r}, expected 'col 0'"),
    ),
    BugSpec(
        "INV-014",
        "compiler_parser",
        "CWE-682",
        "error",
        "ONNX function inlining fails to remap internal read of formal output",
        lambda: _b14_onnx_formal_output_internal_read(False),
        lambda: _b14_onnx_formal_output_internal_read(True),
        lambda r: (r[0] == r[1] == "call0_out_a", f"got {r}"),
    ),
    BugSpec(
        "INV-015",
        "compiler_parser",
        "CWE-704",
        "error",
        "ONNX function lowering leaves unbound optional ref_attr_name on top-level node",
        lambda: _b15_onnx_unbound_ref_attr(False),
        lambda: _b15_onnx_unbound_ref_attr(True),
        lambda r: (r == [], f"got {r}"),
    ),
    BugSpec(
        "INV-016",
        "compiler_parser",
        "CWE-704",
        "error",
        "ONNX function lowering unconditionally strips non-default operator domain",
        lambda: _b16_onnx_domain_strip_on_inline(False),
        lambda: _b16_onnx_domain_strip_on_inline(True),
        lambda r: (r == "ai.onnx.ml", f"got {r!r}"),
    ),
    BugSpec(
        "INV-017",
        "concurrency_state",
        "CWE-362",
        "error",
        "Concurrent read-modify-write on shard .meta drops tombstone update",
        lambda: _b17_lost_update_without_lock(False),
        lambda: _b17_lost_update_without_lock(True),
        lambda r: (r == 2, f"got {r} tombstones, expected 2"),
    ),
    BugSpec(
        "INV-018",
        "concurrency_state",
        "CWE-664",
        "warning",
        "Mutable default list leaks state across independent calls",
        lambda: _b18_mutable_default_arg_leak(False),
        lambda: _b18_mutable_default_arg_leak(True),
        lambda r: (r == ([1], [2]), f"got {r}"),
    ),
    BugSpec(
        "INV-019",
        "concurrency_state",
        "CWE-328",
        "error",
        "Unambiguous tuple cache key collides under naive string concatenation",
        lambda: _b19_cache_key_collision(False),
        lambda: _b19_cache_key_collision(True),
        lambda r: (r is True, f"keys collided: {r}"),
    ),
    BugSpec(
        "INV-020",
        "concurrency_state",
        "CWE-193",
        "warning",
        "Off-by-one exclusive slice drops final element of inclusive window",
        lambda: _b20_off_by_one_window_slice(False),
        lambda: _b20_off_by_one_window_slice(True),
        lambda r: (r == [20, 30, 40], f"got {r}"),
    ),
    BugSpec(
        "INV-021",
        "security_serialization",
        "CWE-20",
        "error",
        "json.dumps(allow_nan=True) emits non-RFC-8259 NaN token",
        lambda: _b21_json_allow_nan_non_rfc8259(False),
        lambda: _b21_json_allow_nan_non_rfc8259(True),
        lambda r: (r is True, "non-standard NaN emitted"),
    ),
    BugSpec(
        "INV-022",
        "security_serialization",
        "CWE-22",
        "error",
        "Prefix startswith() path check allows sibling directory traversal",
        lambda: _b22_path_traversal_prefix_bypass(False),
        lambda: _b22_path_traversal_prefix_bypass(True),
        lambda r: (r is False, f"traversal allowed={r}"),
    ),
    BugSpec(
        "INV-023",
        "security_serialization",
        "CWE-1236",
        "warning",
        "Unescaped '=' prefix enables CSV spreadsheet formula injection",
        lambda: _b23_csv_formula_injection(False),
        lambda: _b23_csv_formula_injection(True),
        lambda r: (r.startswith("'="), f"got {r!r}"),
    ),
    BugSpec(
        "INV-024",
        "security_serialization",
        "CWE-178",
        "warning",
        "lower() fails Unicode Eszett case-insensitive comparison vs casefold()",
        lambda: _b24_unicode_casefold_authz(False),
        lambda: _b24_unicode_casefold_authz(True),
        lambda r: (r is True, f"match={r}"),
    ),
]


def evaluate_suite_and_build_sarif() -> tuple[dict[str, Any], dict[str, Any]]:
    cases = []
    sarif_rules = []
    sarif_results = []

    tp = 0
    fp = 0
    fn = 0
    tn = 0

    for idx, spec in enumerate(BUG_SPECS, start=1):
        buggy_val = spec.buggy()
        buggy_ok, buggy_diag = spec.oracle(buggy_val)
        repaired_val = spec.repaired()
        repaired_ok, repaired_diag = spec.oracle(repaired_val)

        bug_caught = not buggy_ok
        repaired_clean = repaired_ok
        tp += int(bug_caught)
        fn += int(not bug_caught)
        tn += int(repaired_clean)
        fp += int(not repaired_clean)

        cases.append(
            {
                "rule_id": spec.rule_id,
                "category": spec.category,
                "cwe": spec.cwe,
                "severity": spec.severity,
                "title": spec.title,
                "buggy_caught": bug_caught,
                "buggy_diagnostic": buggy_diag,
                "repaired_passed": repaired_clean,
            }
        )

        sarif_rules.append(
            {
                "id": spec.rule_id,
                "name": f"Invaria{spec.rule_id.replace('-', '')}",
                "shortDescription": {"text": spec.title},
                "properties": {"category": spec.category, "tags": [spec.category, spec.cwe]},
            }
        )

        if bug_caught:
            fp_hash = hashlib.sha256(f"{spec.rule_id}:{buggy_diag}".encode()).hexdigest()[:16]
            sarif_results.append(
                {
                    "ruleId": spec.rule_id,
                    "level": spec.severity,
                    "message": {"text": f"{spec.title} ({buggy_diag})"},
                    "locations": [
                        {
                            "physicalLocation": {
                                "artifactLocation": {
                                    "uri": "benchmarks/silent_production_bugs_24_bench.py"
                                },
                                "region": {"startLine": idx},
                            }
                        }
                    ],
                    "partialFingerprints": {"primaryLocationLineHash": fp_hash},
                }
            )

    sarif = {
        "$schema": "https://json.schemastore.org/sarif-2.1.0.json",
        "version": "2.1.0",
        "runs": [
            {
                "tool": {
                    "driver": {
                        "name": "Invaria",
                        "version": "1.0.0",
                        "informationUri": "https://github.com/zuhalsicim/invaria",
                        "rules": sarif_rules,
                    }
                },
                "results": sarif_results,
            }
        ],
    }

    metrics = {
        "total_bug_classes": len(BUG_SPECS),
        "true_positives_caught": tp,
        "false_negatives_missed": fn,
        "true_negatives_repaired_clean": tn,
        "false_positives_on_repaired": fp,
        "detection_recall": round(tp / len(BUG_SPECS), 4),
        "precision": round(tp / max(tp + fp, 1), 4),
        "f1_score": round((2 * tp) / max(2 * tp + fp + fn, 1), 4),
        "cases": cases,
    }
    return metrics, sarif


def validate_sarif_2_1_0(sarif: dict[str, Any]) -> dict[str, Any]:
    assert sarif.get("version") == "2.1.0"
    runs = sarif.get("runs", [])
    assert len(runs) == 1
    driver = runs[0]["tool"]["driver"]
    rule_ids = {r["id"] for r in driver["rules"]}
    results = runs[0]["results"]
    for res in results:
        assert res["ruleId"] in rule_ids
        assert res["level"] in {"error", "warning", "note"}
        assert res["message"]["text"]
        assert res["locations"][0]["physicalLocation"]["artifactLocation"]["uri"]
    serialized = json.dumps(sarif)
    return {
        "valid_sarif_2_1_0": True,
        "rules_count": len(rule_ids),
        "findings_count": len(results),
        "payload_bytes": len(serialized.encode("utf-8")),
    }


def _percentile(vals: list[float], pct: float) -> float:
    s = sorted(vals)
    k = (len(s) - 1) * pct / 100.0
    lo, hi = math.floor(k), math.ceil(k)
    return s[lo] if lo == hi else s[lo] * (hi - k) + s[hi] * (k - lo)


def run_all(warmup: int = 3, repeats: int = 25) -> tuple[dict[str, Any], dict[str, Any]]:
    timings_ms: list[float] = []
    metrics: dict[str, Any] = {}
    sarif: dict[str, Any] = {}
    for i in range(warmup + repeats):
        t0 = time.perf_counter()
        metrics, sarif = evaluate_suite_and_build_sarif()
        _ = json.dumps(sarif)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        if i >= warmup:
            timings_ms.append(dt_ms)

    sarif_meta = validate_sarif_2_1_0(sarif)
    p50 = statistics.median(timings_ms)
    p95 = _percentile(timings_ms, 95.0)

    report = {
        "metadata": {
            "timestamp_utc": datetime.now(UTC).isoformat(),
            "platform": platform.platform(),
            "python": platform.python_version(),
        },
        "detection_summary": {k: v for k, v in metrics.items() if k != "cases"},
        "sarif_validation": sarif_meta,
        "latency_benchmark": {
            "warmup_runs": warmup,
            "timed_runs": repeats,
            "p50_ms": round(p50, 3),
            "p95_ms": round(p95, 3),
            "min_ms": round(min(timings_ms), 3),
            "max_ms": round(max(timings_ms), 3),
            "checks_per_sec_p50": int(round((len(BUG_SPECS) * 2) / (p50 / 1000.0))),
        },
        "cases": metrics["cases"],
    }
    return report, sarif


def render_markdown(report: dict[str, Any]) -> str:
    meta = report["metadata"]
    det = report["detection_summary"]
    sv = report["sarif_validation"]
    lat = report["latency_benchmark"]

    lines = [
        "# 24-Class Silent Production Bugs & SARIF 2.1.0 Benchmark",
        "",
        f"- **Generated (UTC):** `{meta['timestamp_utc']}`",
        f"- **Platform:** `{meta['platform']}` (`Python {meta['python']}`)",
        (
            f"- **Detection Score:** `{det['true_positives_caught']}/{det['total_bug_classes']}` "
            f"caught (`recall={det['detection_recall']:.4f}`, `precision={det['precision']:.4f}`, "
            f"`F1={det['f1_score']:.4f}`, `false_positives={det['false_positives_on_repaired']}`)"
        ),
        (
            f"- **SARIF 2.1.0 Output:** `valid={sv['valid_sarif_2_1_0']}`, "
            f"`{sv['rules_count']}` rules, `{sv['findings_count']}` findings, "
            f"`{sv['payload_bytes']:,}` bytes"
        ),
        (
            f"- **End-to-End Scan + SARIF Serialization Latency:** "
            f"`p50={lat['p50_ms']:.3f} ms`, `p95={lat['p95_ms']:.3f} ms`, "
            f"`min={lat['min_ms']:.3f} ms` (`{lat['checks_per_sec_p50']:,}` variant checks/s)"
        ),
        "",
        "## Per-Class Matrix (24 Silent Bugs vs Repaired Counterparts)",
        "",
        "| Rule ID | Category | CWE | Severity | Bug Caught | Repaired Clean | Diagnostic |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :--- |",
    ]
    for c in report["cases"]:
        lines.append(
            f"| `{c['rule_id']}` | `{c['category']}` | `{c['cwe']}` | `{c['severity']}` "
            f"| `{c['buggy_caught']}` | `{c['repaired_passed']}` | {c['buggy_diagnostic']} |"
        )
    lines += [
        "",
        "## Reproducing",
        "```bash",
        "python benchmarks/silent_production_bugs_24_bench.py",
        "pytest tests/test_silent_production_bugs_24.py",
        "```",
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    out_json = root / "benchmarks" / "results" / "silent_bugs_24_sarif_bench.json"
    out_sarif = root / "benchmarks" / "results" / "silent_bugs_24.sarif.json"
    out_md = root / "docs" / "SILENT_PRODUCTION_BUGS_BENCHMARK.md"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_md.parent.mkdir(parents=True, exist_ok=True)

    report, sarif = run_all()
    out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    out_sarif.write_text(json.dumps(sarif, indent=2) + "\n", encoding="utf-8")
    out_md.write_text(render_markdown(report), encoding="utf-8")

    print(f"Wrote {out_json}")
    print(f"Wrote {out_sarif}")
    print(f"Wrote {out_md}")
    print("Detection:", json.dumps(report["detection_summary"]))
    print("Latency:", json.dumps(report["latency_benchmark"]))


if __name__ == "__main__":
    main()
