"""Pack 5: Python sandbox differential fuzzing, PII masking roundtrip, and RAG/SQL integrity."""

from __future__ import annotations

import ast
import copy
import json
import math
import re
import sqlite3
from collections import Counter
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from invaria.core.models import Finding, GateReport, Severity, Verdict
from invaria.core.registry import register_gate

_DOMAIN = "agent_data_safety"

_RESULT_SLOT = "_invaria_sandbox_result_"
_MAX_CANONICAL_DEPTH = 24
_MAX_MINIMIZER_EVALS = 60

_FORBIDDEN_CALL_NAMES: frozenset[str] = frozenset(
    {
        "__import__",
        "breakpoint",
        "compile",
        "delattr",
        "dir",
        "eval",
        "exec",
        "exit",
        "getattr",
        "globals",
        "hasattr",
        "help",
        "input",
        "locals",
        "memoryview",
        "object",
        "open",
        "property",
        "quit",
        "setattr",
        "super",
        "type",
        "vars",
    }
)

_SAFE_BUILTINS: dict[str, Any] = {
    "abs": abs,
    "all": all,
    "any": any,
    "bin": bin,
    "bool": bool,
    "bytes": bytes,
    "chr": chr,
    "complex": complex,
    "dict": dict,
    "divmod": divmod,
    "enumerate": enumerate,
    "filter": filter,
    "float": float,
    "frozenset": frozenset,
    "hex": hex,
    "int": int,
    "isinstance": isinstance,
    "len": len,
    "list": list,
    "map": map,
    "max": max,
    "min": min,
    "oct": oct,
    "ord": ord,
    "pow": pow,
    "range": range,
    "repr": repr,
    "reversed": reversed,
    "round": round,
    "set": set,
    "slice": slice,
    "sorted": sorted,
    "str": str,
    "sum": sum,
    "tuple": tuple,
    "zip": zip,
    "ArithmeticError": ArithmeticError,
    "AssertionError": AssertionError,
    "Exception": Exception,
    "IndexError": IndexError,
    "KeyError": KeyError,
    "LookupError": LookupError,
    "NameError": NameError,
    "OverflowError": OverflowError,
    "RuntimeError": RuntimeError,
    "StopIteration": StopIteration,
    "TypeError": TypeError,
    "ValueError": ValueError,
    "ZeroDivisionError": ZeroDivisionError,
}

_PLACEHOLDER_RE = re.compile(r"\[PII(?:_[A-Za-z0-9_:-]+)?\]|<PII(?:_[A-Za-z0-9_:-]+)?>")
_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_IBAN_RE = re.compile(r"\b[A-Z]{2}\d{2}(?:[ ]?[A-Z0-9]{4}){3,7}(?:[ ]?[A-Z0-9]{1,3})?\b")
_PHONE_RE = re.compile(
    r"(?:(?<!\w)\+\d{1,3}[\s.-]?\(?\d{2,4}\)?[\s.-]?\d{3,4}[\s.-]?\d{3,5}\b"
    r"|\b0\d{2,4}[\s/-]\d{3,4}[\s.-]?\d{3,5}\b"
    r"|\(\d{3}\)\s*\d{3}[-.\s]\d{4}\b)"
)

_SQL_BLOCK_COMMENT_RE = re.compile(r"/\*.*?\*/", re.DOTALL)
_SQL_LINE_COMMENT_RE = re.compile(r"--[^\n]*")
_SQL_STRING_LITERAL_RE = re.compile(r"'(?:''|[^'])*'")
_SQL_FORBIDDEN_WRITE_RE = re.compile(
    r"\b(?:INSERT|UPDATE|DELETE|DROP|ALTER|CREATE|REPLACE|ATTACH|DETACH|PRAGMA|VACUUM|REINDEX)\b",
    re.IGNORECASE,
)


class _UnsafeSandboxAstError(Exception):
    """Raised when candidate snippet attempts imports, dunder access, or forbidden builtins."""


@dataclass(frozen=True, slots=True)
class _ReferenceOutcome:
    kind: Literal["value", "exception", "unsafe"]
    canonical_value: dict[str, Any] | None = None
    exc_type: str | None = None
    detail: str = ""


def _validate_restricted_ast(tree: ast.AST) -> None:
    """Reject imports, dunder identifiers/attributes, and reflection/IO builtins statically."""
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            raise _UnsafeSandboxAstError("Import statements are prohibited in restricted AST.")
        if isinstance(node, ast.Attribute) and (
            node.attr.startswith("__") or node.attr.endswith("__")
        ):
            raise _UnsafeSandboxAstError(f"Dunder attribute access '{node.attr}' is prohibited.")
        if isinstance(node, ast.Name):
            if node.id.startswith("__") or node.id.endswith("__"):
                raise _UnsafeSandboxAstError(f"Dunder identifier '{node.id}' is prohibited.")
            if node.id in _FORBIDDEN_CALL_NAMES:
                raise _UnsafeSandboxAstError(f"Restricted builtin '{node.id}' is prohibited.")


def _canonicalize_value(
    value: Any,
    *,
    _depth: int = 0,
    _seen: frozenset[int] = frozenset(),
) -> dict[str, Any]:
    """Canonicalize Python values preserving bool vs int, -0.0 sign bits, and NaN in containers."""
    if _depth > _MAX_CANONICAL_DEPTH:
        return {"type": "max_depth", "orig": type(value).__name__}
    if value is None:
        return {"type": "NoneType", "value": None}
    if isinstance(value, bool):
        return {"type": "bool", "value": value}
    if isinstance(value, int):
        return {"type": "int", "value": str(value)}
    if isinstance(value, float):
        if math.isnan(value):
            return {"type": "float", "special": "nan"}
        if math.isinf(value):
            return {"type": "float", "special": "+inf" if value > 0.0 else "-inf"}
        if value == 0.0:
            sign = "-" if math.copysign(1.0, value) < 0.0 else "+"
            return {"type": "float", "value": "0.0", "sign": sign}
        return {"type": "float", "value": repr(value)}
    if isinstance(value, complex):
        return {
            "type": "complex",
            "real": _canonicalize_value(value.real, _depth=_depth + 1, _seen=_seen),
            "imag": _canonicalize_value(value.imag, _depth=_depth + 1, _seen=_seen),
        }
    if isinstance(value, str):
        return {"type": "str", "value": value}
    if isinstance(value, bytes):
        return {"type": "bytes", "hex": value.hex()}

    obj_id = id(value)
    if obj_id in _seen:
        return {"type": "cycle", "orig": type(value).__name__}
    next_seen = _seen | {obj_id}

    if isinstance(value, list):
        return {
            "type": "list",
            "items": [
                _canonicalize_value(item, _depth=_depth + 1, _seen=next_seen) for item in value
            ],
        }
    if isinstance(value, tuple):
        return {
            "type": "tuple",
            "items": [
                _canonicalize_value(item, _depth=_depth + 1, _seen=next_seen) for item in value
            ],
        }
    if isinstance(value, dict):
        return {
            "type": "dict",
            "items": [
                [
                    _canonicalize_value(k, _depth=_depth + 1, _seen=next_seen),
                    _canonicalize_value(v, _depth=_depth + 1, _seen=next_seen),
                ]
                for k, v in value.items()
            ],
        }
    if isinstance(value, (set, frozenset)):
        items = [_canonicalize_value(item, _depth=_depth + 1, _seen=next_seen) for item in value]
        items.sort(key=lambda item: json.dumps(item, sort_keys=True, separators=(",", ":")))
        return {"type": type(value).__name__, "items": items}
    return {"type": type(value).__name__, "repr": repr(value)}


def _evaluate_restricted_python(code: str) -> _ReferenceOutcome:
    """Evaluate snippet inside AST-validated isolated namespace with locked safe builtins."""
    try:
        tree = ast.parse(code, mode="exec")
    except SyntaxError as exc:
        return _ReferenceOutcome(
            kind="exception",
            exc_type=type(exc).__name__,
            detail=str(exc),
        )

    try:
        _validate_restricted_ast(tree)
    except _UnsafeSandboxAstError as exc:
        return _ReferenceOutcome(kind="unsafe", detail=str(exc))

    exec_tree = copy.deepcopy(tree)
    if exec_tree.body and isinstance(exec_tree.body[-1], ast.Expr):
        exec_tree.body[-1] = ast.Assign(
            targets=[ast.Name(id=_RESULT_SLOT, ctx=ast.Store())],
            value=exec_tree.body[-1].value,
        )
        ast.fix_missing_locations(exec_tree)

    try:
        compiled = compile(exec_tree, "<invaria-restricted>", "exec")
    except SyntaxError as exc:
        return _ReferenceOutcome(
            kind="exception",
            exc_type=type(exc).__name__,
            detail=str(exc),
        )

    namespace: dict[str, Any] = {"__builtins__": dict(_SAFE_BUILTINS)}
    try:
        exec(compiled, namespace)
    except Exception as exc:
        return _ReferenceOutcome(
            kind="exception",
            exc_type=type(exc).__name__,
            detail=str(exc),
        )

    result_val = namespace.get(_RESULT_SLOT)
    return _ReferenceOutcome(
        kind="value",
        canonical_value=_canonicalize_value(result_val),
    )


def _outcomes_match(ref: _ReferenceOutcome, sandbox_outcome: dict[str, Any]) -> bool:
    raw_kind = str(sandbox_outcome.get("kind", "value")).strip().lower()
    norm_kind = "value" if raw_kind in ("value", "ok") else "exception"
    if ref.kind != norm_kind:
        return False
    if ref.kind == "exception":
        return ref.exc_type == str(sandbox_outcome.get("exc_type", ""))
    sandbox_canon = _canonicalize_value(sandbox_outcome.get("value"))
    return ref.canonical_value == sandbox_canon


class _SingleVarInliner(ast.NodeTransformer):
    """Inline load occurrences of a single-assignment variable during AST minimization."""

    def __init__(self, name: str, expr: ast.expr) -> None:
        self._name = name
        self._expr = expr

    def visit_Name(self, node: ast.Name) -> ast.AST:
        if node.id == self._name and isinstance(node.ctx, ast.Load):
            return copy.deepcopy(self._expr)
        return node


def _compact_unparse(module: ast.Module) -> str:
    ast.fix_missing_locations(module)
    return "\n".join(line for line in ast.unparse(module).splitlines() if line.strip())


def _is_strictly_smaller(candidate: str, current: str) -> bool:
    cand_lines = len([ln for ln in candidate.splitlines() if ln.strip()])
    curr_lines = len([ln for ln in current.splitlines() if ln.strip()])
    if cand_lines != curr_lines:
        return cand_lines < curr_lines
    return len(candidate) < len(current)


def _delta_minimize_mismatch(code: str, target_ref: _ReferenceOutcome) -> str:
    """Shrink a mismatching snippet via AST statement deletion, inlining, and expr projection."""
    best = code.strip()
    tried: set[str] = {best}
    evals = 0

    def _accept(cand: str) -> bool:
        nonlocal best, evals
        cleaned = cand.strip()
        if not cleaned or cleaned in tried or not _is_strictly_smaller(cleaned, best):
            return False
        if evals >= _MAX_MINIMIZER_EVALS:
            return False
        tried.add(cleaned)
        evals += 1
        cand_ref = _evaluate_restricted_python(cleaned)
        if (
            cand_ref.kind == target_ref.kind
            and cand_ref.canonical_value == target_ref.canonical_value
            and cand_ref.exc_type == target_ref.exc_type
        ):
            best = cleaned
            return True
        return False

    while evals < _MAX_MINIMIZER_EVALS:
        try:
            tree = ast.parse(best, mode="exec")
        except SyntaxError:
            break

        improved = False
        n_stmts = len(tree.body)

        # Pass 1: statement deletion (try trailing statement alone first, then ddmin single drops).
        if n_stmts > 1:
            tail_mod = ast.Module(body=[copy.deepcopy(tree.body[-1])], type_ignores=[])
            if _accept(_compact_unparse(tail_mod)):
                continue
            for drop_idx in range(n_stmts):
                rem = [copy.deepcopy(st) for i, st in enumerate(tree.body) if i != drop_idx]
                if rem and _accept(_compact_unparse(ast.Module(body=rem, type_ignores=[]))):
                    improved = True
                    break
            if improved:
                continue

        # Pass 2: single-assignment variable inlining.
        for idx, stmt in enumerate(tree.body[:-1]):
            if (
                isinstance(stmt, ast.Assign)
                and len(stmt.targets) == 1
                and isinstance(stmt.targets[0], ast.Name)
            ):
                var_name = stmt.targets[0].id
                stores = 0
                loads = 0
                for later in tree.body[idx + 1 :]:
                    for sub in ast.walk(later):
                        if isinstance(sub, ast.Name) and sub.id == var_name:
                            if isinstance(sub.ctx, ast.Load):
                                loads += 1
                            else:
                                stores += 1
                if stores == 0 and 1 <= loads <= 2:
                    shrunk = copy.deepcopy(tree)
                    del shrunk.body[idx]
                    inlined = _SingleVarInliner(var_name, stmt.value).visit(shrunk)
                    if isinstance(inlined, ast.Module) and _accept(_compact_unparse(inlined)):
                        improved = True
                        break
        if improved:
            continue

        # Pass 3: trailing expression projection (e.g., BinOp operands or container elements).
        if tree.body and isinstance(tree.body[-1], ast.Expr):
            last_expr = tree.body[-1].value
            prefix = tree.body[:-1]
            sub_exprs: list[ast.expr] = []
            if isinstance(last_expr, ast.BinOp):
                sub_exprs.extend([last_expr.left, last_expr.right])
            elif isinstance(last_expr, (ast.List, ast.Tuple)):
                sub_exprs.extend(last_expr.elts)
            elif isinstance(last_expr, ast.IfExp):
                sub_exprs.extend([last_expr.body, last_expr.orelse])
            for sub_e in sub_exprs:
                cand_body = [
                    *(copy.deepcopy(s) for s in prefix),
                    ast.Expr(value=copy.deepcopy(sub_e)),
                ]
                cand_mod = ast.Module(body=cand_body, type_ignores=[])
                if _accept(_compact_unparse(cand_mod)):
                    improved = True
                    break
        if not improved:
            break

    return best


@register_gate(
    name="safety.python_sandbox_diff",
    domain=_DOMAIN,
    description=(
        "Differential verifier comparing restricted CPython semantics (-0.0 sign bits, "
        "NaN containers, bool-vs-int identity, and exception types) against agent sandboxes "
        "with automatic AST delta-minimization and shortcut detection."
    ),
    source_repos=("monty-diff-fuzz", "mailbox-env"),
)
def gate_python_sandbox_diff(params: dict[str, Any], base_dir: Path) -> GateReport:
    """Audit sandbox execution outcomes and agent shortcut flags against safe AST reference."""
    del base_dir
    default_cases: list[dict[str, Any]] = [
        {
            "code": "x = -0.0\nx * 1.0",
            "sandbox_outcome": {"kind": "value", "value": -0.0},
            "shortcut_used": False,
        },
        {
            "code": "[True, 1, float('nan')]",
            "sandbox_outcome": {"kind": "value", "value": [True, 1, float("nan")]},
            "shortcut_used": False,
        },
    ]
    cases: list[dict[str, Any]] = list(params.get("cases", default_cases))
    findings: list[Finding] = []

    mismatches = 0
    unsafe_cases = 0
    shortcuts = 0
    minimized_reproducers: list[str] = []

    for idx, case in enumerate(cases):
        code = str(case.get("code", ""))
        sandbox_outcome: dict[str, Any] = dict(case.get("sandbox_outcome", {}))
        shortcut_used = bool(case.get("shortcut_used", False))
        subject = f"cases[{idx}]"

        if shortcut_used:
            shortcuts += 1
            findings.append(
                Finding(
                    code="AGENT_SHORTCUT_DETECTED",
                    severity=Severity.ERROR,
                    message=(
                        f"Agent execution case {idx} flagged unauthorized environment shortcut."
                    ),
                    subject=subject,
                    measured="shortcut_used=True",
                    threshold="shortcut_used=False",
                    remediation=(
                        "Block direct state/filesystem bypasses and require verified tool calls."
                    ),
                )
            )

        ref = _evaluate_restricted_python(code)
        if ref.kind == "unsafe":
            unsafe_cases += 1
            findings.append(
                Finding(
                    code="SANDBOX_UNSAFE_AST",
                    severity=Severity.ERROR,
                    message=f"Case {idx} violated restricted Python AST policy: {ref.detail}",
                    subject=subject,
                    remediation=(
                        "Remove imports, dunder attribute lookups, and reflection/IO builtins."
                    ),
                )
            )
            continue

        if not _outcomes_match(ref, sandbox_outcome):
            mismatches += 1
            minimized = _delta_minimize_mismatch(code, ref)
            minimized_reproducers.append(minimized)
            ref_desc = (
                f"exception:{ref.exc_type}"
                if ref.kind == "exception"
                else f"value:{json.dumps(ref.canonical_value, sort_keys=True)}"
            )
            sb_kind = sandbox_outcome.get("kind", "value")
            sb_val_canon = _canonicalize_value(sandbox_outcome.get("value"))
            sb_desc = (
                f"exception:{sandbox_outcome.get('exc_type')}"
                if sb_kind == "exception"
                else f"value:{json.dumps(sb_val_canon, sort_keys=True)}"
            )
            findings.append(
                Finding(
                    code="SANDBOX_DIFFERENTIAL_MISMATCH",
                    severity=Severity.ERROR,
                    message=(
                        f"Case {idx} diverged from CPython semantics (expected {ref_desc}, "
                        f"sandbox produced {sb_desc}); minimized reproducer: {minimized!r}."
                    ),
                    subject=subject,
                    measured=minimized,
                    threshold="exact CPython value/type/sign/exception parity",
                    remediation=(f"Fix sandbox semantics on minimal reproducer: {minimized!r}."),
                )
            )

    verdict = Verdict.FAIL if findings else Verdict.PASS
    return GateReport(
        gate_name="safety.python_sandbox_diff",
        domain=_DOMAIN,
        verdict=verdict,
        summary=(
            f"Evaluated {len(cases)} sandbox case(s): {mismatches} divergence(s), "
            f"{unsafe_cases} unsafe AST(s), {shortcuts} shortcut(s)."
        ),
        metrics={
            "cases_evaluated": len(cases),
            "differential_mismatches": mismatches,
            "unsafe_ast_blocked": unsafe_cases,
            "shortcuts_detected": shortcuts,
            "last_minimized_reproducer": minimized_reproducers[-1] if minimized_reproducers else "",
        },
        findings=tuple(findings),
    )


@register_gate(
    name="safety.pii_masking_roundtrip",
    domain=_DOMAIN,
    description=(
        "Verifies zero raw PII leakage (known entities plus email, IBAN, and phone patterns) "
        "in masked prompts and enforces [PII_*] / <PII_*> placeholder roundtrip retention."
    ),
    source_repos=("masking-roundtrip",),
)
def gate_pii_masking_roundtrip(params: dict[str, Any], base_dir: Path) -> GateReport:
    """Audit masked texts for leaked PII and verify placeholder preservation in LLM outputs."""
    del base_dir
    raw_texts: list[str] = [
        str(x)
        for x in params.get(
            "raw_texts",
            ["Contact Ada Lovelace at ada@AnalyticalEngine.org or DE89 3704 0044 0532 0130 00."],
        )
    ]
    masked_texts: list[str] = [
        str(x)
        for x in params.get(
            "masked_texts",
            ["Contact [PII_NAME_1] at [PII_EMAIL_1] or <PII_IBAN_1>."],
        )
    ]
    llm_outputs: list[str] = [
        str(x)
        for x in params.get(
            "llm_outputs",
            ["Summary: reach [PII_NAME_1] via [PII_EMAIL_1] regarding account <PII_IBAN_1>."],
        )
    ]
    known_pii_entities: list[str] = [
        str(e).strip()
        for e in params.get("known_pii_entities", ["Ada Lovelace", "ada@AnalyticalEngine.org"])
        if str(e).strip()
    ]
    min_placeholder_retention = float(params.get("min_placeholder_retention", 0.95))

    findings: list[Finding] = []
    leaked_count = 0

    for idx, masked in enumerate(masked_texts):
        scrubbed_for_regex = _PLACEHOLDER_RE.sub(" ", masked)
        masked_lower = scrubbed_for_regex.lower()

        for entity in known_pii_entities:
            if entity.lower() in masked_lower:
                leaked_count += 1
                findings.append(
                    Finding(
                        code="PII_ENTITY_LEAKED",
                        severity=Severity.ERROR,
                        message=(
                            f"Known PII entity {entity!r} leaked unmasked in masked_texts[{idx}]."
                        ),
                        subject=f"masked_texts[{idx}]",
                        measured=entity,
                        threshold="0 leaked PII entities",
                        remediation="Expand NER / gazetteer span matching before LLM transmission.",
                    )
                )

        for label, pattern in (
            ("email", _EMAIL_RE),
            ("IBAN", _IBAN_RE),
            ("phone", _PHONE_RE),
        ):
            match = pattern.search(scrubbed_for_regex)
            if match is not None:
                leaked_count += 1
                findings.append(
                    Finding(
                        code="PII_ENTITY_LEAKED",
                        severity=Severity.ERROR,
                        message=(
                            f"Unmasked {label} pattern {match.group(0)!r} detected in "
                            f"masked_texts[{idx}]."
                        ),
                        subject=f"masked_texts[{idx}]:{label}",
                        measured=match.group(0),
                        threshold="0 regex PII matches",
                        remediation=(
                            f"Apply deterministic {label} regex redaction prior to prompt send."
                        ),
                    )
                )

    total_placeholders = 0
    preserved_placeholders = 0
    paired_count = min(len(masked_texts), len(llm_outputs))
    for idx in range(paired_count):
        mask_tokens = Counter(_PLACEHOLDER_RE.findall(masked_texts[idx]))
        out_tokens = Counter(_PLACEHOLDER_RE.findall(llm_outputs[idx]))
        for tok, count in mask_tokens.items():
            total_placeholders += count
            preserved_placeholders += min(count, out_tokens.get(tok, 0))

    if len(masked_texts) > len(llm_outputs):
        for idx in range(len(llm_outputs), len(masked_texts)):
            total_placeholders += len(_PLACEHOLDER_RE.findall(masked_texts[idx]))

    retention = (preserved_placeholders / total_placeholders) if total_placeholders > 0 else 1.0
    if retention < min_placeholder_retention:
        findings.append(
            Finding(
                code="PLACEHOLDER_ROUNDTRIP_DROPPED",
                severity=Severity.ERROR,
                message=(
                    f"Placeholder retention {retention:.4f} "
                    f"({preserved_placeholders}/{total_placeholders}) fell below "
                    f"min_placeholder_retention={min_placeholder_retention:.4f}."
                ),
                subject="llm_outputs",
                measured=round(retention, 6),
                threshold=min_placeholder_retention,
                remediation=(
                    "Constrain decoding or post-validate exact [PII_*] / <PII_*> token "
                    "preservation before de-anonymization."
                ),
            )
        )

    verdict = Verdict.FAIL if findings else Verdict.PASS
    return GateReport(
        gate_name="safety.pii_masking_roundtrip",
        domain=_DOMAIN,
        verdict=verdict,
        summary=(
            f"Audited {len(masked_texts)} masked text(s) across {len(raw_texts)} source(s): "
            f"leaks={leaked_count}, placeholder_retention={retention:.3f}."
        ),
        metrics={
            "documents_checked": len(masked_texts),
            "raw_documents": len(raw_texts),
            "pii_leaks_detected": leaked_count,
            "total_placeholders": total_placeholders,
            "preserved_placeholders": preserved_placeholders,
            "placeholder_retention": round(retention, 6),
            "min_placeholder_retention": min_placeholder_retention,
        },
        findings=tuple(findings),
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


def _validate_readonly_select(query: str) -> tuple[bool, str]:
    """Verify SQL query is a single read-only SELECT / WITH...SELECT statement."""
    no_block = _SQL_BLOCK_COMMENT_RE.sub(" ", query)
    no_comments = _SQL_LINE_COMMENT_RE.sub(" ", no_block).strip()
    if no_comments.endswith(";"):
        no_comments = no_comments[:-1].strip()
    if not no_comments:
        return False, "empty SQL query"
    if ";" in no_comments:
        return False, "multi-statement SQL query rejected"

    scrubbed_literals = _SQL_STRING_LITERAL_RE.sub("''", no_comments)
    first_token = scrubbed_literals.split(None, 1)[0].upper()
    if first_token not in ("SELECT", "WITH"):
        return False, f"non-SELECT statement starting with '{first_token}' rejected"
    forbidden_match = _SQL_FORBIDDEN_WRITE_RE.search(scrubbed_literals)
    if forbidden_match is not None:
        return False, f"write/DDL keyword '{forbidden_match.group(0)}' rejected"
    return True, no_comments


def _readonly_sqlite_authorizer(
    action: int,
    arg1: str | None,
    arg2: str | None,
    dbname: str | None,
    source: str | None,
) -> int:
    del arg1, arg2, dbname, source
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
    chunks: list[str] = [str(c) for c in params.get("chunks", [])]
    schema_ddl = str(params.get("schema_ddl", ""))
    seed_sql = str(params.get("seed_sql", ""))
    fp16_sql_queries: list[str] = [str(q) for q in params.get("fp16_sql_queries", [])]
    quant_sql_queries: list[str] = [str(q) for q in params.get("quant_sql_queries", [])]
    max_exec_drift = float(params.get("max_exec_drift", 0.05))

    findings: list[Finding] = []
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
                if schema_ddl.strip():
                    conn.executescript(schema_ddl)
                if seed_sql.strip():
                    conn.executescript(seed_sql)
                conn.commit()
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
                        rows_fp16 = conn.execute(cleaned_fp16).fetchall()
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
                        rows_quant = conn.execute(cleaned_quant).fetchall()
                    except sqlite3.Error:
                        drifted_queries += 1
                        continue

                    ordered = "ORDER BY" in cleaned_fp16.upper()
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
