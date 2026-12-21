# Copyright 2026 Zuhal Karadavut
# SPDX-License-Identifier: Apache-2.0
"""Differential Python sandbox semantics verifier with AST delta-minimization."""

from __future__ import annotations

import ast
import copy
import json
import math
from pathlib import Path
from typing import Any

from invaria.core.models import Finding, GateReport, Severity, Verdict
from invaria.core.registry import register_gate
from invaria.packs.agent_data_safety._sandbox_ast import (
    _RUNTIME_SAFE_BUILTINS,
    _ReferenceOutcome,
    _ResourceGuardTransformer,
    _validate_restricted_ast,
)
from invaria.packs.agent_data_safety._sandbox_guards import (
    _ADD_GUARD_SLOT,
    _CALL_GUARD_SLOT,
    _DOMAIN,
    _ITER_GUARD_SLOT,
    _LSHIFT_GUARD_SLOT,
    _MAX_CANONICAL_DEPTH,
    _MAX_CODE_CHARS,
    _MAX_MINIMIZER_EVALS,
    _MOD_GUARD_SLOT,
    _MULT_GUARD_SLOT,
    _POW_GUARD_SLOT,
    _RESULT_SLOT,
    _ensure_sequence_not_scalar_container,
    _guarded_add,
    _guarded_lshift,
    _guarded_mod,
    _guarded_mult,
    _guarded_pow,
    _make_call_guard,
    _make_iter_guard,
    _UnsafeSandboxAstError,
)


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
    if len(code) > _MAX_CODE_CHARS:
        return _ReferenceOutcome(
            kind="unsafe",
            detail=f"Code length {len(code)} exceeds sandbox limit {_MAX_CODE_CHARS}.",
        )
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

    guarded_mod = _ResourceGuardTransformer().visit(copy.deepcopy(tree))
    assert isinstance(guarded_mod, ast.Module)
    exec_tree = guarded_mod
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

    iter_guard, iter_budget = _make_iter_guard()
    call_guard = _make_call_guard(iter_budget)
    namespace: dict[str, Any] = {
        "__builtins__": dict(_RUNTIME_SAFE_BUILTINS),
        _ADD_GUARD_SLOT: _guarded_add,
        _POW_GUARD_SLOT: _guarded_pow,
        _LSHIFT_GUARD_SLOT: _guarded_lshift,
        _MULT_GUARD_SLOT: _guarded_mult,
        _MOD_GUARD_SLOT: _guarded_mod,
        _ITER_GUARD_SLOT: iter_guard,
        _CALL_GUARD_SLOT: call_guard,
    }
    try:
        exec(compiled, namespace)
    except _UnsafeSandboxAstError as exc:
        return _ReferenceOutcome(kind="unsafe", detail=str(exc))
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
    cases: list[Any] = _ensure_sequence_not_scalar_container(
        params.get("cases", default_cases),
        "cases",
    )
    findings: list[Finding] = []

    mismatches = 0
    unsafe_cases = 0
    shortcuts = 0
    minimized_reproducers: list[str] = []

    for idx, case in enumerate(cases):
        subject = f"cases[{idx}]"
        if not isinstance(case, dict):
            unsafe_cases += 1
            findings.append(
                Finding(
                    code="SANDBOX_UNSAFE_AST",
                    severity=Severity.ERROR,
                    message=f"Case {idx} must be a dict containing 'code' and 'sandbox_outcome'.",
                    subject=subject,
                    remediation="Format each sandbox test case as a JSON object.",
                )
            )
            continue
        code = str(case.get("code", ""))
        raw_sb_outcome = case.get("sandbox_outcome", {})
        if not isinstance(raw_sb_outcome, dict):
            unsafe_cases += 1
            findings.append(
                Finding(
                    code="SANDBOX_UNSAFE_AST",
                    severity=Severity.ERROR,
                    message=f"Case {idx} 'sandbox_outcome' must be a dict.",
                    subject=subject,
                    remediation="Provide sandbox_outcome as {'kind': 'value'|'exception', ...}.",
                )
            )
            continue
        sandbox_outcome: dict[str, Any] = dict(raw_sb_outcome)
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
