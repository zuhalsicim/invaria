# Copyright 2026 Zuhal Karadavut
# SPDX-License-Identifier: Apache-2.0
"""Restricted AST whitelist and resource-guard instrumentation transformer."""

from __future__ import annotations

import ast
import math
from dataclasses import dataclass
from typing import Any, Literal

from invaria.packs.agent_data_safety._sandbox_guards import (
    _ADD_GUARD_SLOT,
    _CALL_GUARD_SLOT,
    _ITER_GUARD_SLOT,
    _LSHIFT_GUARD_SLOT,
    _MAX_AST_NODES,
    _MAX_EXP,
    _MAX_ITER_STEPS,
    _MAX_SEQ_LEN,
    _MAX_SHIFT,
    _MOD_GUARD_SLOT,
    _MULT_GUARD_SLOT,
    _POW_GUARD_SLOT,
    _check_int_bits,
    _guarded_bytes,
    _guarded_pow,
    _guarded_range,
    _UnsafeSandboxAstError,
)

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
        "format",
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


_FORBIDDEN_ATTR_NAMES: frozenset[str] = frozenset(
    {
        "ag_await",
        "ag_code",
        "ag_frame",
        "cr_await",
        "cr_code",
        "cr_frame",
        "f_back",
        "f_builtins",
        "f_code",
        "f_globals",
        "f_locals",
        "format",
        "format_map",
        "func_closure",
        "func_code",
        "func_defaults",
        "func_globals",
        "gi_code",
        "gi_frame",
        "gi_yieldfrom",
        "mro",
        "tb_frame",
        "tb_next",
    }
)


_ALLOWED_AST_NODES: tuple[type[ast.AST], ...] = (
    ast.Module,
    ast.Expr,
    ast.Assign,
    ast.AugAssign,
    ast.Constant,
    ast.List,
    ast.Tuple,
    ast.Set,
    ast.Dict,
    ast.Starred,
    ast.Name,
    ast.Load,
    ast.Store,
    ast.UnaryOp,
    ast.UAdd,
    ast.USub,
    ast.Not,
    ast.Invert,
    ast.BinOp,
    ast.Add,
    ast.Sub,
    ast.Mult,
    ast.Div,
    ast.FloorDiv,
    ast.Mod,
    ast.Pow,
    ast.LShift,
    ast.RShift,
    ast.BitOr,
    ast.BitXor,
    ast.BitAnd,
    ast.BoolOp,
    ast.And,
    ast.Or,
    ast.Compare,
    ast.Eq,
    ast.NotEq,
    ast.Lt,
    ast.LtE,
    ast.Gt,
    ast.GtE,
    ast.Is,
    ast.IsNot,
    ast.In,
    ast.NotIn,
    ast.IfExp,
    ast.Subscript,
    ast.Slice,
    ast.Call,
    ast.keyword,
    ast.Attribute,
    ast.ListComp,
    ast.SetComp,
    ast.DictComp,
    ast.comprehension,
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


_RUNTIME_SAFE_BUILTINS: dict[str, Any] = {
    **_SAFE_BUILTINS,
    "bytes": _guarded_bytes,
    "pow": _guarded_pow,
    "range": _guarded_range,
}


def _extract_static_number(expr: ast.expr) -> int | float | None:
    if isinstance(expr, ast.Constant) and isinstance(expr.value, (int, float)):
        if isinstance(expr.value, bool):
            return None
        return expr.value
    if (
        isinstance(expr, ast.UnaryOp)
        and isinstance(expr.op, (ast.UAdd, ast.USub))
        and isinstance(expr.operand, ast.Constant)
        and isinstance(expr.operand.value, (int, float))
        and not isinstance(expr.operand.value, bool)
    ):
        val = expr.operand.value
        return -val if isinstance(expr.op, ast.USub) else val
    return None


class _ResourceGuardTransformer(ast.NodeTransformer):
    """Wrap binary arithmetic, repetition, calls, and comprehensions in resource guards."""

    def visit_BinOp(self, node: ast.BinOp) -> ast.AST:
        self.generic_visit(node)
        slot = self._slot_for_op(node.op)
        if slot is None:
            return node
        return ast.Call(
            func=ast.Name(id=slot, ctx=ast.Load()),
            args=[node.left, node.right],
            keywords=[],
        )

    def visit_AugAssign(self, node: ast.AugAssign) -> ast.AST:
        self.generic_visit(node)
        slot = self._slot_for_op(node.op)
        if slot is None or not isinstance(node.target, ast.Name):
            return node
        return ast.Assign(
            targets=[ast.Name(id=node.target.id, ctx=ast.Store())],
            value=ast.Call(
                func=ast.Name(id=slot, ctx=ast.Load()),
                args=[ast.Name(id=node.target.id, ctx=ast.Load()), node.value],
                keywords=[],
            ),
        )

    def visit_comprehension(self, node: ast.comprehension) -> ast.AST:
        self.generic_visit(node)
        node.iter = ast.Call(
            func=ast.Name(id=_ITER_GUARD_SLOT, ctx=ast.Load()),
            args=[node.iter],
            keywords=[],
        )
        return node

    def visit_Call(self, node: ast.Call) -> ast.AST:
        self.generic_visit(node)
        return ast.Call(
            func=ast.Name(id=_CALL_GUARD_SLOT, ctx=ast.Load()),
            args=[node.func, *node.args],
            keywords=node.keywords,
        )

    @staticmethod
    def _slot_for_op(op: ast.operator) -> str | None:
        if isinstance(op, ast.Add):
            return _ADD_GUARD_SLOT
        if isinstance(op, ast.Pow):
            return _POW_GUARD_SLOT
        if isinstance(op, ast.LShift):
            return _LSHIFT_GUARD_SLOT
        if isinstance(op, ast.Mult):
            return _MULT_GUARD_SLOT
        if isinstance(op, ast.Mod):
            return _MOD_GUARD_SLOT
        return None


@dataclass(frozen=True, slots=True)
class _ReferenceOutcome:
    kind: Literal["value", "exception", "unsafe"]
    canonical_value: dict[str, Any] | None = None
    exc_type: str | None = None
    detail: str = ""


def _validate_restricted_ast(tree: ast.AST) -> None:
    """Enforce strict AST node allowlist, block underscore attributes, and reject static bombs."""
    nodes = list(ast.walk(tree))
    if len(nodes) > _MAX_AST_NODES:
        raise _UnsafeSandboxAstError(
            f"AST node count {len(nodes)} exceeds sandbox limit {_MAX_AST_NODES}."
        )

    for node in nodes:
        if not isinstance(node, _ALLOWED_AST_NODES):
            raise _UnsafeSandboxAstError(
                f"AST construct '{type(node).__name__}' is prohibited in restricted sandbox."
            )
        if isinstance(node, ast.comprehension) and node.is_async:
            raise _UnsafeSandboxAstError("Async comprehensions are prohibited in sandbox.")
        if isinstance(node, ast.AugAssign) and not isinstance(node.target, ast.Name):
            raise _UnsafeSandboxAstError("Augmented assignment is restricted to simple names.")
        if isinstance(node, ast.Attribute) and (
            node.attr.startswith("_")
            or node.attr.endswith("__")
            or node.attr in _FORBIDDEN_ATTR_NAMES
        ):
            raise _UnsafeSandboxAstError(
                f"Restricted attribute access '{node.attr}' is prohibited."
            )
        if isinstance(node, ast.Name):
            if node.id.startswith("_") or node.id.endswith("__"):
                raise _UnsafeSandboxAstError(
                    f"Underscore/dunder identifier '{node.id}' is prohibited."
                )
            if node.id in _FORBIDDEN_CALL_NAMES:
                raise _UnsafeSandboxAstError(f"Restricted builtin '{node.id}' is prohibited.")
        if isinstance(node, ast.Constant):
            _check_int_bits(node.value)
            if isinstance(node.value, (str, bytes)) and len(node.value) > _MAX_SEQ_LEN:
                raise _UnsafeSandboxAstError("Literal length exceeds sandbox cap.")
        if isinstance(node, ast.BinOp):
            if isinstance(node.op, ast.Pow):
                exp_num = _extract_static_number(node.right)
                if (
                    exp_num is not None
                    and math.isfinite(float(exp_num))
                    and abs(float(exp_num)) > _MAX_EXP
                ):
                    raise _UnsafeSandboxAstError(
                        f"Power exponent {exp_num} exceeds sandbox limit {_MAX_EXP}."
                    )
            elif isinstance(node.op, ast.LShift):
                shift_num = _extract_static_number(node.right)
                if isinstance(shift_num, int) and shift_num > _MAX_SHIFT:
                    raise _UnsafeSandboxAstError(
                        f"Bit-shift count {shift_num} exceeds sandbox limit {_MAX_SHIFT}."
                    )
            elif isinstance(node.op, ast.Mult):
                left_num = _extract_static_number(node.left)
                right_num = _extract_static_number(node.right)
                has_huge_mult = (isinstance(right_num, int) and right_num > _MAX_SEQ_LEN) or (
                    isinstance(left_num, int) and left_num > _MAX_SEQ_LEN
                )
                has_seq_operand = isinstance(
                    node.left, (ast.Constant, ast.List, ast.Tuple)
                ) or isinstance(node.right, (ast.Constant, ast.List, ast.Tuple))
                if has_huge_mult and has_seq_operand:
                    raise _UnsafeSandboxAstError(
                        "Static sequence repetition or product exceeds sandbox cap."
                    )
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            if node.func.id == "pow" and len(node.args) == 2:
                exp_num = _extract_static_number(node.args[1])
                if (
                    exp_num is not None
                    and math.isfinite(float(exp_num))
                    and abs(float(exp_num)) > _MAX_EXP
                ):
                    raise _UnsafeSandboxAstError(
                        f"pow() exponent {exp_num} exceeds sandbox limit {_MAX_EXP}."
                    )
            elif node.func.id == "range" and 1 <= len(node.args) <= 3:
                static_args = [_extract_static_number(a) for a in node.args]
                if all(isinstance(v, int) for v in static_args):
                    int_args = [int(v) for v in static_args if v is not None]
                    if int_args and (len(int_args) < 3 or int_args[2] != 0):
                        r_cand = range(*int_args)
                        if len(r_cand) > _MAX_ITER_STEPS:
                            raise _UnsafeSandboxAstError(
                                f"range() length {len(r_cand)} exceeds cap {_MAX_ITER_STEPS}."
                            )
