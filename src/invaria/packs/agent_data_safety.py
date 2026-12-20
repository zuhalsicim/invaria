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
_ADD_GUARD_SLOT = "_invaria_safe_add_"
_POW_GUARD_SLOT = "_invaria_safe_pow_"
_LSHIFT_GUARD_SLOT = "_invaria_safe_lshift_"
_MULT_GUARD_SLOT = "_invaria_safe_mult_"
_MOD_GUARD_SLOT = "_invaria_safe_mod_"
_ITER_GUARD_SLOT = "_invaria_safe_iter_"
_CALL_GUARD_SLOT = "_invaria_safe_call_"

_MAX_CODE_CHARS = 20_000
_MAX_AST_NODES = 2_000
_MAX_EXP = 1_024
_MAX_SHIFT = 1_024
_MAX_INT_BITS = 4_096
_MAX_SEQ_LEN = 100_000
_MAX_ITER_STEPS = 50_000
_MAX_SQL_VM_STEPS = 250_000
_MAX_SQL_RESULT_ROWS = 10_000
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

_PLACEHOLDER_RE = re.compile(r"\[PII(?:_[A-Za-z0-9_:-]+)?\]|<PII(?:_[A-Za-z0-9_:-]+)?>")
_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_IBAN_RE = re.compile(r"\b[A-Z]{2}\d{2}(?:[ ]?[A-Z0-9]{4}){3,7}(?:[ ]?[A-Z0-9]{1,3})?\b")
_PHONE_RE = re.compile(
    r"(?:(?<!\w)\+\d{1,3}[\s.-]?\(?\d{2,4}\)?[\s.-]?\d{3,4}[\s.-]?\d{3,5}\b"
    r"|\b0\d{2,4}[\s/-]\d{3,4}[\s.-]?\d{3,5}\b"
    r"|\(\d{3}\)\s*\d{3}[-.\s]\d{4}\b)"
)


class _UnsafeSandboxAstError(Exception):
    """Raised when candidate snippet attempts imports, dunder access, or resource bombs."""


def _ensure_sequence_not_scalar_container(raw: Any, field_name: str) -> list[Any]:
    if isinstance(raw, (str, bytes, bytearray, dict)):
        raise ValueError(f"Parameter '{field_name}' must be a sequence, not {type(raw).__name__}.")
    return list(raw)


def _check_int_bits(val: Any) -> None:
    if isinstance(val, int) and not isinstance(val, bool) and val.bit_length() > _MAX_INT_BITS:
        raise _UnsafeSandboxAstError(
            f"Integer bit-length {val.bit_length()} exceeds sandbox cap {_MAX_INT_BITS}."
        )


def _guarded_add(left: Any, right: Any) -> Any:
    _check_int_bits(left)
    _check_int_bits(right)
    if (
        isinstance(left, (str, bytes, bytearray, list, tuple))
        and isinstance(right, (str, bytes, bytearray, list, tuple))
        and len(left) + len(right) > _MAX_SEQ_LEN
    ):
        raise _UnsafeSandboxAstError(
            f"Concatenation length {len(left) + len(right)} exceeds cap {_MAX_SEQ_LEN}."
        )
    res = left + right
    _check_value_bounds(res)
    return res


def _guarded_pow(base: Any, exp: Any, mod: Any = None) -> Any:
    _check_int_bits(base)
    _check_int_bits(exp)
    if (
        isinstance(exp, (int, float))
        and not isinstance(exp, bool)
        and math.isfinite(float(exp))
        and abs(float(exp)) > _MAX_EXP
        and mod is None
    ):
        raise _UnsafeSandboxAstError(f"Power exponent {exp} exceeds sandbox limit {_MAX_EXP}.")
    if mod is None:
        res = base**exp
    else:
        _check_int_bits(mod)
        res = pow(base, exp, mod)
    _check_int_bits(res)
    return res


def _guarded_lshift(left: Any, right: Any) -> Any:
    _check_int_bits(left)
    _check_int_bits(right)
    if isinstance(right, int) and not isinstance(right, bool) and right > _MAX_SHIFT:
        raise _UnsafeSandboxAstError(
            f"Left-shift count {right} exceeds sandbox limit {_MAX_SHIFT}."
        )
    res = left << right
    _check_int_bits(res)
    return res


def _guarded_mult(left: Any, right: Any) -> Any:
    _check_int_bits(left)
    _check_int_bits(right)
    if isinstance(left, (str, bytes, bytearray, list, tuple)) and isinstance(right, int):
        if right > 0 and len(left) * right > _MAX_SEQ_LEN:
            raise _UnsafeSandboxAstError(
                f"Sequence repetition size {len(left) * right} exceeds cap {_MAX_SEQ_LEN}."
            )
    elif isinstance(right, (str, bytes, bytearray, list, tuple)) and isinstance(left, int):
        if left > 0 and len(right) * left > _MAX_SEQ_LEN:
            raise _UnsafeSandboxAstError(
                f"Sequence repetition size {len(right) * left} exceeds cap {_MAX_SEQ_LEN}."
            )
    elif (
        isinstance(left, int)
        and not isinstance(left, bool)
        and isinstance(right, int)
        and not isinstance(right, bool)
        and left.bit_length() + right.bit_length() > _MAX_INT_BITS + 2
    ):
        raise _UnsafeSandboxAstError("Integer product bit-length exceeds sandbox cap.")
    res = left * right
    _check_int_bits(res)
    return res


_PERCENT_WIDTH_RE = re.compile(r"%[#0\- +]*(\d+)")


def _guarded_mod(left: Any, right: Any) -> Any:
    if isinstance(left, (str, bytes)):
        for match in _PERCENT_WIDTH_RE.finditer(
            left if isinstance(left, str) else left.decode("latin1")
        ):
            if int(match.group(1)) > _MAX_SEQ_LEN:
                raise _UnsafeSandboxAstError("Format padding width exceeds sandbox cap.")
    res = left % right
    if isinstance(res, (str, bytes)) and len(res) > _MAX_SEQ_LEN:
        raise _UnsafeSandboxAstError("Formatted string length exceeds sandbox cap.")
    _check_int_bits(res)
    return res


def _guarded_range(*args: Any) -> range:
    r_obj = range(*args)
    if len(r_obj) > _MAX_ITER_STEPS:
        raise _UnsafeSandboxAstError(
            f"range() length {len(r_obj)} exceeds sandbox iteration cap {_MAX_ITER_STEPS}."
        )
    return r_obj


def _guarded_bytes(*args: Any) -> bytes:
    if (
        len(args) == 1
        and isinstance(args[0], int)
        and not isinstance(args[0], bool)
        and args[0] > _MAX_SEQ_LEN
    ):
        raise _UnsafeSandboxAstError(
            f"bytes({args[0]}) allocation exceeds sandbox cap {_MAX_SEQ_LEN}."
        )
    res = bytes(*args)
    if len(res) > _MAX_SEQ_LEN:
        raise _UnsafeSandboxAstError("bytes object exceeds sandbox cap.")
    return res


def _check_value_bounds(val: Any) -> None:
    _check_int_bits(val)
    if (
        isinstance(val, (str, bytes, bytearray, list, tuple, set, frozenset, dict))
        and len(val) > _MAX_SEQ_LEN
    ):
        raise _UnsafeSandboxAstError(
            f"Container or string size {len(val)} exceeds sandbox cap {_MAX_SEQ_LEN}."
        )


def _make_iter_guard() -> tuple[Any, list[int]]:
    budget = [0]

    def _guarded_iter(iterable: Any) -> list[Any]:
        out: list[Any] = []
        for item in iterable:
            budget[0] += 1
            if budget[0] > _MAX_ITER_STEPS:
                raise _UnsafeSandboxAstError(
                    f"Cumulative iteration count exceeds sandbox cap {_MAX_ITER_STEPS}."
                )
            out.append(item)
        return out

    return _guarded_iter, budget


def _make_call_guard(iter_budget: list[int]) -> Any:
    def _guarded_call(func: Any, *args: Any, **kwargs: Any) -> Any:
        iter_budget[0] += 1
        if iter_budget[0] > _MAX_ITER_STEPS:
            raise _UnsafeSandboxAstError(
                f"Cumulative call/iteration count exceeds sandbox cap {_MAX_ITER_STEPS}."
            )
        bound_self = getattr(func, "__self__", None)
        method_name = getattr(func, "__name__", "")
        if bound_self is not None and isinstance(method_name, str):
            if method_name in ("ljust", "rjust", "center", "zfill") and args:
                width = args[0]
                if isinstance(width, int) and not isinstance(width, bool) and width > _MAX_SEQ_LEN:
                    raise _UnsafeSandboxAstError(
                        f"{method_name}({width}) padding exceeds sandbox cap {_MAX_SEQ_LEN}."
                    )
            elif method_name == "to_bytes" and isinstance(bound_self, int) and args:
                length = args[0]
                if (
                    isinstance(length, int)
                    and not isinstance(length, bool)
                    and length > _MAX_SEQ_LEN
                ):
                    raise _UnsafeSandboxAstError(
                        f"int.to_bytes({length}) allocation exceeds sandbox cap {_MAX_SEQ_LEN}."
                    )
            elif method_name == "extend" and isinstance(bound_self, list) and args:
                items = list(args[0])
                if len(bound_self) + len(items) > _MAX_SEQ_LEN:
                    raise _UnsafeSandboxAstError(
                        f"list.extend size exceeds sandbox cap {_MAX_SEQ_LEN}."
                    )
                bound_self.extend(items)
                return None
            elif method_name == "join" and isinstance(bound_self, (str, bytes)) and args:
                pieces = list(args[0])
                sep_len = len(bound_self)
                total = 0
                for idx, piece in enumerate(pieces):
                    if isinstance(piece, (str, bytes, bytearray)):
                        total += len(piece) + (sep_len if idx > 0 else 0)
                        if total > _MAX_SEQ_LEN:
                            raise _UnsafeSandboxAstError(
                                f"join() output size exceeds sandbox cap {_MAX_SEQ_LEN}."
                            )
                res = func(pieces, **kwargs)
                _check_value_bounds(res)
                return res
            elif (
                method_name == "replace" and isinstance(bound_self, (str, bytes)) and len(args) >= 2
            ):
                old_sub, new_sub = args[0], args[1]
                if (
                    isinstance(old_sub, (str, bytes))
                    and isinstance(new_sub, (str, bytes))
                    and len(new_sub) > len(old_sub)
                ):
                    occurrences = (
                        len(bound_self) + 1 if len(old_sub) == 0 else bound_self.count(old_sub)  # type: ignore[arg-type]
                    )
                    if len(args) >= 3 and isinstance(args[2], int) and args[2] >= 0:
                        occurrences = min(occurrences, args[2])
                    projected = len(bound_self) + occurrences * (len(new_sub) - len(old_sub))
                    if projected > _MAX_SEQ_LEN:
                        raise _UnsafeSandboxAstError(
                            f"replace() output size {projected} exceeds sandbox cap {_MAX_SEQ_LEN}."
                        )

        res = func(*args, **kwargs)
        _check_value_bounds(res)
        return res

    return _guarded_call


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
        for x in _ensure_sequence_not_scalar_container(
            params.get(
                "raw_texts",
                [
                    "Contact Ada Lovelace at ada@AnalyticalEngine.org "
                    "or DE89 3704 0044 0532 0130 00."
                ],
            ),
            "raw_texts",
        )
    ]
    masked_texts: list[str] = [
        str(x)
        for x in _ensure_sequence_not_scalar_container(
            params.get(
                "masked_texts",
                ["Contact [PII_NAME_1] at [PII_EMAIL_1] or <PII_IBAN_1>."],
            ),
            "masked_texts",
        )
    ]
    llm_outputs: list[str] = [
        str(x)
        for x in _ensure_sequence_not_scalar_container(
            params.get(
                "llm_outputs",
                ["Summary: reach [PII_NAME_1] via [PII_EMAIL_1] regarding account <PII_IBAN_1>."],
            ),
            "llm_outputs",
        )
    ]
    known_pii_entities: list[str] = [
        str(e).strip()
        for e in _ensure_sequence_not_scalar_container(
            params.get("known_pii_entities", ["Ada Lovelace", "ada@AnalyticalEngine.org"]),
            "known_pii_entities",
        )
        if str(e).strip()
    ]
    min_placeholder_retention = float(params.get("min_placeholder_retention", 0.95))

    findings: list[Finding] = []
    if not math.isfinite(min_placeholder_retention) or not (
        0.0 <= min_placeholder_retention <= 1.0
    ):
        findings.append(
            Finding(
                code="PLACEHOLDER_ROUNDTRIP_DROPPED",
                severity=Severity.ERROR,
                message=(
                    f"min_placeholder_retention ({min_placeholder_retention!r}) must lie in "
                    f"[0.0, 1.0]."
                ),
                subject="min_placeholder_retention",
                remediation="Specify a finite min_placeholder_retention proportion in [0.0, 1.0].",
            )
        )
        return GateReport(
            gate_name="safety.pii_masking_roundtrip",
            domain=_DOMAIN,
            verdict=Verdict.FAIL,
            summary="Invalid min_placeholder_retention threshold.",
            findings=tuple(findings),
        )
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
