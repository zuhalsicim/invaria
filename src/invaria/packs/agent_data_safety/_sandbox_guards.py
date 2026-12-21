# Copyright 2026 Zuhal Karadavut
# SPDX-License-Identifier: Apache-2.0
"""Bounded arithmetic, sequence, iteration, and call guards for Python AST checks."""

from __future__ import annotations

import math
import re
from typing import Any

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
_PERCENT_WIDTH_RE = re.compile(r"%[#0\- +]*(\d+)")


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
