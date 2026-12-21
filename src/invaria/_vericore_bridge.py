"""Exact rational Frechet-Boole and division-only LDL^T SOS kernel with optional vericore bridge."""

from __future__ import annotations

import ctypes
import json
import math
import os
import shutil
import subprocess
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any

from invaria.core.array_io import as_f64_array


def to_exact_fraction(value: Any) -> Fraction:
    """Convert int, decimal float, str, or Fraction to an exact finite Fraction."""
    if isinstance(value, bool):
        raise ValueError("Boolean values are not valid rational numbers.")
    if isinstance(value, Fraction):
        return value
    if isinstance(value, int):
        return Fraction(value, 1)
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"Non-finite float {value!r} cannot be converted to Fraction.")
        return Fraction(str(value))
    if isinstance(value, str):
        stripped = value.strip()
        if not stripped:
            raise ValueError("Empty string cannot be converted to Fraction.")
        return Fraction(stripped)
    if hasattr(value, "item") and callable(value.item):
        return to_exact_fraction(value.item())
    raise TypeError(f"Unsupported rational input type: {type(value).__name__}")


def _parse_prob_interval(raw: Any, label: str) -> tuple[Fraction, Fraction]:
    if isinstance(raw, (tuple, list)):
        if len(raw) != 2:
            raise ValueError(f"{label} interval must be a (lower, upper) pair, got len={len(raw)}.")
        lo = to_exact_fraction(raw[0])
        hi = to_exact_fraction(raw[1])
        return lo, hi
    pt = to_exact_fraction(raw)
    return pt, pt


def detect_vericore_backend() -> dict[str, str]:
    """Detect optional external `vericore` CLI or FFI library, defaulting to pure Python."""
    if sys.platform == "emscripten":
        return {"active_backend": "python_fraction", "ffi_path": "", "cli_path": ""}

    ffi_env = os.environ.get("INVARIA_VERICORE_FFI", "").strip()
    if ffi_env and Path(ffi_env).is_file():
        try:
            lib = ctypes.CDLL(ffi_env)
            if hasattr(lib, "vericore_check_json"):
                return {
                    "active_backend": "vericore_ffi",
                    "ffi_path": ffi_env,
                    "cli_path": "",
                }
        except OSError:
            pass

    cli_env = os.environ.get("INVARIA_VERICORE_BIN", "").strip()
    cli_resolved = (
        cli_env if (cli_env and Path(cli_env).is_file()) else (shutil.which("vericore") or "")
    )
    if cli_resolved:
        return {
            "active_backend": "vericore_cli",
            "ffi_path": "",
            "cli_path": cli_resolved,
        }

    return {"active_backend": "python_fraction", "ffi_path": "", "cli_path": ""}


def _try_external_vericore(command_payload: dict[str, Any]) -> dict[str, Any] | None:
    """Invoke optional external vericore binary or FFI when configured, returning parsed JSON."""
    info = detect_vericore_backend()
    active = info["active_backend"]
    if active == "python_fraction":
        return None

    encoded = json.dumps(command_payload, sort_keys=True).encode("utf-8")
    if active == "vericore_ffi":
        try:
            lib = ctypes.CDLL(info["ffi_path"])
            fn = lib.vericore_check_json
            fn.argtypes = [ctypes.c_char_p]
            fn.restype = ctypes.c_char_p
            raw_res = fn(encoded)
            if raw_res:
                parsed = json.loads(raw_res.decode("utf-8"))
                if isinstance(parsed, dict):
                    return parsed
        except Exception:
            return None

    if active == "vericore_cli":
        cli_path = info["cli_path"]
        cmd = [sys.executable, cli_path] if cli_path.endswith(".py") else [cli_path]
        try:
            proc = subprocess.run(
                cmd,
                input=encoded,
                capture_output=True,
                timeout=5.0,
                check=False,
            )
            if proc.returncode == 0 and proc.stdout:
                parsed = json.loads(proc.stdout.decode("utf-8"))
                if isinstance(parsed, dict):
                    return parsed
        except Exception:
            return None

    return None


@dataclass(frozen=True)
class FrechetConsistencyResult:
    """Exact rational Frechet-Boole probabilistic interval consistency outcome."""

    consistent: bool
    frechet_conjunction_bounds: tuple[Fraction, Fraction]
    frechet_disjunction_bounds: tuple[Fraction, Fraction]
    witness_joint: tuple[Fraction, Fraction, Fraction, Fraction] | None
    witness_simplex: tuple[Fraction, ...] | None
    violations: tuple[str, ...]
    backend: str = "python_fraction"


def check_frechet_consistency(
    p_a: Any = None,
    p_b: Any = None,
    *,
    p_ab: Any = None,
    p_union: Any = None,
    simplex_intervals: Sequence[Any] | None = None,
) -> FrechetConsistencyResult:
    """Verify exact rational Frechet-Boole conjunction, disjunction, and simplex interval laws."""
    ext_resp = _try_external_vericore(
        {
            "op": "frechet_consistency",
            "has_pair": p_a is not None and p_b is not None,
            "has_simplex": simplex_intervals is not None,
        }
    )
    backend_tag = (
        str(ext_resp.get("backend", "vericore_cli")) if ext_resp is not None else "python_fraction"
    )

    zero = Fraction(0, 1)
    one = Fraction(1, 1)
    violations: list[str] = []
    conj_bounds = (zero, one)
    disj_bounds = (zero, one)
    witness_joint: tuple[Fraction, Fraction, Fraction, Fraction] | None = None
    witness_simplex: tuple[Fraction, ...] | None = None

    if p_a is None and p_b is None and simplex_intervals is None:
        raise ValueError("Provide (p_a, p_b) and/or simplex_intervals for Frechet audit.")

    if (p_a is None) != (p_b is None):
        raise ValueError("Both p_a and p_b must be supplied together for pairwise Frechet bounds.")

    if p_a is not None and p_b is not None:
        la, ua = _parse_prob_interval(p_a, "p_a")
        lb, ub = _parse_prob_interval(p_b, "p_b")

        for name, lo, hi in (("P(A)", la, ua), ("P(B)", lb, ub)):
            if lo > hi:
                violations.append(f"{name} has inverted interval [{lo}, {hi}].")
            if lo < zero or hi > one:
                violations.append(f"{name} interval [{lo}, {hi}] escapes [0, 1].")

        if not violations:
            conj_lo = max(zero, la + lb - one)
            conj_hi = min(ua, ub)
            disj_lo = max(la, lb)
            disj_hi = min(one, ua + ub)
            conj_bounds = (conj_lo, conj_hi)
            disj_bounds = (disj_lo, disj_hi)

            lab, uab = (
                _parse_prob_interval(p_ab, "p_ab") if p_ab is not None else (conj_lo, conj_hi)
            )
            lun, uun = (
                _parse_prob_interval(p_union, "p_union")
                if p_union is not None
                else (disj_lo, disj_hi)
            )

            if p_ab is not None:
                if lab > uab:
                    violations.append(f"P(A & B) has inverted interval [{lab}, {uab}].")
                if lab < zero or uab > one:
                    violations.append(f"P(A & B) interval [{lab}, {uab}] escapes [0, 1].")
                if lab > conj_hi or uab < conj_lo:
                    violations.append(
                        f"P(A & B) [{lab}, {uab}] violates Frechet conjunction envelope "
                        f"[{conj_lo}, {conj_hi}]."
                    )

            if p_union is not None:
                if lun > uun:
                    violations.append(f"P(A | B) has inverted interval [{lun}, {uun}].")
                if lun < zero or uun > one:
                    violations.append(f"P(A | B) interval [{lun}, {uun}] escapes [0, 1].")
                if lun > disj_hi or uun < disj_lo:
                    violations.append(
                        f"P(A | B) [{lun}, {uun}] violates Frechet disjunction envelope "
                        f"[{disj_lo}, {disj_hi}]."
                    )

            if not violations:
                # Exact Fourier-Motzkin 4-atom joint measure feasibility over (p_A, p_B, x = p_11):
                # Conditions:
                #   la <= p_A <= ua, lb <= p_B <= ub, lab <= x <= uab
                #   x <= p_A, x <= p_B, lun <= p_A + p_B - x <= uun (with uun <= 1)
                eff_u_union = min(one, uun)
                eff_l_union = max(zero, lun)
                x_min = max(zero, lab, la + lb - eff_u_union)
                x_max = min(ua, ub, uab, ua + ub - eff_l_union)
                if x_min > x_max:
                    violations.append(
                        f"Joint Frechet-Boole polytope is empty (x_min={x_min} > x_max={x_max})."
                    )
                else:
                    x_val = x_min
                    # Choose p_A in [max(la, x_val), ua] and p_B in [max(lb, x_val), ub]
                    # such that eff_l_union + x_val <= p_A + p_B <= eff_u_union + x_val.
                    pa_lo = max(la, x_val)
                    pb_lo = max(lb, x_val)
                    target_sum_lo = max(pa_lo + pb_lo, eff_l_union + x_val)
                    target_sum_hi = min(ua + ub, eff_u_union + x_val)
                    if target_sum_lo > target_sum_hi:
                        violations.append("No joint (P(A), P(B)) sum satisfies union bounds.")
                    else:
                        pa_val = min(ua, target_sum_lo - pb_lo)
                        pb_val = target_sum_lo - pa_val
                        p11 = x_val
                        p10 = pa_val - x_val
                        p01 = pb_val - x_val
                        p00 = one - pa_val - pb_val + x_val
                        witness_joint = (p00, p01, p10, p11)

    if simplex_intervals is not None:
        seq = list(simplex_intervals)
        if not seq:
            violations.append("simplex_intervals must be non-empty.")
        else:
            parsed_s = [
                _parse_prob_interval(item, f"simplex[{idx}]") for idx, item in enumerate(seq)
            ]
            for idx, (lo, hi) in enumerate(parsed_s):
                if lo > hi or lo < zero or hi > one:
                    violations.append(f"Simplex event {idx} interval [{lo}, {hi}] is invalid.")
            if not violations:
                sum_lo = sum((lo for lo, _ in parsed_s), start=zero)
                sum_hi = sum((hi for _, hi in parsed_s), start=zero)
                if sum_lo > one or sum_hi < one:
                    violations.append(f"Simplex bounds sum [{sum_lo}, {sum_hi}] cannot equal 1.")
                else:
                    rem = one - sum_lo
                    alloc: list[Fraction] = []
                    for lo, hi in parsed_s:
                        add = min(hi - lo, rem)
                        alloc.append(lo + add)
                        rem -= add
                    witness_simplex = tuple(alloc)

    return FrechetConsistencyResult(
        consistent=len(violations) == 0,
        frechet_conjunction_bounds=conj_bounds,
        frechet_disjunction_bounds=disj_bounds,
        witness_joint=witness_joint,
        witness_simplex=witness_simplex,
        violations=tuple(violations),
        backend=backend_tag,
    )


@dataclass(frozen=True)
class RationalLDLTResult:
    """Exact square-root-free rational symmetric `Q = L D L^T` SOS certificate or counterexample."""

    is_psd: bool
    is_strict_pd: bool
    dimension: int
    q_exact: tuple[tuple[Fraction, ...], ...]
    l_factor: tuple[tuple[Fraction, ...], ...]
    d_diag: tuple[Fraction, ...]
    violation_witness: tuple[Fraction, ...] | None = None
    violation_quadratic_value: Fraction | None = None
    reason: str = ""
    backend: str = "python_fraction"


def _parse_exact_matrix(gram_matrix: Any) -> list[list[Fraction]]:
    if isinstance(gram_matrix, (list, tuple)):
        if not gram_matrix:
            raise ValueError("gram_matrix must be a non-empty 2D square matrix.")
        rows: list[list[Fraction]] = []
        for r in gram_matrix:
            if not isinstance(r, (list, tuple)):
                arr = as_f64_array(gram_matrix)
                return _parse_exact_matrix(arr.tolist())
            rows.append([to_exact_fraction(cell) for cell in r])
        return rows
    arr = as_f64_array(gram_matrix)
    if arr.ndim != 2:
        raise ValueError(f"gram_matrix must be 2D, got shape {arr.shape}.")
    return [
        [to_exact_fraction(float(arr[i, j])) for j in range(arr.shape[1])]
        for i in range(arr.shape[0])
    ]


def _eval_quadratic_form(q: list[list[Fraction]], w: Sequence[Fraction]) -> Fraction:
    n = len(q)
    total = Fraction(0, 1)
    for i in range(n):
        wi = w[i]
        if wi == 0:
            continue
        row_sum = Fraction(0, 1)
        for j in range(n):
            if w[j] != 0:
                row_sum += q[i][j] * w[j]
        total += wi * row_sum
    return total


def _backsolve_lt_prefix(
    l_mat: list[list[Fraction]],
    upto_k: int,
    rhs_full: list[Fraction],
) -> tuple[Fraction, ...]:
    """Solve `L^T w = rhs_full` where columns `>= upto_k` of `L` are identity columns."""
    n = len(rhs_full)
    w = list(rhs_full)
    for k in range(upto_k - 1, -1, -1):
        acc = w[k]
        for i in range(k + 1, n):
            acc -= l_mat[i][k] * w[i]
        w[k] = acc
    return tuple(w)


def exact_rational_ldlt(
    gram_matrix: Any,
    *,
    require_strict_pd: bool = False,
) -> RationalLDLTResult:
    """Compute exact division-only rational `Q = L D L^T` SOS factorization or witness `w`."""
    q = _parse_exact_matrix(gram_matrix)
    n = len(q)
    if n == 0 or any(len(row) != n for row in q):
        raise ValueError("gram_matrix must be a non-empty square (n x n) matrix.")

    for i in range(n):
        for j in range(i + 1, n):
            if q[i][j] != q[j][i]:
                raise ValueError(
                    f"gram_matrix must be symmetric: Q[{i},{j}]={q[i][j]} != Q[{j},{i}]={q[j][i]}."
                )

    ext_resp = _try_external_vericore(
        {
            "op": "exact_rational_ldlt",
            "dimension": n,
            "require_strict_pd": require_strict_pd,
            "matrix": [[f"{cell.numerator}/{cell.denominator}" for cell in row] for row in q],
        }
    )
    backend_tag = (
        str(ext_resp.get("backend", "vericore_cli")) if ext_resp is not None else "python_fraction"
    )

    zero = Fraction(0, 1)
    one = Fraction(1, 1)
    s = [list(row) for row in q]
    l_mat = [[one if i == j else zero for j in range(n)] for i in range(n)]
    d_vec = [zero for _ in range(n)]

    q_tuple = tuple(tuple(row) for row in q)

    for k in range(n):
        pivot = s[k][k]
        if pivot < zero:
            rhs = [one if idx == k else zero for idx in range(n)]
            witness = _backsolve_lt_prefix(l_mat, k, rhs)
            q_val = _eval_quadratic_form(q, witness)
            return RationalLDLTResult(
                is_psd=False,
                is_strict_pd=False,
                dimension=n,
                q_exact=q_tuple,
                l_factor=tuple(tuple(r) for r in l_mat),
                d_diag=tuple(d_vec),
                violation_witness=witness,
                violation_quadratic_value=q_val,
                reason=f"Negative Schur pivot D[{k}] = {pivot} < 0.",
                backend=backend_tag,
            )

        if pivot == zero:
            nonzero_j = next((j for j in range(k + 1, n) if s[j][k] != zero), None)
            if nonzero_j is not None:
                # 2x2 Schur minor [[0, b], [b, c]] with b != 0 is indefinite:
                # setting u_j = 1 and u_k = (-1 - c) / (2 * b) yields 2*u_k*b + c = -1 < 0.
                b_val = s[nonzero_j][k]
                c_val = s[nonzero_j][nonzero_j]
                rhs = [zero for _ in range(n)]
                rhs[nonzero_j] = one
                rhs[k] = (-one - c_val) / (Fraction(2, 1) * b_val)
                witness = _backsolve_lt_prefix(l_mat, k, rhs)
                q_val = _eval_quadratic_form(q, witness)
                return RationalLDLTResult(
                    is_psd=False,
                    is_strict_pd=False,
                    dimension=n,
                    q_exact=q_tuple,
                    l_factor=tuple(tuple(r) for r in l_mat),
                    d_diag=tuple(d_vec),
                    violation_witness=witness,
                    violation_quadratic_value=q_val,
                    reason=(
                        f"Zero Schur pivot D[{k}] = 0 coupled to non-zero off-diagonal "
                        f"S[{nonzero_j},{k}] = {b_val}."
                    ),
                    backend=backend_tag,
                )

            if require_strict_pd:
                rhs = [one if idx == k else zero for idx in range(n)]
                witness = _backsolve_lt_prefix(l_mat, k, rhs)
                q_val = _eval_quadratic_form(q, witness)
                return RationalLDLTResult(
                    is_psd=True,
                    is_strict_pd=False,
                    dimension=n,
                    q_exact=q_tuple,
                    l_factor=tuple(tuple(r) for r in l_mat),
                    d_diag=tuple(d_vec),
                    violation_witness=witness,
                    violation_quadratic_value=q_val,
                    reason=(
                        f"Singular zero Schur pivot D[{k}] = 0 fails strict positive definiteness."
                    ),
                    backend=backend_tag,
                )

            d_vec[k] = zero
            continue

        d_vec[k] = pivot
        for i in range(k + 1, n):
            l_ik = s[i][k] / pivot
            l_mat[i][k] = l_ik
        for i in range(k + 1, n):
            l_ik = l_mat[i][k]
            if l_ik == zero:
                continue
            for j in range(k + 1, i + 1):
                delta = l_ik * pivot * l_mat[j][k]
                s[i][j] -= delta
                if i != j:
                    s[j][i] = s[i][j]

    strict_pd = all(d > zero for d in d_vec)
    return RationalLDLTResult(
        is_psd=True,
        is_strict_pd=strict_pd,
        dimension=n,
        q_exact=q_tuple,
        l_factor=tuple(tuple(r) for r in l_mat),
        d_diag=tuple(d_vec),
        violation_witness=None,
        violation_quadratic_value=None,
        reason="",
        backend=backend_tag,
    )
