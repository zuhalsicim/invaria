# Copyright 2026 Zuhal Karadavut
# SPDX-License-Identifier: Apache-2.0
"""Exact Fraction coercion and VeriCore C11 ctypes FFI / CLI RPC transport."""

from __future__ import annotations

import ctypes
import json
import math
import os
import shutil
import subprocess
import sys
from fractions import Fraction
from pathlib import Path
from typing import Any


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


def _candidate_sibling_paths() -> tuple[list[Path], list[Path]]:
    """Locate sibling ../vericore/target/release shared libraries and CLI binaries when present."""
    here = Path(__file__).resolve()
    # src/invaria/_vericore_bridge.py -> repo root is parents[2]
    repo_root = here.parents[2]
    vericore_rel = repo_root.parent / "vericore" / "target" / "release"
    ffi_names = (
        ["vericore_wasm.dll"]
        if sys.platform == "win32"
        else ["libvericore_wasm.dylib"]
        if sys.platform == "darwin"
        else ["libvericore_wasm.so"]
    )
    cli_names = ["vericore.exe"] if sys.platform == "win32" else ["vericore"]
    return (
        [vericore_rel / n for n in ffi_names],
        [vericore_rel / n for n in cli_names],
    )


def _has_vericore_c_abi(lib: ctypes.CDLL) -> bool:
    return all(
        hasattr(lib, sym)
        for sym in (
            "vericore_ffi_reset_input",
            "vericore_ffi_push_input_byte",
            "vericore_ffi_invoke",
            "vericore_ffi_read_output_byte",
        )
    )


def detect_vericore_backend() -> dict[str, str]:
    """Detect VeriCore C11 shared library (`vericore.h`) or CLI, defaulting to Python."""
    if (
        sys.platform == "emscripten"
        or os.environ.get("INVARIA_VERICORE_DISABLE", "").strip() == "1"
    ):
        return {"active_backend": "python_fraction", "ffi_path": "", "cli_path": ""}

    ffi_env = os.environ.get("INVARIA_VERICORE_FFI", "").strip()
    sibling_ffis, sibling_clis = _candidate_sibling_paths()
    ffi_candidates: list[Path] = []
    if ffi_env:
        ffi_candidates.append(Path(ffi_env))
    elif not os.environ.get("INVARIA_VERICORE_BIN", "").strip():
        ffi_candidates.extend(sibling_ffis)

    for cand in ffi_candidates:
        if cand.is_file():
            try:
                lib = ctypes.CDLL(str(cand))
                if _has_vericore_c_abi(lib):
                    return {
                        "active_backend": "vericore_ffi",
                        "ffi_path": str(cand),
                        "cli_path": "",
                    }
            except OSError:
                pass

    cli_env = os.environ.get("INVARIA_VERICORE_BIN", "").strip()
    if cli_env and Path(cli_env).is_file():
        return {"active_backend": "vericore_cli", "ffi_path": "", "cli_path": cli_env}

    which_cli = shutil.which("vericore")
    if which_cli:
        return {"active_backend": "vericore_cli", "ffi_path": "", "cli_path": which_cli}

    for cand_cli in sibling_clis:
        if cand_cli.is_file():
            return {"active_backend": "vericore_cli", "ffi_path": "", "cli_path": str(cand_cli)}

    return {"active_backend": "python_fraction", "ffi_path": "", "cli_path": ""}


def invoke_vericore_protocol(command: str, *args: str) -> dict[str, Any] | None:
    """Execute a VeriCore RPC query over C11 `vericore.h` FFI or `vericore invoke` CLI."""
    info = detect_vericore_backend()
    active = info["active_backend"]
    if active == "python_fraction":
        return None

    payload_text = "\n".join((command, *args))
    payload_bytes = payload_text.encode("utf-8")

    if active == "vericore_ffi":
        try:
            lib = ctypes.CDLL(info["ffi_path"])
            reset_fn = lib.vericore_ffi_reset_input
            reset_fn.argtypes = []
            reset_fn.restype = None

            push_fn = lib.vericore_ffi_push_input_byte
            push_fn.argtypes = [ctypes.c_uint8]
            push_fn.restype = None

            invoke_fn = lib.vericore_ffi_invoke
            invoke_fn.argtypes = []
            invoke_fn.restype = ctypes.c_uint32

            read_fn = lib.vericore_ffi_read_output_byte
            read_fn.argtypes = [ctypes.c_uint32]
            read_fn.restype = ctypes.c_uint8

            reset_fn()
            for byte_val in payload_bytes:
                push_fn(byte_val)
            out_len = int(invoke_fn())
            raw_out = bytes(int(read_fn(idx)) for idx in range(out_len)).decode("utf-8")
            parsed = json.loads(raw_out)
            if isinstance(parsed, dict):
                parsed["_transport"] = "vericore_ffi"
                return parsed
        except Exception:
            return None

    if active == "vericore_cli":
        cli_path = info["cli_path"]
        cmd = (
            [sys.executable, cli_path]
            if cli_path.endswith(".py")
            else [cli_path, "invoke", "--stdin"]
        )
        try:
            proc = subprocess.run(
                cmd,
                input=payload_bytes,
                capture_output=True,
                timeout=5.0,
                check=False,
            )
            if proc.stdout:
                parsed = json.loads(proc.stdout.decode("utf-8"))
                if isinstance(parsed, dict):
                    parsed["_transport"] = "vericore_cli"
                    return parsed
        except Exception:
            return None

    return None
