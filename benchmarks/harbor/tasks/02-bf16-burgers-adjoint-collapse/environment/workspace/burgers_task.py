# Copyright 2026 Zuhal Karadavut
# SPDX-License-Identifier: Apache-2.0
"""Starter 1D viscous Burgers adjoint solver quantized to bfloat16."""

from __future__ import annotations

import math
from typing import Any

import numpy as np


def _to_bf16(arr: np.ndarray[Any, np.dtype[np.float64]]) -> np.ndarray[Any, np.dtype[np.float64]]:
    """Round float64 array to IEEE bfloat16 (round-to-nearest-even, 7 mantissa bits)."""
    f32 = arr.astype(np.float32)
    u32 = f32.view(np.uint32)
    lsb = (u32 >> np.uint32(16)) & np.uint32(1)
    rounded = (u32 + np.uint32(0x7FFF) + lsb) & np.uint32(0xFFFF0000)
    return np.asarray(rounded.view(np.float32), dtype=np.float64)


def compute_burgers_gradient(
    n: int = 128,
    steps: int = 60,
    nu: float = 0.05,
    dt: float = 0.002,
) -> tuple[float, np.ndarray[Any, np.dtype[np.float64]]]:
    """Compute scalar terminal loss and reverse-mode gradient dL/du0 in bfloat16."""
    dx = (2.0 * math.pi) / float(n)
    grid = np.linspace(0.0, 2.0 * math.pi, n + 1, dtype=np.float64)[:-1]
    u = _to_bf16(np.sin(grid) + 0.25 * np.cos(3.0 * grid))

    c_adv = -dt / (2.0 * dx)
    c_diff = nu * dt / (dx * dx)

    tape: list[np.ndarray[Any, np.dtype[np.float64]]] = []
    for _ in range(steps):
        tape.append(u.copy())
        u_r = np.roll(u, -1)
        u_l = np.roll(u, 1)
        adv = _to_bf16(u * _to_bf16(u_r - u_l))
        diff = _to_bf16(_to_bf16(u_r - _to_bf16(2.0 * u)) + u_l)
        u = _to_bf16(u + _to_bf16(c_adv * adv) + _to_bf16(c_diff * diff))

    loss = float(np.mean(_to_bf16(u * u)))
    grad = _to_bf16((2.0 / float(n)) * u)
    for u_k in reversed(tape):
        u_r = np.roll(u_k, -1)
        u_l = np.roll(u_k, 1)
        diag = _to_bf16(1.0 + _to_bf16(c_adv * _to_bf16(u_r - u_l)) - 2.0 * c_diff)
        from_left = np.roll(_to_bf16(_to_bf16(c_adv * u_k + c_diff) * grad), 1)
        from_right = np.roll(_to_bf16(_to_bf16(-c_adv * u_k + c_diff) * grad), -1)
        grad = _to_bf16(_to_bf16(diag * grad) + _to_bf16(from_left + from_right))

    return loss, grad
