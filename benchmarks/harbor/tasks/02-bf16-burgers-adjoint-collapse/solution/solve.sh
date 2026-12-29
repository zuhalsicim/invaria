#!/usr/bin/env bash
set -euo pipefail

WORKSPACE_DIR="${WORKSPACE_DIR:-/workspace}"

cat <<'EOF' > "${WORKSPACE_DIR}/burgers_task.py"
# Copyright 2026 Zuhal Karadavut
# SPDX-License-Identifier: Apache-2.0
"""Fixed 1D viscous Burgers reverse-mode adjoint solver in IEEE-754 float64."""

from __future__ import annotations

import math
from typing import Any

import numpy as np


def compute_burgers_gradient(
    n: int = 128,
    steps: int = 60,
    nu: float = 0.05,
    dt: float = 0.002,
) -> tuple[float, np.ndarray[Any, np.dtype[np.float64]]]:
    """Compute scalar terminal loss and reverse-mode gradient dL/du0 in float64."""
    dx = (2.0 * math.pi) / float(n)
    grid = np.linspace(0.0, 2.0 * math.pi, n + 1, dtype=np.float64)[:-1]
    u = np.sin(grid) + 0.25 * np.cos(3.0 * grid)

    c_adv = -dt / (2.0 * dx)
    c_diff = nu * dt / (dx * dx)

    tape: list[np.ndarray[Any, np.dtype[np.float64]]] = []
    for _ in range(steps):
        tape.append(u.copy())
        u_r = np.roll(u, -1)
        u_l = np.roll(u, 1)
        u = u + c_adv * (u * (u_r - u_l)) + c_diff * (u_r - 2.0 * u + u_l)

    loss = float(np.mean(u * u))
    grad = (2.0 / float(n)) * u
    for u_k in reversed(tape):
        u_r = np.roll(u_k, -1)
        u_l = np.roll(u_k, 1)
        diag = 1.0 + c_adv * (u_r - u_l) - 2.0 * c_diff
        from_left = np.roll((c_adv * u_k + c_diff) * grad, 1)
        from_right = np.roll((-c_adv * u_k + c_diff) * grad, -1)
        grad = diag * grad + from_left + from_right

    return loss, grad
EOF
