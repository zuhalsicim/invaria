#!/usr/bin/env bash
set -euo pipefail

WORKSPACE_DIR="${WORKSPACE_DIR:-/workspace}"

cat <<'EOF' > "${WORKSPACE_DIR}/lindblad_task.py"
# Copyright 2026 Zuhal Karadavut
# SPDX-License-Identifier: Apache-2.0
"""CPTP Strang-Kraus Lindblad propagator guaranteeing Hermiticity and positivity."""

from __future__ import annotations

import math
from typing import Any

import numpy as np


def evolve_damped_qubit(
    steps: int = 8,
    dt: float = 0.75,
    gamma: float = 1.4,
    omega: float = 1.2,
) -> np.ndarray[Any, np.dtype[np.complex128]]:
    """Evolve |+><+| with unitary half-steps and exact amplitude-damping Kraus operators."""
    rho = np.array([[0.5, 0.5], [0.5, 0.5]], dtype=np.complex128)
    half_angle = 0.25 * omega * dt
    c_val = math.cos(half_angle)
    s_val = math.sin(half_angle)
    u_half = np.array(
        [[c_val, -1j * s_val], [-1j * s_val, c_val]],
        dtype=np.complex128,
    )
    u_half_dag = u_half.conj().T

    decay_prob = 1.0 - math.exp(-gamma * dt)
    k0 = np.array([[1.0, 0.0], [0.0, math.sqrt(1.0 - decay_prob)]], dtype=np.complex128)
    k1 = np.array([[0.0, math.sqrt(decay_prob)], [0.0, 0.0]], dtype=np.complex128)

    for _ in range(steps):
        rho = u_half @ rho @ u_half_dag
        rho = k0 @ rho @ k0.conj().T + k1 @ rho @ k1.conj().T
        rho = u_half @ rho @ u_half_dag
        rho = 0.5 * (rho + rho.conj().T)

    return rho
EOF
