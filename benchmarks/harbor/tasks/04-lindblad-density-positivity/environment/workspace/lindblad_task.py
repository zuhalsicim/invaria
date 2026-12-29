# Copyright 2026 Zuhal Karadavut
# SPDX-License-Identifier: Apache-2.0
"""Starter explicit-Euler Lindblad solver that preserves Tr(rho)=1 while breaking positivity."""

from __future__ import annotations

from typing import Any

import numpy as np


def evolve_damped_qubit(
    steps: int = 8,
    dt: float = 0.75,
    gamma: float = 1.4,
    omega: float = 1.2,
) -> np.ndarray[Any, np.dtype[np.complex128]]:
    """Evolve |+><+| under coherent drive and amplitude damping via explicit Euler."""
    rho = np.array([[0.5, 0.5], [0.5, 0.5]], dtype=np.complex128)
    h_op = 0.5 * omega * np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128)
    l_op = np.sqrt(gamma) * np.array([[0.0, 1.0], [0.0, 0.0]], dtype=np.complex128)
    l_dag_l = l_op.conj().T @ l_op

    for _ in range(steps):
        comm = -1j * (h_op @ rho - rho @ h_op)
        dissipator = l_op @ rho @ l_op.conj().T - 0.5 * (l_dag_l @ rho + rho @ l_dag_l)
        rho = rho + dt * (comm + dissipator)

    return rho
