# Copyright 2026 Zuhal Karadavut
# SPDX-License-Identifier: Apache-2.0
"""Starter thermal stencil accumulator suffering from float32 sub-half-ULP stagnation."""

from __future__ import annotations

import numpy as np


def accumulate_temperature_kelvin(
    base_kelvin: float,
    micro_updates: list[float],
) -> tuple[float, float]:
    """Accumulate micro-kelvin increments on top of an ambient baseline.

    Returns ``(effective_base_offset, total_delta)``.
    """
    init32 = np.float32(base_kelvin)
    state32 = init32
    for du in micro_updates:
        state32 = np.float32(np.add(state32, np.float32(du), dtype=np.float32))
    total_delta = float(np.float64(state32) - np.float64(init32))
    return float(base_kelvin), total_delta
