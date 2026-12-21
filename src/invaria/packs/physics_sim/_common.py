# Copyright 2026 Zuhal Karadavut
# SPDX-License-Identifier: Apache-2.0
"""Shared coercion and linear-regression utilities for physics_sim checks."""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray

from invaria.core.array_io import as_f64_array

DOMAIN = "physics_sim"


def _ensure_sequence_not_scalar_container(raw: Any, field_name: str) -> list[Any]:
    if isinstance(raw, (str, bytes, bytearray, dict)):
        raise ValueError(f"Parameter '{field_name}' must be a sequence, not {type(raw).__name__}.")
    return list(raw)


def _coerce_1d_float_list(raw: Any, field_name: str) -> list[float]:
    arr = as_f64_array(raw)
    if arr.ndim != 1:
        raise ValueError(
            f"Parameter '{field_name}' must be a 1D array or sequence, got shape {arr.shape}."
        )
    return [float(val) for val in arr]


def _ols_slope_intercept(
    x_vals: NDArray[np.float64],
    y_vals: NDArray[np.float64],
) -> tuple[float, float]:
    """Computes centered ordinary least squares `(slope, intercept)`."""
    x_mean = float(np.mean(x_vals))
    y_mean = float(np.mean(y_vals))
    dx = x_vals - x_mean
    denom = float(np.dot(dx, dx))
    if denom <= 1.0e-30:
        return 0.0, y_mean
    slope = float(np.dot(dx, y_vals - y_mean) / denom)
    intercept = float(y_mean - slope * x_mean)
    return slope, intercept
