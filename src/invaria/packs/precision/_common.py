# Copyright 2026 Zuhal Karadavut
# SPDX-License-Identifier: Apache-2.0
"""Shared constants and input validators for the precision pack."""

from __future__ import annotations

from typing import Any

import numpy as np

from invaria.core.array_io import as_f64_array

DOMAIN = "precision"
_FP32_MAX = float(np.finfo(np.float32).max)


def _ensure_sequence_not_scalar_container(raw: Any, field_name: str) -> list[float]:
    arr = as_f64_array(raw)
    if arr.ndim != 1:
        raise ValueError(
            f"Parameter '{field_name}' must be a 1D sequence of numbers, got shape {arr.shape}."
        )
    return [float(val) for val in arr]
