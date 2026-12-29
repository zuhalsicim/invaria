#!/usr/bin/env bash
set -euo pipefail

WORKSPACE_DIR="${WORKSPACE_DIR:-/workspace}"

cat <<'EOF' > "${WORKSPACE_DIR}/stencil_task.py"
# Copyright 2026 Zuhal Karadavut
# SPDX-License-Identifier: Apache-2.0
"""Shifted-origin perturbation accumulator immune to float32 baseline stagnation."""

from __future__ import annotations

import numpy as np


def accumulate_temperature_kelvin(
    base_kelvin: float,
    micro_updates: list[float],
) -> tuple[float, float]:
    """Accumulate perturbation deltas around a shifted 0.0 K origin."""
    del base_kelvin
    delta32 = np.float32(0.0)
    for du in micro_updates:
        delta32 = np.float32(np.add(delta32, np.float32(du), dtype=np.float32))
    return 0.0, float(np.float64(delta32))
EOF
