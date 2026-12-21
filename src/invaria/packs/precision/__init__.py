# Copyright 2026 Zuhal Karadavut
# SPDX-License-Identifier: Apache-2.0
"""Numerical precision pack: float32 stagnation, Krylov defect, quantization, reduction."""

from invaria.packs.precision import krylov, quantization, reduction, stagnation
from invaria.packs.precision._common import DOMAIN
from invaria.packs.precision.krylov import check_krylov_defect
from invaria.packs.precision.quantization import check_quantization_collapse
from invaria.packs.precision.reduction import (
    _round_to_bf16_f32,
    check_reduction_determinism,
)
from invaria.packs.precision.stagnation import check_float32_stagnation

__all__ = [
    "DOMAIN",
    "_round_to_bf16_f32",
    "check_float32_stagnation",
    "check_krylov_defect",
    "check_quantization_collapse",
    "check_reduction_determinism",
    "krylov",
    "quantization",
    "reduction",
    "stagnation",
]
