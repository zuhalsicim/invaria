# Copyright 2026 Zuhal Karadavut
# SPDX-License-Identifier: Apache-2.0
"""Numerical precision pack: stagnation, Krylov defect, quantization, reduction, TF32, adjoints."""

from invaria.packs.precision import adjoint, krylov, quantization, reduction, stagnation, tf32
from invaria.packs.precision._common import DOMAIN
from invaria.packs.precision.adjoint import (
    audit_adjoint_gradient,
    audit_adjoint_horizon_curve,
)
from invaria.packs.precision.krylov import check_krylov_defect
from invaria.packs.precision.quantization import check_quantization_collapse
from invaria.packs.precision.reduction import (
    _round_to_bf16_f32,
    check_reduction_determinism,
)
from invaria.packs.precision.stagnation import check_float32_stagnation
from invaria.packs.precision.tf32 import (
    audit_batch_size_tf32_cliff,
    audit_sheared_lattice_tf32,
    elementwise_shifts_to_cartesian_f32,
    round_to_tf32_f32,
    tf32_matmul,
)

__all__ = [
    "DOMAIN",
    "_round_to_bf16_f32",
    "adjoint",
    "audit_adjoint_gradient",
    "audit_adjoint_horizon_curve",
    "audit_batch_size_tf32_cliff",
    "audit_sheared_lattice_tf32",
    "check_float32_stagnation",
    "check_krylov_defect",
    "check_quantization_collapse",
    "check_reduction_determinism",
    "elementwise_shifts_to_cartesian_f32",
    "krylov",
    "quantization",
    "reduction",
    "round_to_tf32_f32",
    "stagnation",
    "tf32",
    "tf32_matmul",
]
