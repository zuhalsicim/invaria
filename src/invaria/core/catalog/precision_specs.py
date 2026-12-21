# Copyright 2026 Zuhal Karadavut
# SPDX-License-Identifier: Apache-2.0
"""Catalog entries for the Precision domain pack."""

from __future__ import annotations

from invaria.core.catalog.types import GateCatalogEntry

PRECISION_CATALOG: dict[str, GateCatalogEntry] = {
    "precision.float32_stagnation": GateCatalogEntry(
        gate_name="precision.float32_stagnation",
        domain="precision",
        domain_label="Precision",
        plain_title="Float32 Baseline Update Stagnation",
        plain_why=(
            "Adding small per-step increments directly onto a large float32 baseline "
            "(such as micro-kelvin warming on 288.15 K) silently rounds each step back to the "
            "unchanged baseline once updates fall below half an ULP. Short unit tests with "
            "larger steps pass while long simulations freeze in place."
        ),
        key_params=(
            (
                "base_offset",
                "float = 288.15",
                "Baseline state magnitude where increments are accumulated.",
            ),
            (
                "updates",
                "list[float] (64 micro-steps)",
                "Sequence of per-step increments added to the state accumulator.",
            ),
            (
                "max_drop_fraction",
                "float = 0.05",
                "Maximum allowed fraction of non-zero updates lost to float32 rounding.",
            ),
            (
                "max_rel_error",
                "float = 0.05",
                "Maximum allowed relative accumulation drift versus float64.",
            ),
            (
                "suggest_shifted_origin",
                "bool = True",
                "Compare direct float32 accumulation against shifted-origin delta storage.",
            ),
        ),
        passing_example={
            "base_offset": 0.0,
            "updates": [8.0e-6, 9.5e-6, 1.1e-5, 1.25e-5],
            "max_drop_fraction": 0.05,
            "max_rel_error": 0.01,
        },
        failing_example={
            "base_offset": 288.15,
            "updates": [8.0e-6, 8.0e-6, 8.0e-6, 8.0e-6],
            "max_drop_fraction": 0.05,
            "max_rel_error": 0.05,
        },
    ),
    "precision.krylov_defect": GateCatalogEntry(
        gate_name="precision.krylov_defect",
        domain="precision",
        domain_label="Precision",
        plain_title="Float32 Krylov Residual Stagnation",
        plain_why=(
            "A pure float32 Conjugate Gradient solver initialized on a large background field "
            "reports internal convergence while its true float64 residual ||b - Ax||_2 / ||b||_2 "
            "stalls orders of magnitude higher. Checking only the solver return code misses the "
            "stalled true residual that one mixed-precision defect-correction step recovers."
        ),
        key_params=(
            (
                "matrix_diag",
                "list[float] ([4.0] * 24)",
                "Main diagonal of the symmetric positive-definite tridiagonal matrix.",
            ),
            (
                "rhs",
                "list[float] ([1.0] * 24)",
                "Right-hand side target vector b.",
            ),
            (
                "off_diag",
                "float = -1.0",
                "Sub-diagonal and super-diagonal coupling value.",
            ),
            (
                "base_background",
                "float = 1000.0",
                "Initial guess magnitude x0 where float32 cancellation occurs.",
            ),
            (
                "max_rel_residual",
                "float = 1e-5",
                "Maximum allowed true float64 relative residual.",
            ),
        ),
        passing_example={
            "matrix_diag": [4.0, 4.0, 4.0, 4.0, 4.0, 4.0, 4.0, 4.0],
            "rhs": [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
            "off_diag": -1.0,
            "base_background": 0.0,
            "max_rel_residual": 1.0e-5,
        },
        failing_example={
            "matrix_diag": [4.0, 4.0, 4.0, 4.0, 4.0, 4.0, 4.0, 4.0],
            "rhs": [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
            "off_diag": -1.0,
            "base_background": 5000.0,
            "max_rel_residual": 1.0e-5,
        },
    ),
    "precision.quantization_collapse": GateCatalogEntry(
        gate_name="precision.quantization_collapse",
        domain="precision",
        domain_label="Precision",
        plain_title="Silent Quantization Ranking & Contact Collapse",
        plain_why=(
            "Low-bit quantization can flatten nearby outputs into staircase buckets, invert "
            "candidate rankings, or drop long-range contact predictions while keeping aggregate "
            "RMSE comfortably below threshold. Top-line RMSE checks pass even when downstream "
            "ranking selects the wrong physical design."
        ),
        key_params=(
            (
                "fp32_outputs",
                "list[float]",
                "Reference full-precision scalar predictions.",
            ),
            (
                "quant_outputs",
                "list[float]",
                "Quantized scalar predictions evaluated on the same inputs.",
            ),
            (
                "max_rmse",
                "float = 0.15",
                "Maximum allowed aggregate root-mean-square error.",
            ),
            (
                "min_spearman_rho",
                "float = 0.90",
                "Minimum required tie-adjusted Spearman rank correlation.",
            ),
            (
                "max_contact_f1_drop",
                "float = 0.10",
                "Maximum allowed F1 drop when optional binary contact maps are supplied.",
            ),
        ),
        passing_example={
            "fp32_outputs": [0.10, 0.22, 0.35, 0.48, 0.61, 0.74],
            "quant_outputs": [0.102, 0.219, 0.351, 0.478, 0.612, 0.739],
            "max_rmse": 0.05,
            "min_spearman_rho": 0.98,
        },
        failing_example={
            "fp32_outputs": [1.00, 1.01, 1.02, 1.03, 1.04, 1.05, 1.06, 1.07],
            "quant_outputs": [1.04, 1.04, 1.03, 1.03, 1.03, 1.02, 1.02, 1.02],
            "max_rmse": 0.15,
            "min_spearman_rho": 0.90,
        },
    ),
    "precision.reduction_determinism": GateCatalogEntry(
        gate_name="precision.reduction_determinism",
        domain="precision",
        domain_label="Precision",
        plain_title="Float32 & BFloat16 Non-Associative Reduction Drift",
        plain_why=(
            "Parallel GPU reductions, batch-order shuffles, and sequential accumulators associate "
            "float32 and bfloat16 additions differently. Large cancelling baselines swallow small "
            "terms in sequential order while pairwise tree or Kahan-Babuska-Neumaier reductions "
            "preserve them, causing non-deterministic batch results."
        ),
        key_params=(
            (
                "values",
                "list[float] | array",
                (
                    "1D summand vector or 2D batch matrix reduced across multiple "
                    "summation topologies."
                ),
            ),
            (
                "dtype",
                "str = 'float32'",
                "Target reduced accumulator format: 'float32' or 'bfloat16'.",
            ),
            (
                "max_rel_drift",
                "float = 1e-5",
                "Maximum allowed relative spread and drift against float64 reference accumulation.",
            ),
        ),
        passing_example={
            "values": [0.25, 0.5, 0.75, 1.0, -0.5, 0.125, 0.375, 0.5],
            "dtype": "float32",
            "max_rel_drift": 1.0e-5,
        },
        failing_example={
            "values": [20000000.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, -20000000.0],
            "dtype": "float32",
            "max_rel_drift": 1.0e-4,
        },
    ),
}
