# Copyright 2026 Zuhal Karadavut
# SPDX-License-Identifier: Apache-2.0
"""Tabular constant-target chunk collapse and canonical SHA-256 split-leakage gate."""

from __future__ import annotations

import hashlib
import itertools
import math
from pathlib import Path
from typing import Any

import numpy as np

from invaria.core.array_io import as_f64_array
from invaria.core.models import Finding, GateReport, Severity, Verdict
from invaria.core.registry import register_gate
from invaria.packs.stats_eval._binomial import _DOMAIN


def _canonical_row_sha256(row: np.ndarray) -> str:
    clean = np.where(row == 0.0, 0.0, row).astype(np.float64)
    return hashlib.sha256(clean.tobytes()).hexdigest()


@register_gate(
    name="stats.split_leakage",
    domain=_DOMAIN,
    description=(
        "Audits tabular and in-context (X_train, y_train, X_test) splits for constant-target "
        "context/chunk variance collapse (ptp(y_train) == 0) and exact or near-duplicate "
        "train-to-test row leakage."
    ),
    source_repos=("PriorLabs/TabPFN", "release-gate"),
)
def gate_split_leakage(params: dict[str, Any], base_dir: Path) -> GateReport:
    """Detect zero-variance context target chunks and exact/near-duplicate train-test rows."""
    del base_dir
    gate_name = "stats.split_leakage"

    default_x_train = [
        [0.10, 1.20, -0.50],
        [0.45, -0.80, 1.10],
        [-0.90, 0.30, 0.75],
        [1.35, 0.65, -1.20],
    ]
    default_y_train = [0.0, 1.0, 0.0, 1.0]
    default_x_test = [
        [0.25, 0.90, -0.10],
        [-0.40, -0.20, 0.60],
    ]

    try:
        x_train = as_f64_array(params.get("X_train", default_x_train))
        y_train = as_f64_array(params.get("y_train", default_y_train))
        x_test = as_f64_array(params.get("X_test", default_x_test))
    except (ValueError, TypeError) as exc:
        finding = Finding(
            code="SPLIT_INVALID_SHAPES",
            severity=Severity.ERROR,
            message=f"Tabular split arrays could not be converted to float64: {exc}",
            subject="X_train",
            remediation="Provide finite 2D X_train, 1D y_train, and 2D X_test numeric arrays.",
        )
        return GateReport(
            gate_name=gate_name,
            domain=_DOMAIN,
            verdict=Verdict.FAIL,
            summary="Malformed tabular split inputs.",
            findings=(finding,),
        )

    near_dup_atol = float(params.get("near_dup_atol", 1.0e-8))
    max_leakage_fraction = float(params.get("max_leakage_fraction", 0.0))
    raw_chunk_size = params.get("chunk_size")

    if (
        x_train.ndim != 2
        or x_test.ndim != 2
        or y_train.ndim != 1
        or x_train.shape[0] < 2
        or x_test.shape[0] < 1
        or x_train.shape[1] < 1
        or x_train.shape[1] != x_test.shape[1]
        or x_train.shape[0] != y_train.shape[0]
        or not np.all(np.isfinite(x_train))
        or not np.all(np.isfinite(y_train))
        or not np.all(np.isfinite(x_test))
        or not math.isfinite(near_dup_atol)
        or near_dup_atol < 0.0
        or not math.isfinite(max_leakage_fraction)
        or not (0.0 <= max_leakage_fraction <= 1.0)
    ):
        finding = Finding(
            code="SPLIT_INVALID_SHAPES",
            severity=Severity.ERROR,
            message=(
                f"Expected finite X_train (N >= 2, D >= 1), y_train (N,), and X_test (M >= 1, D); "
                f"got X_train={x_train.shape}, y_train={y_train.shape}, X_test={x_test.shape}."
            ),
            subject="X_train",
            remediation="Align feature counts D and match len(y_train) == X_train.shape[0] >= 2.",
        )
        return GateReport(
            gate_name=gate_name,
            domain=_DOMAIN,
            verdict=Verdict.FAIL,
            summary="Invalid or non-finite tabular split dimensions.",
            findings=(finding,),
        )

    findings: list[Finding] = []
    chunk_size: int | None = None
    if raw_chunk_size is not None:
        if (
            isinstance(raw_chunk_size, bool)
            or not isinstance(raw_chunk_size, int)
            or raw_chunk_size < 2
        ):
            findings.append(
                Finding(
                    code="SPLIT_INVALID_SHAPES",
                    severity=Severity.ERROR,
                    message=f"chunk_size ({raw_chunk_size!r}) must be an integer >= 2.",
                    subject="chunk_size",
                    remediation="Set chunk_size >= 2 or omit chunk_size.",
                )
            )
        else:
            chunk_size = int(raw_chunk_size)

    y_ptp = float(np.ptp(y_train))
    if y_ptp <= 1.0e-15:
        findings.append(
            Finding(
                code="CONSTANT_TARGET_CONTEXT_COLLAPSE",
                severity=Severity.ERROR,
                message=(
                    f"Training context target y_train has zero range (ptp={y_ptp:.3e}), "
                    f"causing 0/0 NaN collapse during standardization."
                ),
                subject="y_train",
                measured=round(y_ptp, 12),
                threshold="> 1e-15",
                remediation=(
                    "Stratify context splits so y_train contains >= 2 distinct values or guard "
                    "zero-variance target normalization."
                ),
            )
        )

    constant_chunks = 0
    if chunk_size is not None and y_ptp > 1.0e-15:
        n_train = int(y_train.shape[0])
        for start in range(0, n_train, chunk_size):
            sub_y = y_train[start : start + chunk_size]
            if sub_y.shape[0] >= 2 and float(np.ptp(sub_y)) <= 1.0e-15:
                constant_chunks += 1
        if constant_chunks > 0:
            findings.append(
                Finding(
                    code="CONSTANT_TARGET_CHUNK_COLLAPSE",
                    severity=Severity.ERROR,
                    message=(
                        f"Detected {constant_chunks} constant-target context chunk(s) of size "
                        f"{chunk_size} with ptp(y_chunk) == 0."
                    ),
                    subject="y_train",
                    measured=constant_chunks,
                    threshold=0,
                    remediation=(
                        "Shuffle or stratify ensemble context chunks before per-chunk target "
                        "standardization."
                    ),
                )
            )

    n_train = int(x_train.shape[0])
    n_test = int(x_test.shape[0])
    train_hashes = {_canonical_row_sha256(x_train[i]) for i in range(n_train)}

    exact_dup_test_rows = 0
    near_dup_test_rows = 0
    use_pairwise = (n_train * n_test) <= 50_000
    grid_buckets: dict[tuple[int, ...], list[int]] = {}
    bucket_rows: dict[tuple[int, ...], np.ndarray] = {}
    key_dims: list[int] = []
    if not use_pairwise and near_dup_atol > 0.0:
        inv_cell = 1.0 / (2.0 * near_dup_atol)
        # Key on up to 4 coordinates, taking those with the most distinct training values so that
        # constant or categorical columns do not crowd the rows into a few buckets
        sorted_cols = np.sort(x_train, axis=0)
        n_distinct = np.count_nonzero(sorted_cols[1:] != sorted_cols[:-1], axis=0)
        key_dims = np.argsort(-n_distinct, kind="stable")[:4].tolist()
        for tr_idx in range(n_train):
            key = tuple(int(math.floor(float(v) * inv_cell)) for v in x_train[tr_idx, key_dims])
            grid_buckets.setdefault(key, []).append(tr_idx)
        # Copy each bucket's rows out once here, not again for every test row that visits it
        bucket_rows = {key: x_train[rows] for key, rows in grid_buckets.items()}

    for te_idx in range(n_test):
        row_te = x_test[te_idx]
        if _canonical_row_sha256(row_te) in train_hashes:
            exact_dup_test_rows += 1
            near_dup_test_rows += 1
            continue
        if near_dup_atol > 0.0:
            if use_pairwise:
                linf = np.max(np.abs(x_train - row_te), axis=1)
                if bool(np.any(linf <= near_dup_atol)):
                    near_dup_test_rows += 1
            else:
                inv_cell = 1.0 / (2.0 * near_dup_atol)
                base_key = [int(math.floor(float(v) * inv_cell)) for v in row_te[key_dims]]
                # Cells are 2 * near_dup_atol wide, so a near-duplicate lies at most one cell away
                # along each key coordinate: check all 3**len(key_dims) buckets around the row and
                # confirm candidates on every coordinate
                for near_key in itertools.product(*((c - 1, c, c + 1) for c in base_key)):
                    cand_rows = bucket_rows.get(near_key)
                    if cand_rows is None:
                        continue
                    linf = np.max(np.abs(cand_rows - row_te), axis=1)
                    if bool(np.any(linf <= near_dup_atol)):
                        near_dup_test_rows += 1
                        break

    leakage_fraction = near_dup_test_rows / n_test
    if leakage_fraction > max_leakage_fraction:
        findings.append(
            Finding(
                code="TRAIN_TEST_ROW_LEAKAGE",
                severity=Severity.ERROR,
                message=(
                    f"Detected {near_dup_test_rows}/{n_test} ({leakage_fraction:.2%}) X_test rows "
                    f"leaking from X_train ({exact_dup_test_rows} exact hash matches, "
                    f"near_dup_atol={near_dup_atol:.1e}) > max_leakage_fraction "
                    f"{max_leakage_fraction:.2%}."
                ),
                subject="X_test",
                measured=round(leakage_fraction, 6),
                threshold=max_leakage_fraction,
                remediation=(
                    "Deduplicate entities by canonical row hash or group ID before train/test "
                    "splitting."
                ),
            )
        )

    verdict = Verdict.FAIL if findings else Verdict.PASS
    return GateReport(
        gate_name=gate_name,
        domain=_DOMAIN,
        verdict=verdict,
        summary=(
            f"Split audit (train={n_train}, test={n_test}): y_ptp={y_ptp:.4g}, "
            f"constant_chunks={constant_chunks}, leaked_test_rows={near_dup_test_rows}/{n_test}."
        ),
        metrics={
            "n_train": n_train,
            "n_test": n_test,
            "n_features": int(x_train.shape[1]),
            "y_train_ptp": round(y_ptp, 10),
            "constant_chunks": constant_chunks,
            "exact_duplicate_test_rows": exact_dup_test_rows,
            "leaked_test_rows": near_dup_test_rows,
            "leakage_fraction": round(leakage_fraction, 6),
            "max_leakage_fraction": max_leakage_fraction,
            "near_dup_atol": near_dup_atol,
        },
        findings=tuple(findings),
    )
