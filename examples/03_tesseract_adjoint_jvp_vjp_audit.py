# Copyright 2026 Zuhal Karadavut
# SPDX-License-Identifier: Apache-2.0
"""Example 03: Bilinear <JVP(v), u> = <v, VJP(u)> adjoint audit vs C0 kinks."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from invaria.adapters.tesseract import audit_tesseract_pipeline
from invaria.core.models import Verdict


class ConservativeDiffusionStage:
    name = "conservative_diffusion"

    def __init__(self, op: NDArray[np.float64]) -> None:
        self._op = op

    def apply(self, x: NDArray[np.float64]) -> NDArray[np.float64]:
        return np.asarray(self._op @ np.asarray(x, dtype=np.float64), dtype=np.float64)

    def jvp(self, _x: NDArray[np.float64], v: NDArray[np.float64]) -> NDArray[np.float64]:
        return np.asarray(self._op @ np.asarray(v, dtype=np.float64), dtype=np.float64)

    def vjp(self, _x: NDArray[np.float64], u: NDArray[np.float64]) -> NDArray[np.float64]:
        return np.asarray(self._op.T @ np.asarray(u, dtype=np.float64), dtype=np.float64)


class MissingTransposeAdvectionStage:
    name = "broken_custom_vjp_advection"

    def __init__(self, op: NDArray[np.float64]) -> None:
        self._op = op

    def apply(self, x: NDArray[np.float64]) -> NDArray[np.float64]:
        return np.asarray(self._op @ np.asarray(x, dtype=np.float64), dtype=np.float64)

    def jacobian_vector_product(
        self, _x: NDArray[np.float64], v: NDArray[np.float64]
    ) -> NDArray[np.float64]:
        return np.asarray(self._op @ np.asarray(v, dtype=np.float64), dtype=np.float64)

    def vector_jacobian_product(
        self, _x: NDArray[np.float64], u: NDArray[np.float64]
    ) -> NDArray[np.float64]:
        # Bug: omitted transpose (.T) on non-symmetric advection operator
        return np.asarray(self._op @ np.asarray(u, dtype=np.float64), dtype=np.float64)


class ReluFluxLimiterStage:
    name = "relu_flux_limiter"

    def apply(self, x: NDArray[np.float64]) -> NDArray[np.float64]:
        arr = np.asarray(x, dtype=np.float64)
        return np.where(arr >= 0.0, arr, 0.0)

    def jvp(self, x: NDArray[np.float64], v: NDArray[np.float64]) -> NDArray[np.float64]:
        mask = (np.asarray(x, dtype=np.float64) >= 0.0).astype(np.float64)
        return np.asarray(mask * np.asarray(v, dtype=np.float64), dtype=np.float64)

    def vjp(self, x: NDArray[np.float64], u: NDArray[np.float64]) -> NDArray[np.float64]:
        mask = (np.asarray(x, dtype=np.float64) >= 0.0).astype(np.float64)
        return np.asarray(mask * np.asarray(u, dtype=np.float64), dtype=np.float64)


def main() -> int:
    op = np.array([[0.75, 0.15], [0.25, 0.85]], dtype=np.float64)
    state = np.array([1.4, 0.6], dtype=np.float64)

    good_stage = ConservativeDiffusionStage(op)
    bad_stage = MissingTransposeAdvectionStage(op)
    kink_stage = ReluFluxLimiterStage()

    clean_rep = audit_tesseract_pipeline(
        [good_stage],
        state,
        conservation_fn=lambda x_in, y_out: float(np.sum(y_out) - np.sum(x_in)),
    )
    assert clean_rep.verdict == Verdict.PASS

    broken_rep = audit_tesseract_pipeline([good_stage, bad_stage], state)
    assert broken_rep.verdict == Verdict.FAIL
    assert broken_rep.metrics["faulty_stage_index"] == 1
    assert broken_rep.metrics["faulty_stage_name"] == "broken_custom_vjp_advection"

    kink_rep = audit_tesseract_pipeline(kink_stage, np.array([0.0, 0.0], dtype=np.float64))
    assert kink_rep.verdict == Verdict.HOLD

    print(f"Conservative stage: {clean_rep.verdict.value} ({clean_rep.summary})")
    print(
        f"Broken custom VJP pipeline: {broken_rep.verdict.value} "
        f"(localized stage={broken_rep.metrics['faulty_stage_name']})"
    )
    print(f"Non-smooth C0 kink at x=0: {kink_rep.verdict.value} ({kink_rep.summary})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
