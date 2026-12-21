# Copyright 2026 Zuhal Karadavut
# SPDX-License-Identifier: Apache-2.0
"""Example 02: Zero-dependency Array API, DLPack, PyTorch, and Arrow PyCapsule ingestion."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from numpy.typing import NDArray

import invaria
from invaria.core.array_io import preserve_namespace_info
from invaria.core.models import Verdict


class DuckArrayApiTensor:
    """Minimal Python Array API (`__array_namespace__` + `__dlpack__`) wrapper."""

    def __init__(self, values: list[float]) -> None:
        self._buf: NDArray[np.float64] = np.asarray(values, dtype=np.float64)
        self.shape = self._buf.shape
        self.dtype = "float64"
        self.device = "cpu"

    def __array_namespace__(self, api_version: str | None = None) -> Any:
        del api_version
        return np

    def __dlpack__(self, *_args: Any, **_kwargs: Any) -> Any:
        return self._buf.__dlpack__()

    def __dlpack_device__(self) -> tuple[int, int]:
        return self._buf.__dlpack_device__()


class DuckWarpDlpackBuffer:
    """Minimal GPU-simulating DLPack buffer (`__dlpack__` without `__array_namespace__`)."""

    def __init__(self, values: list[float]) -> None:
        self._buf: NDArray[np.float32] = np.asarray(values, dtype=np.float32)
        self.dtype = "wp.float32"
        self.device = "cuda:0"

    def __dlpack__(self, *_args: Any, **_kwargs: Any) -> Any:
        return self._buf.__dlpack__()

    def __dlpack_device__(self) -> tuple[int, int]:
        return self._buf.__dlpack_device__()


class DuckTorchCudaTensor:
    """Minimal PyTorch-like autograd tensor requiring `.detach().cpu().numpy()`."""

    def __init__(
        self,
        buf: NDArray[np.complex128],
        *,
        on_cuda: bool = True,
        requires_grad: bool = True,
    ) -> None:
        self._buf = buf
        self._on_cuda = on_cuda
        self._requires_grad = requires_grad
        self.dtype = "torch.complex128"
        self.device = "cuda:0" if on_cuda else "cpu"

    def detach(self) -> DuckTorchCudaTensor:
        return DuckTorchCudaTensor(self._buf, on_cuda=self._on_cuda, requires_grad=False)

    def cpu(self) -> DuckTorchCudaTensor:
        return DuckTorchCudaTensor(self._buf, on_cuda=False, requires_grad=self._requires_grad)

    def numpy(self) -> NDArray[np.complex128]:
        if self._on_cuda or self._requires_grad:
            raise RuntimeError("Tensor must be detached and moved to CPU first.")
        return self._buf


class DuckArrowColumn:
    """Minimal Apache Arrow PyCapsule (`__arrow_c_array__`) column."""

    def __init__(self, rows: list[list[float]] | list[float]) -> None:
        self._arr: NDArray[np.float64] = np.asarray(rows, dtype=np.float64)
        self.dtype = "arrow.double"

    def __arrow_c_array__(self, requested_schema: Any = None) -> tuple[object, object]:
        del requested_schema
        return (object(), object())

    def to_numpy(self, zero_copy_only: bool = False) -> NDArray[np.float64]:
        del zero_copy_only
        return self._arr


def main() -> int:
    updates_api = DuckArrayApiTensor([1.5e-4, 2.0e-4, 2.5e-4, 3.0e-4])
    energies_dl = DuckWarpDlpackBuffer([1.0 + 0.002 * math.sin(0.5 * k) for k in range(32)])
    rho_torch = DuckTorchCudaTensor(
        np.array([[0.65 + 0.0j, 0.20 - 0.10j], [0.20 + 0.10j, 0.35 + 0.0j]], dtype=np.complex128)
    )
    x_train_arrow = DuckArrowColumn([[0.1, 1.2], [0.5, -0.8], [-0.9, 0.3], [1.4, 0.7]])
    y_train_arrow = DuckArrowColumn([0.0, 1.0, 0.0, 1.0])
    x_test_arrow = DuckArrowColumn([[0.25, 0.9], [-0.4, -0.2]])

    assert preserve_namespace_info(updates_api)["protocol"] == "array_api"
    assert preserve_namespace_info(energies_dl)["protocol"] == "dlpack"
    assert preserve_namespace_info(rho_torch)["protocol"] == "torch_tensor"
    assert preserve_namespace_info(x_train_arrow)["protocol"] == "arrow_pycapsule"

    r_prec = invaria.check("precision.float32_stagnation", base_offset=0.0, updates=updates_api)
    r_phys = invaria.check("physics.symplectic_energy", energies=energies_dl, dt=0.005)
    r_quan = invaria.check("quantum.cptp_trace_positivity", rho=rho_torch)
    r_stat = invaria.check(
        "stats.split_leakage",
        X_train=x_train_arrow,
        y_train=y_train_arrow,
        X_test=x_test_arrow,
    )

    for label, rep in (
        ("Array API -> precision.float32_stagnation", r_prec),
        ("DLPack -> physics.symplectic_energy", r_phys),
        ("PyTorch CUDA -> quantum.cptp_trace_positivity", r_quan),
        ("Arrow PyCapsule -> stats.split_leakage", r_stat),
    ):
        assert rep.verdict == Verdict.PASS
        print(f"{label}: {rep.verdict.value}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
