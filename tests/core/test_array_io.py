# Copyright 2026 Zuhal Karadavut
# SPDX-License-Identifier: Apache-2.0
"""Unit tests for zero-copy Array API, DLPack, PyTorch, xarray, and Arrow coercion."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

import invaria
from invaria.core.array_io import (
    as_complex128_array,
    as_f64_array,
    as_int64_array,
    preserve_namespace_info,
)
from invaria.core.models import Verdict


class _MockStrictNamespace:
    __name__ = "array_api_strict_mock"
    float64 = "float64"

    @staticmethod
    def astype(obj: _MockArrayApiNoDlpack, _dt: Any) -> _MockArrayApiNoDlpack:
        return obj

    @staticmethod
    def reshape(obj: _MockArrayApiNoDlpack, shape: tuple[int, ...]) -> _MockArrayApiNoDlpack:
        return _MockArrayApiNoDlpack(obj._buf.reshape(shape))


class _MockArrayApiNoDlpack:
    """Forbids implicit __array__ and lacks __dlpack__ / tolist, requiring Array API indexing."""

    def __init__(self, arr: np.ndarray) -> None:
        self._buf = np.asarray(arr, dtype=np.float64)
        self.shape = self._buf.shape
        self.dtype = "strict_f32"
        self.device = "strict_cpu"

    def __array__(self, *_args: Any, **_kwargs: Any) -> np.ndarray:
        raise TypeError("Implicit conversion via __array__ is forbidden by array_api_strict.")

    def __array_namespace__(self, api_version: str | None = None) -> Any:
        del api_version
        return _MockStrictNamespace

    def __getitem__(self, idx: int) -> _MockArrayApiNoDlpack:
        return _MockArrayApiNoDlpack(np.asarray(self._buf[idx]))

    def __float__(self) -> float:
        return float(self._buf.item())


class _MockArrayApiWithDlpack:
    """Forbids implicit __array__ while supporting zero-copy __dlpack__."""

    def __init__(self, arr: np.ndarray) -> None:
        self._buf = np.asarray(arr, dtype=np.float64)
        self.shape = self._buf.shape
        self.dtype = "float64"
        self.device = "cpu"

    def __array__(self, *_args: Any, **_kwargs: Any) -> np.ndarray:
        raise TypeError("Implicit __array__ forbidden; use DLPack.")

    def __array_namespace__(self, api_version: str | None = None) -> Any:
        del api_version
        return np

    def __dlpack__(self, *_args: Any, **_kwargs: Any) -> Any:
        return self._buf.__dlpack__()

    def __dlpack_device__(self) -> tuple[int, int]:
        return self._buf.__dlpack_device__()


class _MockWarpDlpackOnly:
    """Mimics NVIDIA Warp wp.array exposing __dlpack__ without __array_namespace__."""

    def __init__(self, arr: np.ndarray) -> None:
        self._buf = np.asarray(arr, dtype=np.float32)
        self.dtype = "wp.float32"
        self.device = "cuda:0"

    def __dlpack__(self, *_args: Any, **_kwargs: Any) -> Any:
        return self._buf.__dlpack__()

    def __dlpack_device__(self) -> tuple[int, int]:
        return self._buf.__dlpack_device__()


class _MockTorchCudaTensor:
    """Mimics a PyTorch CUDA autograd tensor that raises if .detach().cpu() is skipped."""

    def __init__(
        self,
        arr: np.ndarray,
        *,
        on_cuda: bool = True,
        requires_grad: bool = True,
        is_bf16: bool = False,
    ) -> None:
        self._buf = np.asarray(arr)
        self._on_cuda = on_cuda
        self._requires_grad = requires_grad
        self._is_bf16 = is_bf16
        self.dtype = "torch.bfloat16" if is_bf16 else f"torch.{self._buf.dtype}"
        self.device = "cuda:0" if on_cuda else "cpu"

    def __array__(self, *_args: Any, **_kwargs: Any) -> np.ndarray:
        raise RuntimeError("Can't call numpy() on CUDA tensor with requires_grad=True.")

    def detach(self) -> _MockTorchCudaTensor:
        return _MockTorchCudaTensor(
            self._buf,
            on_cuda=self._on_cuda,
            requires_grad=False,
            is_bf16=self._is_bf16,
        )

    def cpu(self) -> _MockTorchCudaTensor:
        return _MockTorchCudaTensor(
            self._buf,
            on_cuda=False,
            requires_grad=self._requires_grad,
            is_bf16=self._is_bf16,
        )

    def float(self) -> _MockTorchCudaTensor:
        return _MockTorchCudaTensor(
            self._buf.astype(np.float32),
            on_cuda=self._on_cuda,
            requires_grad=self._requires_grad,
            is_bf16=False,
        )

    def numpy(self) -> np.ndarray:
        if self._on_cuda or self._requires_grad:
            raise RuntimeError("Must call .detach().cpu().numpy()")
        if self._is_bf16:
            raise TypeError("Got unsupported ScalarType BFloat16")
        return self._buf


class _MockArrowPyCapsuleColumn:
    """Mimics an Arrow/Polars/DuckDB column implementing __arrow_c_array__."""

    def __init__(self, values: list[float]) -> None:
        self._vals = list(values)
        self.dtype = "arrow.double"

    def __arrow_c_array__(self, requested_schema: Any = None) -> tuple[object, object]:
        del requested_schema
        return (object(), object())

    def to_numpy(self, zero_copy_only: bool = False) -> np.ndarray:
        del zero_copy_only
        return np.asarray(self._vals, dtype=np.float64)


class _MockXarrayDataArray:
    """Mimics xarray.DataArray wrapping a tensor inside .values with .dims."""

    def __init__(self, values: Any, dims: tuple[str, ...] = ("x",)) -> None:
        self.values = values
        self.dims = dims
        self.dtype = "float64"


def test_array_io_coerces_all_protocols_and_feeds_gates_directly() -> None:
    base = np.array([[1.0, 2.5], [-0.5, 4.0]], dtype=np.float64)

    strict_no_dl = _MockArrayApiNoDlpack(base)
    assert preserve_namespace_info(strict_no_dl)["protocol"] == "array_api"
    np.testing.assert_allclose(as_f64_array(strict_no_dl), base)

    strict_dl = _MockArrayApiWithDlpack(base)
    assert preserve_namespace_info(strict_dl)["protocol"] == "array_api"
    np.testing.assert_allclose(as_f64_array(strict_dl), base)

    warp_arr = _MockWarpDlpackOnly(base)
    assert preserve_namespace_info(warp_arr)["protocol"] == "dlpack"
    np.testing.assert_allclose(as_f64_array(warp_arr), base, rtol=1e-6)

    torch_cuda = _MockTorchCudaTensor(base, on_cuda=True, requires_grad=True, is_bf16=False)
    info_torch = preserve_namespace_info(torch_cuda)
    assert info_torch["protocol"] == "torch_tensor"
    assert info_torch["device"] == "cuda:0"
    np.testing.assert_allclose(as_f64_array(torch_cuda), base)

    torch_bf16 = _MockTorchCudaTensor(base, on_cuda=True, requires_grad=True, is_bf16=True)
    np.testing.assert_allclose(as_f64_array(torch_bf16), base)

    arrow_col = _MockArrowPyCapsuleColumn([8.0e-6, 9.5e-6, 1.1e-5, 1.25e-5])
    assert preserve_namespace_info(arrow_col)["protocol"] == "arrow_pycapsule"
    np.testing.assert_allclose(as_f64_array(arrow_col), [8.0e-6, 9.5e-6, 1.1e-5, 1.25e-5])

    xr_da = _MockXarrayDataArray(
        _MockTorchCudaTensor(np.array([345.0, 380.0, 395.0, 380.0, 345.0]))
    )
    assert preserve_namespace_info(xr_da)["protocol"] == "xarray"

    # Pass non-NumPy tensor objects directly into invaria.check(...)
    rep_fp32 = invaria.check(
        "precision.float32_stagnation",
        base_offset=0.0,
        updates=arrow_col,
    )
    assert rep_fp32.verdict == Verdict.PASS

    rep_therm = invaria.check(
        "physics.thermal_conservation",
        temperatures=xr_da,
        source_watts=_MockArrayApiNoDlpack(np.array([10.0, 20.0, 30.0, 20.0, 10.0])),
    )
    assert rep_therm.verdict == Verdict.PASS

    complex_torch = _MockTorchCudaTensor(
        np.array([[0.65 + 0.0j, 0.25 - 0.10j], [0.25 + 0.10j, 0.35 + 0.0j]]),
        on_cuda=True,
        requires_grad=False,
    )
    np.testing.assert_allclose(
        as_complex128_array(complex_torch),
        np.array([[0.65 + 0.0j, 0.25 - 0.10j], [0.25 + 0.10j, 0.35 + 0.0j]]),
    )
    rep_q = invaria.check("quantum.cptp_trace_positivity", rho=complex_torch)
    assert rep_q.verdict == Verdict.PASS


def test_array_io_rejects_scalar_containers_booleans_and_complex_to_float64() -> None:
    for bad in ("string", b"bytes", {"a": 1}):
        with pytest.raises(ValueError):
            as_f64_array(bad)
    with pytest.raises(ValueError):
        as_f64_array(np.array([1.0 + 2.0j]))
    with pytest.raises(ValueError):
        as_int64_array(np.array([True, False]))
    with pytest.raises(ValueError):
        as_int64_array(np.array([1.5, 2.0]))
