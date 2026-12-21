# Copyright 2026 Zuhal Karadavut
# SPDX-License-Identifier: Apache-2.0
"""Zero-copy Array API, DLPack, PyTorch, xarray, and Arrow PyCapsule coercion utilities."""

from __future__ import annotations

import importlib
from typing import Any

import numpy as np
from numpy.typing import NDArray


def _reject_scalar_containers(x: Any, *, label: str = "input") -> None:
    if isinstance(x, (str, bytes, bytearray, dict)):
        raise ValueError(f"Expected numeric array or sequence for {label}, got {type(x).__name__}.")


def preserve_namespace_info(x: Any) -> dict[str, str]:
    """Inspect runtime array/tensor protocol metadata without importing third-party frameworks."""
    cls = type(x)
    input_type = f"{cls.__module__}.{cls.__qualname__}"
    dtype_str = str(getattr(x, "dtype", cls.__name__))
    device_str = str(getattr(x, "device", "cpu"))

    if isinstance(x, np.ndarray):
        return {
            "input_type": input_type,
            "protocol": "numpy",
            "namespace": "numpy",
            "dtype": str(x.dtype),
            "device": "cpu",
        }

    if callable(getattr(x, "detach", None)) and callable(getattr(x, "cpu", None)):
        return {
            "input_type": input_type,
            "protocol": "torch_tensor",
            "namespace": cls.__module__.split(".", 1)[0],
            "dtype": dtype_str,
            "device": device_str,
        }

    if hasattr(x, "dims") and hasattr(x, "values") and not callable(getattr(x, "values", None)):
        return {
            "input_type": input_type,
            "protocol": "xarray",
            "namespace": cls.__module__.split(".", 1)[0],
            "dtype": dtype_str,
            "device": device_str,
        }

    if hasattr(x, "__arrow_c_array__") or hasattr(x, "__arrow_c_stream__"):
        return {
            "input_type": input_type,
            "protocol": "arrow_pycapsule",
            "namespace": cls.__module__.split(".", 1)[0],
            "dtype": dtype_str,
            "device": "cpu",
        }

    if hasattr(x, "__array_namespace__") and callable(getattr(x, "__array_namespace__", None)):
        ns_name = cls.__module__.split(".", 1)[0]
        try:
            xp = x.__array_namespace__()
            ns_name = str(getattr(xp, "__name__", type(xp).__name__))
        except Exception:
            pass
        return {
            "input_type": input_type,
            "protocol": "array_api",
            "namespace": ns_name,
            "dtype": dtype_str,
            "device": device_str,
        }

    if hasattr(x, "__dlpack__") and callable(getattr(x, "__dlpack__", None)):
        return {
            "input_type": input_type,
            "protocol": "dlpack",
            "namespace": cls.__module__.split(".", 1)[0],
            "dtype": dtype_str,
            "device": device_str,
        }

    if callable(getattr(x, "to_numpy", None)):
        return {
            "input_type": input_type,
            "protocol": "to_numpy",
            "namespace": cls.__module__.split(".", 1)[0],
            "dtype": dtype_str,
            "device": "cpu",
        }

    return {
        "input_type": input_type,
        "protocol": "sequence_or_scalar",
        "namespace": cls.__module__.split(".", 1)[0],
        "dtype": dtype_str,
        "device": "cpu",
    }


def _coerce_torch_like(x: Any) -> np.ndarray:
    cpu_tensor = x.detach().cpu()
    numpy_fn = getattr(cpu_tensor, "numpy", None)
    if callable(numpy_fn):
        try:
            return np.asarray(numpy_fn())
        except (TypeError, RuntimeError):
            float_fn = getattr(cpu_tensor, "double", None) or getattr(cpu_tensor, "float", None)
            if callable(float_fn):
                return np.asarray(float_fn().numpy())
    if callable(getattr(cpu_tensor, "tolist", None)):
        return np.asarray(cpu_tensor.tolist())
    return np.asarray(cpu_tensor)


def _coerce_arrow_pycapsule(x: Any) -> np.ndarray:
    try:
        pa = importlib.import_module("pyarrow")
    except ModuleNotFoundError:
        pa = None

    if pa is not None:
        if hasattr(x, "__arrow_c_array__"):
            pa_arr = pa.array(x)
            return np.asarray(pa_arr.to_numpy(zero_copy_only=False))
        if hasattr(x, "__arrow_c_stream__"):
            reader = pa.RecordBatchReader.from_stream(x)
            table = reader.read_all()
            cols = [np.asarray(col.to_numpy(zero_copy_only=False)) for col in table.columns]
            return np.column_stack(cols) if cols else np.empty((0, 0), dtype=np.float64)

    to_numpy_fn = getattr(x, "to_numpy", None)
    if callable(to_numpy_fn):
        try:
            return np.asarray(to_numpy_fn(zero_copy_only=False))
        except TypeError:
            return np.asarray(to_numpy_fn())

    to_pylist_fn = getattr(x, "to_pylist", None)
    if callable(to_pylist_fn):
        return np.asarray(to_pylist_fn())

    if hasattr(x, "__dlpack__") and callable(getattr(x, "__dlpack__", None)):
        return np.asarray(np.from_dlpack(x))

    if hasattr(x, "__iter__"):
        return np.asarray(list(x))

    raise TypeError(
        f"Arrow PyCapsule object {type(x).__name__} could not be converted without pyarrow."
    )


def _coerce_array_api(x: Any, *, allow_complex: bool = False) -> np.ndarray:
    xp = x.__array_namespace__()
    candidate = x
    astype_fn = getattr(xp, "astype", None)
    if callable(astype_fn):
        target_dt = (getattr(xp, "complex128", None) if allow_complex else None) or getattr(
            xp, "float64", None
        )
        if target_dt is not None:
            try:
                candidate = astype_fn(x, target_dt)
            except Exception:
                candidate = x

    if hasattr(candidate, "__dlpack__") and callable(getattr(candidate, "__dlpack__", None)):
        try:
            return np.asarray(np.from_dlpack(candidate))
        except (BufferError, TypeError, ValueError, RuntimeError):
            pass

    tolist_fn = getattr(candidate, "tolist", None)
    if callable(tolist_fn):
        return np.asarray(tolist_fn())

    shape = tuple(int(dim) for dim in getattr(candidate, "shape", ()))
    if not shape:
        scalar_val = complex(candidate) if allow_complex else float(candidate)
        return np.asarray(scalar_val)

    total = 1
    for dim in shape:
        total *= dim
    if total == 0:
        return np.empty(shape, dtype=np.complex128 if allow_complex else np.float64)

    reshape_fn = getattr(xp, "reshape", None)
    flat = reshape_fn(candidate, (total,)) if callable(reshape_fn) else candidate
    items = [(complex(flat[idx]) if allow_complex else float(flat[idx])) for idx in range(total)]
    return np.asarray(items).reshape(shape)


def _coerce_raw_ndarray(x: Any, *, allow_complex: bool = False) -> np.ndarray:
    _reject_scalar_containers(x)

    if isinstance(x, np.ndarray):
        return x

    if callable(getattr(x, "detach", None)) and callable(getattr(x, "cpu", None)):
        return _coerce_torch_like(x)

    if hasattr(x, "dims") and hasattr(x, "values") and not callable(getattr(x, "values", None)):
        return _coerce_raw_ndarray(x.values, allow_complex=allow_complex)

    if hasattr(x, "__arrow_c_array__") or hasattr(x, "__arrow_c_stream__"):
        return _coerce_arrow_pycapsule(x)

    if callable(getattr(x, "to_numpy", None)) and not hasattr(x, "__array_namespace__"):
        to_numpy_fn = x.to_numpy
        try:
            return np.asarray(to_numpy_fn(zero_copy_only=False))
        except TypeError:
            return np.asarray(to_numpy_fn())

    if hasattr(x, "__array_namespace__") and callable(getattr(x, "__array_namespace__", None)):
        return _coerce_array_api(x, allow_complex=allow_complex)

    if hasattr(x, "__dlpack__") and callable(getattr(x, "__dlpack__", None)):
        try:
            return np.asarray(np.from_dlpack(x))
        except (BufferError, TypeError, ValueError, RuntimeError):
            numpy_fn = getattr(x, "numpy", None)
            if callable(numpy_fn):
                return np.asarray(numpy_fn())

    if (
        not isinstance(x, (list, tuple, memoryview))
        and hasattr(x, "values")
        and not callable(getattr(x, "values", None))
    ):
        return _coerce_raw_ndarray(x.values, allow_complex=allow_complex)

    if (
        not isinstance(x, (list, tuple, memoryview))
        and hasattr(x, "data")
        and not isinstance(getattr(x, "data", None), (memoryview, bytes, bytearray))
        and not callable(getattr(x, "data", None))
    ):
        return _coerce_raw_ndarray(x.data, allow_complex=allow_complex)

    return np.asarray(x)


def as_f64_array(x: Any) -> NDArray[np.float64]:
    """Coerce Array API, DLPack, PyTorch, xarray, Arrow PyCapsule, or sequences to float64."""
    raw = _coerce_raw_ndarray(x, allow_complex=False)
    if np.iscomplexobj(raw):
        raise ValueError("Complex values cannot be coerced to float64; use as_complex128_array.")
    try:
        return np.asarray(raw, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Could not convert {type(x).__name__} to float64 array: {exc}") from exc


def as_int64_array(x: Any) -> NDArray[np.int64]:
    """Coerce integer index arrays (such as mesh faces) across tensor/Arrow protocols to int64."""
    raw = _coerce_raw_ndarray(x, allow_complex=False)
    if raw.dtype == np.bool_:
        raise ValueError("Boolean masks are not valid integer index arrays.")
    if np.issubdtype(raw.dtype, np.floating) and (
        not np.all(np.isfinite(raw)) or not np.all(np.floor(raw) == raw)
    ):
        raise ValueError("Expected integer values, found non-integer floats.")
    try:
        return np.asarray(raw, dtype=np.int64)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Could not convert {type(x).__name__} to int64 array: {exc}") from exc


def as_complex128_array(x: Any) -> NDArray[np.complex128]:
    """Coerce real or complex tensors across Array API, DLPack, or PyTorch to complex128."""
    raw = _coerce_raw_ndarray(x, allow_complex=True)
    try:
        return np.asarray(raw, dtype=np.complex128)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"Could not convert {type(x).__name__} to complex128 array: {exc}"
        ) from exc
