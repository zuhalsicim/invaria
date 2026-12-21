"""Unit tests for v1.1.0 array_io protocols, 7 new gates, PhysDeckTrace v1, and coupled CLI."""

from __future__ import annotations

import base64
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import invaria
from invaria.cli import main
from invaria.core.array_io import as_complex128_array, as_f64_array, preserve_namespace_info
from invaria.core.models import Verdict

REPO_ROOT = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------------------
# 1. Mock protocol objects for Array API, DLPack, Arrow PyCapsule, PyTorch, xarray
# ---------------------------------------------------------------------------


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


# ---------------------------------------------------------------------------
# 2. All 7 new v1.1.0 gates
# ---------------------------------------------------------------------------


def test_gate_precision_reduction_determinism_fp32_and_bf16() -> None:
    pass_rep = invaria.check(
        "precision.reduction_determinism",
        values=[0.25, 0.5, 0.75, 1.0, -0.5, 0.125, 0.375, 0.5],
        dtype="float32",
    )
    assert pass_rep.verdict == Verdict.PASS

    # 2.0e7 + 64 * 1.0 - 2.0e7: sequential float32 -> 0.0, pairwise -> 62.0, KBN -> 64.0
    swallowed = [2.0e7, *([1.0] * 64), -2.0e7]
    fail_fp32 = invaria.check(
        "precision.reduction_determinism",
        values=swallowed,
        dtype="float32",
        max_rel_drift=1.0e-4,
    )
    assert fail_fp32.verdict == Verdict.FAIL
    assert fail_fp32.metrics["fp64_reference_sum"] == pytest.approx(64.0)
    assert fail_fp32.metrics["sequential_forward_sum"] == pytest.approx(0.0)
    assert fail_fp32.metrics["pairwise_tree_sum"] == pytest.approx(62.0)
    assert fail_fp32.metrics["kbn_compensated_sum"] == pytest.approx(64.0)
    assert any(f.code == "NON_ASSOCIATIVE_REDUCTION_DRIFT" for f in fail_fp32.findings)

    # BFloat16 has 7 mantissa bits (ULP at 256.0 is 2.0, so 256.0 + 0.75 rounds back to 256.0)
    bf16_fail = invaria.check(
        "precision.reduction_determinism",
        values=[256.0, *([0.75] * 32), -256.0],
        dtype="bfloat16",
        max_rel_drift=1.0e-3,
    )
    assert bf16_fail.verdict == Verdict.FAIL

    empty_rep = invaria.check("precision.reduction_determinism", values=[])
    assert empty_rep.verdict == Verdict.INSUFFICIENT_POWER


def test_gate_physics_symplectic_energy_verlet_vs_secular_euler() -> None:
    oscillating = [1.0 + 0.003 * math.sin(0.6 * k) for k in range(80)]
    pass_rep = invaria.check(
        "physics.symplectic_energy",
        energies=oscillating,
        dt=0.005,
        max_rel_drift=0.01,
        max_secular_slope_per_step=1.0e-4,
    )
    assert pass_rep.verdict == Verdict.PASS

    # Monotonic explicit-Euler secular energy injection (0.04% per step -> 1.56% over 40 steps:
    # peak drift < 0.02 naive band, yet secular slope 4e-4 > 1e-4 catches it)
    secular = [1.0 * (1.0 + 4.0e-4 * k) for k in range(40)]
    fail_rep = invaria.check(
        "physics.symplectic_energy",
        energies=secular,
        dt=0.005,
        max_rel_drift=0.02,
        max_secular_slope_per_step=1.0e-4,
    )
    assert fail_rep.verdict == Verdict.FAIL
    assert any(f.code == "SYMPLECTIC_SECULAR_ENERGY_DRIFT" for f in fail_rep.findings)

    short_rep = invaria.check("physics.symplectic_energy", energies=[1.0, 1.0, 1.0])
    assert short_rep.verdict == Verdict.INSUFFICIENT_POWER


def test_gate_geometry_manifold_watertight_topology_volume_and_submesh_drops() -> None:
    verts = [
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
    ]
    faces_outward = [
        [0, 2, 1],
        [0, 1, 3],
        [0, 3, 2],
        [1, 2, 3],
    ]
    ok = invaria.check(
        "geometry.manifold_watertight",
        vertices=verts,
        faces=faces_outward,
        expected_components=1,
        expected_euler=2,
    )
    assert ok.verdict == Verdict.PASS
    assert ok.metrics["euler_characteristic"] == 2
    assert float(ok.metrics["signed_volume"]) == pytest.approx(1.0 / 6.0, rel=1e-6)

    # Silent sub-mesh drop (expected 2 solids, only 1 exported)
    submesh_drop = invaria.check(
        "geometry.manifold_watertight",
        vertices=verts,
        faces=faces_outward,
        expected_components=2,
    )
    assert submesh_drop.verdict == Verdict.FAIL
    assert any(f.code == "SILENT_SUBMESH_COMPONENT_MISMATCH" for f in submesh_drop.findings)

    # Inverted face normals -> negative signed volume
    inverted_faces = [[f[0], f[2], f[1]] for f in faces_outward]
    inv_rep = invaria.check("geometry.manifold_watertight", vertices=verts, faces=inverted_faces)
    assert inv_rep.verdict == Verdict.FAIL
    assert any(f.code == "MESH_NONPOSITIVE_SIGNED_VOLUME" for f in inv_rep.findings)


def test_gate_geometry_oriented_aabb_clearance_and_whitney_peg_jamming() -> None:
    ok = invaria.check(
        "geometry.oriented_aabb_clearance",
        center=[0.0, 0.0, 0.0],
        half_extents=[0.03, 0.01, 0.02],
        rotation_matrix=[[0.8, -0.6, 0.0], [0.6, 0.8, 0.0], [0.0, 0.0, 1.0]],
        obstacle_center=[0.06, 0.06, 0.0],
        obstacle_half_extents=[0.02, 0.02, 0.02],
        min_clearance_m=0.005,
    )
    assert ok.verdict == Verdict.PASS

    # Rotated long bar overlaps obstacle in 15-axis OBB SAT + high tilt moment jams Whitney peg
    jammed = invaria.check(
        "geometry.oriented_aabb_clearance",
        center=[0.0, 0.0, 0.0],
        half_extents=[0.08, 0.01, 0.02],
        rotation_matrix=[[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]],
        obstacle_center=[0.0, 0.07, 0.0],
        obstacle_half_extents=[0.02, 0.02, 0.02],
        min_clearance_m=0.002,
        mu=0.4,
        f1_n=15.0,
        f2_n=1.0,
        moment_nm=0.05,
        peg_radius_m=0.005,
        insertion_force_z_n=10.0,
    )
    assert jammed.verdict == Verdict.FAIL
    codes = {f.code for f in jammed.findings}
    assert "OBB_CLEARANCE_VIOLATION" in codes
    assert "WHITNEY_CONTACT_JAMMING_RISK" in codes


def test_gate_optics_nyquist_propagation_transfer_impulse_and_phase_mask() -> None:
    ok = invaria.check(
        "optics.nyquist_propagation",
        wavelength_m=500.0e-9,
        dx_m=5.0e-6,
        grid_size=256,
        propagation_z_m=0.005,
    )
    assert ok.verdict == Verdict.PASS

    aliased = invaria.check(
        "optics.nyquist_propagation",
        wavelength_m=500.0e-9,
        dx_m=5.0e-6,
        grid_size=256,
        propagation_z_m=0.050,
    )
    assert aliased.verdict == Verdict.FAIL
    assert any(f.code == "NYQUIST_PHASE_ALIASING" for f in aliased.findings)

    # Zero-padding by 4x expands effective aperture L_eff and restores Nyquist compliance
    padded = invaria.check(
        "optics.nyquist_propagation",
        wavelength_m=500.0e-9,
        dx_m=5.0e-6,
        grid_size=256,
        propagation_z_m=0.050,
        pad_factor=4.0,
    )
    assert padded.verdict == Verdict.PASS

    # Direct unwrapped phase_field jump > pi
    mask_alias = invaria.check(
        "optics.nyquist_propagation",
        wavelength_m=500.0e-9,
        dx_m=5.0e-6,
        grid_size=256,
        propagation_z_m=0.005,
        phase_field=[0.0, 1.2, 4.9],
    )
    assert mask_alias.verdict == Verdict.FAIL
    assert any(f.code == "PHASE_MASK_GRADIENT_ALIASING" for f in mask_alias.findings)


def test_gate_quantum_cptp_trace_positivity() -> None:
    ok = invaria.check(
        "quantum.cptp_trace_positivity",
        rho=np.array([[0.7, 0.2j], [-0.2j, 0.3]], dtype=np.complex128),
    )
    assert ok.verdict == Verdict.PASS

    # Trace = 1.0 and Hermitian, yet off-diagonal coherence 0.6 > sqrt(0.5*0.5) -> lambda_min = -0.1
    neg_eig = invaria.check(
        "quantum.cptp_trace_positivity",
        rho_real=[[0.5, 0.6], [0.6, 0.5]],
    )
    assert neg_eig.verdict == Verdict.FAIL
    codes = {f.code for f in neg_eig.findings}
    assert "QUANTUM_NEGATIVE_EIGENVALUE" in codes
    assert "QUANTUM_UNPHYSICAL_PURITY" in codes


def test_gate_stats_split_leakage_constant_chunks_and_signed_zero_row_hashes() -> None:
    ok = invaria.check(
        "stats.split_leakage",
        X_train=[[0.0, 1.0], [1.0, 2.0], [2.0, 3.0], [3.0, 4.0]],
        y_train=[0.0, 1.0, 0.0, 1.0],
        X_test=[[9.0, 9.0], [8.0, 8.0]],
        chunk_size=2,
    )
    assert ok.verdict == Verdict.PASS

    # Global y_train has ptp=1.0, yet chunk 0 ([0.0, 0.0]) has ptp=0.0, plus -0.0/+0.0 leaked row
    leak_and_chunk = invaria.check(
        "stats.split_leakage",
        X_train=[[-0.0, 1.5], [1.0, 2.0], [2.0, 3.0], [3.0, 4.0]],
        y_train=[0.0, 0.0, 1.0, 1.0],
        X_test=[[0.0, 1.5], [8.0, 8.0]],
        chunk_size=2,
    )
    assert leak_and_chunk.verdict == Verdict.FAIL
    codes = {f.code for f in leak_and_chunk.findings}
    assert "CONSTANT_TARGET_CHUNK_COLLAPSE" in codes
    assert "TRAIN_TEST_ROW_LEAKAGE" in codes
    assert leak_and_chunk.metrics["exact_duplicate_test_rows"] == 1


# ---------------------------------------------------------------------------
# 3. PhysDeckTrace v1 Export, Permalink Round-Trip, Coupled CLI & Repo Hygiene
# ---------------------------------------------------------------------------


def _decode_permalink_trace(permalink: str) -> dict[str, Any]:
    assert "#trace=" in permalink
    token = permalink.split("#trace=", 1)[1]
    assert "=" not in token
    padded = token + ("=" * ((4 - len(token) % 4) % 4))
    raw = base64.urlsafe_b64decode(padded.encode("ascii"))
    parsed: dict[str, Any] = json.loads(raw.decode("utf-8"))
    return parsed


def test_physdeck_trace_and_permalink_on_gate_report_suite_report_and_coupled_cli(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    gate_rep = invaria.check("precision.float32_stagnation", base_offset=288.15)
    gate_trace_file = tmp_path / "gate_trace.json"
    gate_trace = gate_rep.to_physdeck_trace(gate_trace_file)
    assert gate_trace_file.is_file()
    assert b"\r\n" not in gate_trace_file.read_bytes()
    assert gate_trace["schema"] == "physdeck.trace.v1"
    assert gate_trace["source"] == "invaria"
    assert gate_trace["version"] == "1.1.1"
    assert gate_trace["verdict"] == "FAIL"
    assert len(gate_trace["frames"]) >= 1
    assert set(gate_trace["frames"][0].keys()) >= {"step", "label", "values", "reference", "defect"}

    gate_link = gate_rep.to_physdeck_permalink()
    assert gate_link.startswith("https://zuhalsicimkaradavut.com/physdeck/#trace=")
    assert _decode_permalink_trace(gate_link)["gateName"] == "precision.float32_stagnation"

    coupled_suite = invaria.demo("coupled")
    assert coupled_suite.verdict == Verdict.PASS
    suite_trace_file = tmp_path / "coupled_suite_trace.json"
    suite_trace = coupled_suite.to_physdeck_trace(suite_trace_file)
    assert suite_trace["schema"] == "physdeck.trace.v1"
    assert suite_trace["version"] == "1.1.1"
    assert len(suite_trace["frames"]) == len(coupled_suite.gates)
    suite_link = coupled_suite.to_physdeck_permalink()
    assert _decode_permalink_trace(suite_link)["verdict"] == "PASS"

    # Both `invaria demo --mode coupled` and positional `invaria demo coupled` work cleanly
    rc_flag = main(["demo", "--mode", "coupled", "--format", "json"])
    assert rc_flag == 0
    flag_doc = json.loads(capsys.readouterr().out)
    assert flag_doc["verdict"] == "PASS"
    assert any(g["gate_name"] == "vericore.exact_rational_sos_frechet" for g in flag_doc["gates"])

    rc_pos = main(["demo", "coupled", "--format", "physdeck"])
    assert rc_pos == 0
    pos_doc = json.loads(capsys.readouterr().out)
    assert pos_doc["schema"] == "physdeck.trace.v1"


def test_repo_wide_lf_zero_em_dash_and_zero_forbidden_repo_links() -> None:
    forbidden_links = (
        "lean4-sql-rewrite-guard",
        "dist-sciml-lab",
        "geo-med-vision",
        "spinfood",
    )
    checked_exts = {".py", ".md", ".toml", ".yml", ".yaml", ".html", ".js", ".css"}
    skip_dirs = {
        ".git",
        ".venv",
        "__pycache__",
        ".pytest_cache",
        ".mypy_cache",
        ".ruff_cache",
        "build",
        "dist",
    }

    for path in REPO_ROOT.rglob("*"):
        if not path.is_file() or path.suffix not in checked_exts:
            continue
        if any(part in skip_dirs or part.endswith(".egg-info") for part in path.parts):
            continue
        raw = path.read_bytes()
        rel = path.relative_to(REPO_ROOT).as_posix()
        assert b"\r\n" not in raw, f"CRLF line ending detected in {rel}"
        text = raw.decode("utf-8")
        assert "\u2014" not in text, f"Em-dash detected in {rel}"
        if rel != "tests/test_v110_gates_array_io_and_physdeck.py":
            low = text.lower()
            for banned in forbidden_links:
                assert banned not in low, f"Forbidden link/repo '{banned}' found in {rel}"
