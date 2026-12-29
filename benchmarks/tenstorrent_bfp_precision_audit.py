# Copyright 2026 Zuhal Karadavut
# SPDX-License-Identifier: Apache-2.0
"""Tenstorrent Tensix (Wormhole/Blackhole) BFP8_b / BFP4_b / BF16 precision audit.

Extends Invaria's cross-vendor silicon studies (NVIDIA Blackwell sm_120 and AMD Instinct
MI300X gfx942) to Tenstorrent Tensix block-floating-point formats:

- ``--backend ttnn`` runs live on Tenstorrent Wormhole/Blackhole hardware using ``ttnn``
  in 32x32 ``TILE_LAYOUT`` across ``float32``, ``bfloat16``, ``bfloat8_b``, and ``bfloat4_b``.
- ``--backend simulate`` executes a deterministic pure-NumPy 16-datum shared-exponent
  ``BFP8_b`` / ``BFP4_b`` and ``BF16`` block quantization model for CI and offline sweeps.
"""

from __future__ import annotations

import argparse
import importlib
import json
import math
import platform
import time
from pathlib import Path
from typing import Any

import numpy as np

from invaria.packs.precision.adjoint import audit_adjoint_gradient

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MI300X_ARTIFACT = (
    REPO_ROOT / "benchmarks" / "artifacts" / "mi300x_cdna3_rocm714_2026_12_29.json"
)
DEFAULT_BLACKWELL_ARTIFACT = (
    REPO_ROOT / "benchmarks" / "artifacts" / "blackwell_tf32_and_fp_matrix_2026_12_27.json"
)


def quantize_bf16(
    arr: np.ndarray[Any, np.dtype[np.float64]],
) -> np.ndarray[Any, np.dtype[np.float64]]:
    """Round float64 array to IEEE bfloat16 (round-to-nearest-even, 7 mantissa bits)."""
    f32 = np.asarray(arr, dtype=np.float32)
    u32 = f32.view(np.uint32)
    lsb = (u32 >> np.uint32(16)) & np.uint32(1)
    rounded = (u32 + np.uint32(0x7FFF) + lsb) & np.uint32(0xFFFF0000)
    return np.asarray(rounded.view(np.float32), dtype=np.float64)


def quantize_bfp_block(
    arr: np.ndarray[Any, np.dtype[np.float64]],
    *,
    mantissa_bits: int,
    block_size: int = 16,
) -> np.ndarray[Any, np.dtype[np.float64]]:
    """Quantize an array using Tenstorrent-style shared-exponent Block Floating Point.

    Tenstorrent ``BFP8_b`` (7-bit signed magnitude mantissa) and ``BFP4_b`` (3-bit mantissa)
    share a single 8-bit IEEE exponent across each 16-datum tile face row.
    """
    orig_shape = arr.shape
    flat = np.asarray(arr, dtype=np.float64).ravel()
    pad = (-flat.size) % block_size
    if pad:
        flat = np.concatenate([flat, np.zeros(pad, dtype=np.float64)])
    blocks = flat.reshape(-1, block_size)

    max_abs = np.max(np.abs(blocks), axis=1, keepdims=True)
    nonzero = max_abs > 0.0
    safe_max = np.where(nonzero, max_abs, 1.0)
    shared_exp = np.floor(np.log2(safe_max))
    scale = np.exp2(shared_exp - float(mantissa_bits - 1))
    max_int = float((1 << mantissa_bits) - 1)

    q_int = np.clip(np.rint(blocks / scale), -max_int, max_int)
    dequant = np.where(nonzero, q_int * scale, 0.0)
    out = dequant.ravel()[: arr.size].reshape(orig_shape)
    return np.asarray(out, dtype=np.float64)


def _quantize_sim(
    arr: np.ndarray[Any, np.dtype[np.float64]],
    fmt: str,
) -> np.ndarray[Any, np.dtype[np.float64]]:
    if fmt == "fp64":
        return np.asarray(arr, dtype=np.float64)
    if fmt == "fp32":
        return np.asarray(arr, dtype=np.float32).astype(np.float64)
    if fmt == "bf16":
        return quantize_bf16(arr)
    if fmt == "bfp8_b":
        return quantize_bfp_block(arr, mantissa_bits=7, block_size=16)
    if fmt == "bfp4_b":
        return quantize_bfp_block(arr, mantissa_bits=3, block_size=16)
    raise ValueError(f"Unsupported precision format: {fmt!r}")


def _burgers_adjoint_sim(
    fmt: str,
    *,
    n: int = 128,
    steps: int = 60,
    nu: float = 0.05,
    dt_step: float = 0.002,
) -> tuple[float, np.ndarray[Any, np.dtype[np.float64]]]:
    dx = (2.0 * math.pi) / float(n)
    grid = np.linspace(0.0, 2.0 * math.pi, n + 1, dtype=np.float64)[:-1]
    u = _quantize_sim(np.sin(grid) + 0.25 * np.cos(3.0 * grid), fmt)

    c_adv = -dt_step / (2.0 * dx)
    c_diff = nu * dt_step / (dx * dx)

    tape: list[np.ndarray[Any, np.dtype[np.float64]]] = []
    for _ in range(steps):
        tape.append(u.copy())
        u_r = np.roll(u, -1)
        u_l = np.roll(u, 1)
        adv = _quantize_sim(u * _quantize_sim(u_r - u_l, fmt), fmt)
        diff = _quantize_sim(_quantize_sim(u_r - _quantize_sim(2.0 * u, fmt), fmt) + u_l, fmt)
        u = _quantize_sim(
            u + _quantize_sim(c_adv * adv, fmt) + _quantize_sim(c_diff * diff, fmt), fmt
        )

    loss = float(np.mean(_quantize_sim(u * u, fmt)))
    grad = _quantize_sim((2.0 / float(n)) * u, fmt)
    for u_k in reversed(tape):
        u_r = np.roll(u_k, -1)
        u_l = np.roll(u_k, 1)
        diag = _quantize_sim(
            1.0 + _quantize_sim(c_adv * _quantize_sim(u_r - u_l, fmt), fmt) - 2.0 * c_diff,
            fmt,
        )
        from_left = np.roll(_quantize_sim(_quantize_sim(c_adv * u_k + c_diff, fmt) * grad, fmt), 1)
        from_right = np.roll(
            _quantize_sim(_quantize_sim(-c_adv * u_k + c_diff, fmt) * grad, fmt), -1
        )
        grad = _quantize_sim(
            _quantize_sim(diag * grad, fmt) + _quantize_sim(from_left + from_right, fmt),
            fmt,
        )
    return loss, grad


def _run_simulated_audit(gemm_dim: int = 256) -> dict[str, Any]:
    formats = ("fp64", "fp32", "bf16", "bfp8_b", "bfp4_b")
    studies: dict[str, Any] = {}

    # Study 1: Reduction & Tenstorrent shared-exponent outlier absorption probe
    n_red = 4096
    red_results: dict[str, Any] = {}
    for fmt in formats:
        acc = np.array([0.0], dtype=np.float64)
        one = np.array([1.0], dtype=np.float64)
        for _ in range(n_red):
            acc = _quantize_sim(acc + one, fmt)
        seq_last = float(acc[0])
        outlier_block = np.full(16, 1.0e-2, dtype=np.float64)
        outlier_block[0] = 1024.0
        q_block = _quantize_sim(outlier_block, fmt)
        small_zeroed = float(np.mean(q_block[1:] == 0.0))
        red_results[fmt] = {
            "exact": n_red,
            "sequential_sum": seq_last,
            "sequential_rel_err": abs(seq_last - n_red) / float(n_red),
            "shared_exponent_outlier_zeroed_frac": round(small_zeroed, 4),
        }
    studies["narrow_precision_reduction"] = red_results

    # Study 2: Shifted-origin 300 K thermal stencil absorption
    nx = 1024
    delta = 1.0e-4
    pert = np.linspace(-delta, delta, nx, dtype=np.float64)
    stencil_results: dict[str, Any] = {}
    for fmt in formats:
        base_raw = _quantize_sim(np.full(nx, 300.0, dtype=np.float64), fmt)
        pert_q = _quantize_sim(pert, fmt)
        updated_raw = _quantize_sim(base_raw + pert_q, fmt)
        absorbed_raw = float(np.mean(updated_raw == base_raw))
        max_err_raw = float(np.max(np.abs((updated_raw - 300.0) - pert)))

        updated_ctr = _quantize_sim(np.zeros(nx, dtype=np.float64) + pert_q, fmt)
        absorbed_ctr = float(np.mean((updated_ctr == 0.0) & (pert != 0.0)))
        stencil_results[fmt] = {
            "raw_300K_absorbed_fraction": round(absorbed_raw, 4),
            "raw_300K_max_abs_err": max_err_raw,
            "centered_0K_absorbed_fraction": round(absorbed_ctr, 4),
        }
    studies["shifted_origin_stencil_300K"] = stencil_results

    # Study 3: 1D viscous Burgers PDE reverse-mode adjoint gradient audit
    l_ref, g_ref = _burgers_adjoint_sim("fp64")
    burgers_results: dict[str, Any] = {"fp64_loss": l_ref}
    for fmt in formats[1:]:
        lv, gv = _burgers_adjoint_sim(fmt)
        rep = audit_adjoint_gradient(gv, g_ref)
        burgers_results[fmt] = {
            "loss": lv,
            "loss_rel_err": abs(lv - l_ref) / max(abs(l_ref), 1.0e-12),
            "verdict": rep.verdict.value,
            "adjoint_sign_flip_pct": round(float(rep.metrics["sign_flip_frac"]) * 100.0, 2),
            "grad_rel_l2_err": rep.metrics["rel_l2_err"],
            "grad_cosine_sim": rep.metrics["cosine_similarity"],
        }
    studies["burgers_pde_adjoint"] = burgers_results

    # Study 4: Tiled GEMM relative Frobenius error vs fp64
    rng = np.random.default_rng(42)
    a64 = rng.standard_normal((gemm_dim, gemm_dim), dtype=np.float64) / math.sqrt(float(gemm_dim))
    b64 = rng.standard_normal((gemm_dim, gemm_dim), dtype=np.float64) / math.sqrt(float(gemm_dim))
    c_ref = a64 @ b64
    ref_norm = float(np.linalg.norm(c_ref))
    gemm_results: dict[str, Any] = {}
    for fmt in formats[1:]:
        aq = _quantize_sim(a64, fmt)
        bq = _quantize_sim(b64, fmt)
        t0 = time.perf_counter()
        cq = _quantize_sim(aq @ bq, fmt)
        elapsed_ms = (time.perf_counter() - t0) * 1.0e3
        rel_err = float(np.linalg.norm(cq - c_ref) / ref_norm)
        max_abs = float(np.max(np.abs(cq - c_ref)))
        gemm_results[fmt] = {
            "dim": gemm_dim,
            "ms": round(elapsed_ms, 3),
            "rel_fro_err_vs_fp64": rel_err,
            "max_abs_err_vs_fp64": max_abs,
        }
    studies["gemm_tiled_bfp"] = gemm_results

    # Study 5: 2D D2Q9 LBM initial mass quantization bias (64x64 grid, 10 steps)
    height, width = 64, 64
    c_x = (0, 1, 0, -1, 0, 1, -1, -1, 1)
    c_y = (0, 0, 1, 0, -1, 1, 1, -1, -1)
    w_q = np.array(
        [4 / 9, 1 / 9, 1 / 9, 1 / 9, 1 / 9, 1 / 36, 1 / 36, 1 / 36, 1 / 36],
        dtype=np.float64,
    )
    lbm_results: dict[str, Any] = {}
    exact_mass = float(height * width)
    for fmt in ("fp32", "bf16", "bfp8_b"):
        w = _quantize_sim(w_q, fmt).reshape(9, 1, 1)
        f = np.broadcast_to(w, (9, height, width)).copy()
        f[1] = _quantize_sim(f[1] + 1.0e-3, fmt)
        f[3] = _quantize_sim(f[3] - 1.0e-3, fmt)
        mass0 = float(np.sum(f))
        omega = 1.2
        steps = 10
        for _ in range(steps):
            rho = np.sum(f, axis=0, keepdims=True)
            ux = ((f[1] - f[3] + f[5] - f[6] - f[7] + f[8]) / rho[0])[None, :, :]
            uy = ((f[2] - f[4] + f[5] + f[6] - f[7] - f[8]) / rho[0])[None, :, :]
            usq = ux * ux + uy * uy
            feq = np.empty_like(f)
            for q in range(9):
                cu = c_x[q] * ux + c_y[q] * uy
                feq[q] = (w[q] * rho * (1.0 + 3.0 * cu + 4.5 * cu * cu - 1.5 * usq))[0]
            f = _quantize_sim(f - omega * (f - feq), fmt)
            for q in range(1, 9):
                f[q] = np.roll(f[q], shift=(c_y[q], c_x[q]), axis=(0, 1))
        mass1 = float(np.sum(f))
        lbm_results[fmt] = {
            "grid": f"{height}x{width}",
            "steps": steps,
            "exact_mass": exact_mass,
            "mass_initial": mass0,
            "mass_final": mass1,
            "initial_mass_bias_rel": abs(mass0 - exact_mass) / exact_mass,
            "mass_rel_drift": abs(mass1 - mass0) / max(abs(mass0), 1.0e-12),
        }
    studies["lbm_d2q9_conservation"] = lbm_results

    return {
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "host": platform.node(),
        "backend": "simulate",
        "device_name": "Tenstorrent Tensix BFP8_b/BFP4_b Software Model (16-datum shared exponent)",
        "studies": studies,
    }


def _run_ttnn_hardware_audit(gemm_dim: int = 1024) -> dict[str, Any]:
    """Execute native ``ttnn`` hardware precision checks on Tenstorrent Wormhole/Blackhole."""
    ttnn: Any = importlib.import_module("ttnn")
    torch: Any = importlib.import_module("torch")

    if gemm_dim % 32 != 0:
        raise ValueError(f"Tenstorrent TILE_LAYOUT requires gemm_dim % 32 == 0, got {gemm_dim}.")

    device = ttnn.open_device(device_id=0)
    try:
        arch_name = str(device.arch()) if hasattr(device, "arch") else "tenstorrent-tensix"
        dtype_map: list[tuple[str, Any]] = [
            ("fp32", ttnn.float32),
            ("bf16", ttnn.bfloat16),
            ("bfp8_b", ttnn.bfloat8_b),
            ("bfp4_b", ttnn.bfloat4_b),
        ]

        studies: dict[str, Any] = {}

        # Study 1: Shared-exponent tile outlier absorption on real Tensix SRAM/DRAM roundtrip
        outlier_host = torch.full((32, 32), 1.0e-2, dtype=torch.float32)
        outlier_host[:, 0] = 1024.0
        red_results: dict[str, Any] = {}
        for name, tt_dt in dtype_map:
            t_dev = ttnn.from_torch(
                outlier_host,
                dtype=tt_dt,
                layout=ttnn.TILE_LAYOUT,
                device=device,
            )
            t_back = ttnn.to_torch(t_dev).to(torch.float64)
            small_zeroed = float((t_back[:, 1:16] == 0.0).float().mean().item())
            max_err = float((t_back - outlier_host.double()).abs().max().item())
            red_results[name] = {
                "shared_exponent_outlier_zeroed_frac": round(small_zeroed, 4),
                "tile_roundtrip_max_abs_err": max_err,
            }
        studies["narrow_precision_reduction"] = red_results

        # Study 2: Shifted-origin 300 K thermal stencil absorption on Tensix add
        delta = 1.0e-4
        pert_1d = torch.linspace(-delta, delta, 1024, dtype=torch.float32).reshape(32, 32)
        base_raw_host = torch.full((32, 32), 300.0, dtype=torch.float32)
        base_ctr_host = torch.zeros((32, 32), dtype=torch.float32)
        stencil_results: dict[str, Any] = {}
        for name, tt_dt in dtype_map:
            raw_a = ttnn.from_torch(
                base_raw_host, dtype=tt_dt, layout=ttnn.TILE_LAYOUT, device=device
            )
            raw_p = ttnn.from_torch(pert_1d, dtype=tt_dt, layout=ttnn.TILE_LAYOUT, device=device)
            raw_out = ttnn.to_torch(ttnn.add(raw_a, raw_p)).to(torch.float64)
            raw_base_back = ttnn.to_torch(raw_a).to(torch.float64)
            absorbed_raw = float((raw_out == raw_base_back).float().mean().item())
            max_err_raw = float(((raw_out - 300.0) - pert_1d.double()).abs().max().item())

            ctr_a = ttnn.from_torch(
                base_ctr_host, dtype=tt_dt, layout=ttnn.TILE_LAYOUT, device=device
            )
            ctr_out = ttnn.to_torch(ttnn.add(ctr_a, raw_p)).to(torch.float64)
            absorbed_ctr = float(
                ((ctr_out == 0.0) & (pert_1d.double() != 0.0)).float().mean().item()
            )
            stencil_results[name] = {
                "raw_300K_absorbed_fraction": round(absorbed_raw, 4),
                "raw_300K_max_abs_err": max_err_raw,
                "centered_0K_absorbed_fraction": round(absorbed_ctr, 4),
            }
        studies["shifted_origin_stencil_300K"] = stencil_results

        # Study 3: Native Tensix tile matmul precision & throughput vs fp64
        torch.manual_seed(42)
        a64 = torch.randn((gemm_dim, gemm_dim), dtype=torch.float64) / math.sqrt(float(gemm_dim))
        b64 = torch.randn((gemm_dim, gemm_dim), dtype=torch.float64) / math.sqrt(float(gemm_dim))
        c_ref = a64 @ b64
        ref_norm = float(torch.linalg.norm(c_ref).item())

        gemm_results: dict[str, Any] = {}
        for name, tt_dt in dtype_map:
            ta = ttnn.from_torch(a64.float(), dtype=tt_dt, layout=ttnn.TILE_LAYOUT, device=device)
            tb = ttnn.from_torch(b64.float(), dtype=tt_dt, layout=ttnn.TILE_LAYOUT, device=device)
            tc = ttnn.matmul(ta, tb)
            ttnn.synchronize_device(device)
            iters = 10
            t0 = time.perf_counter()
            for _ in range(iters):
                tc = ttnn.matmul(ta, tb)
            ttnn.synchronize_device(device)
            dt_s = (time.perf_counter() - t0) / float(iters)
            c_back = ttnn.to_torch(tc).to(torch.float64)
            tflops = (2.0 * gemm_dim * gemm_dim * gemm_dim) / dt_s / 1.0e12
            rel_err = float((torch.linalg.norm(c_back - c_ref) / ref_norm).item())
            max_abs = float((c_back - c_ref).abs().max().item())
            gemm_results[name] = {
                "dim": gemm_dim,
                "ms": round(dt_s * 1.0e3, 3),
                "tflops": round(tflops, 2),
                "rel_fro_err_vs_fp64": rel_err,
                "max_abs_err_vs_fp64": max_abs,
            }
        studies["gemm_tiled_bfp"] = gemm_results

        return {
            "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "host": platform.node(),
            "backend": "ttnn",
            "ttnn_version": str(getattr(ttnn, "__version__", "unknown")),
            "device_name": arch_name,
            "studies": studies,
        }
    finally:
        ttnn.close_device(device)


def attach_cross_vendor_summary(report: dict[str, Any]) -> dict[str, Any]:
    """Compare Tenstorrent BFP results with committed AMD MI300X and NVIDIA Blackwell artifacts."""
    comparison: dict[str, Any] = {
        "tenstorrent": {
            "backend": report.get("backend"),
            "device": report.get("device_name"),
            "bf16_gemm_rel_fro_err": report["studies"]["gemm_tiled_bfp"]["bf16"][
                "rel_fro_err_vs_fp64"
            ],
            "bfp8_b_gemm_rel_fro_err": report["studies"]["gemm_tiled_bfp"]["bfp8_b"][
                "rel_fro_err_vs_fp64"
            ],
            "bfp4_b_gemm_rel_fro_err": report["studies"]["gemm_tiled_bfp"]["bfp4_b"][
                "rel_fro_err_vs_fp64"
            ],
            "bfp8_b_300K_absorbed_frac": report["studies"]["shifted_origin_stencil_300K"]["bfp8_b"][
                "raw_300K_absorbed_fraction"
            ],
        }
    }

    if DEFAULT_MI300X_ARTIFACT.is_file():
        mi = json.loads(DEFAULT_MI300X_ARTIFACT.read_text(encoding="utf-8"))
        comparison["amd_mi300x_gfx942"] = {
            "device": mi.get("device_name"),
            "bf16_gemm_rel_fro_err": mi["studies"]["gemm_2048_mfma"]["bf16"]["rel_fro_err_vs_fp64"],
            "fp8_e4m3fnuz_gemm_rel_fro_err": mi["studies"]["gemm_2048_mfma"][
                "fp8_e4m3fnuz_scaled_mm"
            ]["rel_fro_err_vs_fp64"],
            "bf16_300K_absorbed_frac": mi["studies"]["shifted_origin_stencil_300K"]["bf16"][
                "raw_300K_absorbed_fraction"
            ],
        }

    if DEFAULT_BLACKWELL_ARTIFACT.is_file():
        bw = json.loads(DEFAULT_BLACKWELL_ARTIFACT.read_text(encoding="utf-8"))
        comparison["nvidia_blackwell_sm120"] = {
            "artifact": DEFAULT_BLACKWELL_ARTIFACT.name,
            "keys": sorted(bw.keys())[:8],
        }

    enriched = dict(report)
    enriched["cross_vendor_comparison"] = comparison
    return enriched


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run the Tenstorrent Tensix BFP8_b / BFP4_b / BF16 precision audit."
    )
    parser.add_argument(
        "--backend",
        choices=("ttnn", "simulate"),
        default="simulate",
        help="'ttnn' for live Tenstorrent hardware or 'simulate' for deterministic NumPy BFP.",
    )
    parser.add_argument(
        "--gemm-dim",
        type=int,
        default=256,
        help="Square GEMM matrix size (must be a multiple of 32 for ttnn TILE_LAYOUT).",
    )
    parser.add_argument(
        "--compare-artifacts",
        action="store_true",
        help="Attach cross-vendor summary against committed MI300X and Blackwell JSON artifacts.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional destination path for the JSON report.",
    )
    args = parser.parse_args(argv)

    report = (
        _run_ttnn_hardware_audit(gemm_dim=int(args.gemm_dim))
        if args.backend == "ttnn"
        else _run_simulated_audit(gemm_dim=int(args.gemm_dim))
    )
    if args.compare_artifacts:
        report = attach_cross_vendor_summary(report)

    payload = json.dumps(report, indent=2) + "\n"
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(payload, encoding="utf-8", newline="\n")
    print(payload, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
