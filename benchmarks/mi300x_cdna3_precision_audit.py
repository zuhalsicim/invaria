# Copyright 2026 Zuhal Karadavut
# SPDX-License-Identifier: Apache-2.0
"""Lightweight (<256 MB VRAM) AMD Instinct MI300X (gfx942, ROCm) numerical precision audit.

Measures five Invaria-aligned precision and conservation invariants on ROCm/CUDA PyTorch:
1. Narrow-precision reduction and prefix-scan drift (fp16 @ 2048, bf16 @ 256).
2. Shifted-origin 300 K thermal stencil absorption cliff vs. centered 0 K updates.
3. 1D viscous Burgers PDE reverse-mode adjoint degradation vs. scalar loss error.
4. Matrix-core GEMM throughput and relative Frobenius error vs. fp64 (incl. CDNA3 FNUZ FP8).
5. 2D D2Q9 Lattice-Boltzmann throughput and initial-mass quantization bias.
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


def _run_audit(min_free_gb: float = 20.0) -> dict[str, Any]:
    torch: Any = importlib.import_module("torch")
    if not torch.cuda.is_available():
        raise RuntimeError("No ROCm/CUDA GPU detected.")

    free_b, total_b = torch.cuda.mem_get_info(0)
    free_gb = float(free_b) / 1e9
    total_gb = float(total_b) / 1e9
    if free_gb < min_free_gb:
        raise RuntimeError(
            f"Aborting to protect active workload: only {free_gb:.1f} GB VRAM free "
            f"(required >= {min_free_gb:.1f} GB)."
        )

    props = torch.cuda.get_device_properties(0)
    studies: dict[str, Any] = {}
    report: dict[str, Any] = {
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "host": platform.node(),
        "torch_version": str(torch.__version__),
        "hip_version": getattr(torch.version, "hip", None),
        "device_name": str(props.name),
        "gcn_arch_name": getattr(props, "gcnArchName", None),
        "multi_processor_count": int(props.multi_processor_count),
        "total_vram_gb": round(total_gb, 2),
        "free_vram_gb_before": round(free_gb, 2),
        "studies": studies,
    }

    device = torch.device("cuda:0")
    dtypes: list[tuple[str, Any]] = [
        ("fp64", torch.float64),
        ("fp32", torch.float32),
        ("fp16", torch.float16),
        ("bf16", torch.bfloat16),
    ]

    # Study 1: Narrow-precision reduction and prefix-scan stall (N = 4096 ones)
    n_red = 4096
    red_results: dict[str, Any] = {}
    for name, dt in dtypes:
        x = torch.ones(n_red, dtype=dt, device=device)
        tree_sum = float(x.sum().item())
        cs = torch.cumsum(x, dim=0)
        seq_last = float(cs[-1].item())
        red_results[name] = {
            "exact": n_red,
            "gpu_torch_sum": tree_sum,
            "gpu_torch_cumsum_last": seq_last,
            "sum_rel_err": abs(tree_sum - n_red) / n_red,
            "cumsum_rel_err": abs(seq_last - n_red) / n_red,
        }

    bf16_256 = float(
        (
            torch.tensor(256.0, dtype=torch.bfloat16, device=device)
            + torch.tensor(1.0, dtype=torch.bfloat16, device=device)
        ).item()
    )
    fp16_2048 = float(
        (
            torch.tensor(2048.0, dtype=torch.float16, device=device)
            + torch.tensor(1.0, dtype=torch.float16, device=device)
        ).item()
    )
    red_results["scalar_stall_probes"] = {
        "bf16_256_plus_1": bf16_256,
        "bf16_stalled": bf16_256 == 256.0,
        "fp16_2048_plus_1": fp16_2048,
        "fp16_stalled": fp16_2048 == 2048.0,
    }
    studies["narrow_precision_reduction"] = red_results

    # Study 2: Shifted-origin thermal stencil absorption (T_base = 300 K vs. centered 0 K)
    nx = 1024
    delta = 1e-4
    stencil_results: dict[str, Any] = {}
    for name, dt in dtypes:
        base_raw = torch.full((nx,), 300.0, dtype=dt, device=device)
        pert = torch.linspace(-delta, delta, nx, dtype=dt, device=device)
        updated_raw = base_raw + pert
        absorbed_frac_raw = float((updated_raw == base_raw).float().mean().item())
        max_err_raw = float(((updated_raw.double() - 300.0) - pert.double()).abs().max().item())

        base_ctr = torch.zeros((nx,), dtype=dt, device=device)
        updated_ctr = base_ctr + pert
        absorbed_frac_ctr = float(((updated_ctr == base_ctr) & (pert != 0)).float().mean().item())
        stencil_results[name] = {
            "raw_300K_absorbed_fraction": round(absorbed_frac_raw, 4),
            "raw_300K_max_abs_err": max_err_raw,
            "centered_0K_absorbed_fraction": round(absorbed_frac_ctr, 4),
        }
    studies["shifted_origin_stencil_300K"] = stencil_results

    # Study 3: 1D viscous Burgers PDE reverse-mode adjoint gradient audit
    def burgers_grad(
        dt: Any,
        n: int = 256,
        steps: int = 60,
        nu: float = 0.05,
        dt_step: float = 0.002,
    ) -> tuple[Any, float]:
        dx = (2.0 * math.pi) / n
        grid = torch.linspace(0.0, 2.0 * math.pi, n + 1, dtype=torch.float64, device=device)[:-1]
        u0 = (torch.sin(grid) + 0.25 * torch.cos(3.0 * grid)).to(dt).detach().requires_grad_(True)
        u = u0
        for _ in range(steps):
            u_r = torch.roll(u, -1)
            u_l = torch.roll(u, 1)
            adv = u * (u_r - u_l) / (2.0 * dx)
            diff = nu * (u_r - 2.0 * u + u_l) / (dx * dx)
            u = u + dt_step * (-adv + diff)
        loss = (u * u).mean()
        loss.backward()
        return u0.grad.detach().double(), float(loss.item())

    g_ref, l_ref = burgers_grad(torch.float64)
    burgers_results: dict[str, Any] = {"fp64_loss": l_ref}
    for name, dt in dtypes[1:]:
        g, lv = burgers_grad(dt)
        finite = torch.isfinite(g)
        nonzero = g_ref.abs() > 1e-6
        mask = finite & nonzero
        sign_flip = (
            float((torch.sign(g[mask]) != torch.sign(g_ref[mask])).float().mean().item())
            if bool(mask.any().item())
            else 1.0
        )
        rel_l2 = (
            float(
                (
                    torch.linalg.norm(g[finite] - g_ref[finite]) / torch.linalg.norm(g_ref[finite])
                ).item()
            )
            if bool(finite.any().item())
            else float("inf")
        )
        cos_sim = (
            float(
                torch.nn.functional.cosine_similarity(
                    g[finite].unsqueeze(0), g_ref[finite].unsqueeze(0)
                ).item()
            )
            if bool(finite.any().item())
            else float("nan")
        )
        burgers_results[name] = {
            "loss": lv,
            "loss_rel_err": abs(lv - l_ref) / max(abs(l_ref), 1e-12),
            "all_finite": bool(finite.all().item()),
            "adjoint_sign_flip_pct": round(sign_flip * 100.0, 2),
            "grad_rel_l2_err": round(rel_l2, 6),
            "grad_cosine_sim": round(cos_sim, 6),
        }
    studies["burgers_pde_adjoint"] = burgers_results

    # Study 4: Matrix-core GEMM precision & throughput (M = N = K = 2048)
    dim = 2048
    torch.manual_seed(42)
    a64 = torch.randn((dim, dim), dtype=torch.float64, device=device) / (dim**0.5)
    b64 = torch.randn((dim, dim), dtype=torch.float64, device=device) / (dim**0.5)
    c_ref = a64 @ b64
    ref_norm = float(torch.linalg.norm(c_ref).item())

    gemm_results: dict[str, Any] = {}
    for name, dt in dtypes[1:]:
        a = a64.to(dt)
        b = b64.to(dt)
        c = a @ b
        for _ in range(2):
            c = a @ b
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        iters = 20
        for _ in range(iters):
            c = a @ b
        torch.cuda.synchronize()
        dt_s = (time.perf_counter() - t0) / iters
        tflops = (2.0 * dim * dim * dim) / dt_s / 1e12
        rel_err = float((torch.linalg.norm(c.double() - c_ref) / ref_norm).item())
        max_abs = float((c.double() - c_ref).abs().max().item())
        gemm_results[name] = {
            "ms": round(dt_s * 1e3, 3),
            "tflops": round(tflops, 2),
            "rel_fro_err_vs_fp64": rel_err,
            "max_abs_err_vs_fp64": max_abs,
        }

    fp8_dt = getattr(torch, "float8_e4m3fnuz", None)
    if fp8_dt is not None:
        try:
            a8 = a64.float().to(fp8_dt)
            b8 = b64.float().to(fp8_dt)
            scale_a = torch.tensor(1.0, dtype=torch.float32, device=device)
            scale_b = torch.tensor(1.0, dtype=torch.float32, device=device)
            c8 = torch._scaled_mm(
                a8,
                b8.t().contiguous().t(),
                scale_a=scale_a,
                scale_b=scale_b,
                out_dtype=torch.bfloat16,
            )
            if isinstance(c8, tuple):
                c8 = c8[0]
            rel_err = float((torch.linalg.norm(c8.double() - c_ref) / ref_norm).item())
            gemm_results["fp8_e4m3fnuz_scaled_mm"] = {
                "rel_fro_err_vs_fp64": rel_err,
                "max_abs_err_vs_fp64": float((c8.double() - c_ref).abs().max().item()),
            }
        except Exception as exc:  # pragma: no cover - hardware-dependent FP8 path
            gemm_results["fp8_e4m3fnuz_note"] = str(exc)[:180]
    studies["gemm_2048_mfma"] = gemm_results

    # Study 5: 2D D2Q9 LBM mass conservation & throughput (512 x 512, 50 steps)
    height, width = 512, 512
    c_x = [0, 1, 0, -1, 0, 1, -1, -1, 1]
    c_y = [0, 0, 1, 0, -1, 1, 1, -1, -1]
    w_q = torch.tensor(
        [4 / 9, 1 / 9, 1 / 9, 1 / 9, 1 / 9, 1 / 36, 1 / 36, 1 / 36, 1 / 36],
        device=device,
    )
    lbm_results: dict[str, Any] = {}
    for name, dt in [("fp32", torch.float32), ("bf16", torch.bfloat16)]:
        w = w_q.to(dt).view(9, 1, 1)
        f = w.expand(9, height, width).clone()
        f[1] += 1e-3
        f[3] -= 1e-3
        mass0 = float(f.double().sum().item())
        omega = torch.tensor(1.2, dtype=dt, device=device)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        steps = 50
        for _ in range(steps):
            rho = f.sum(dim=0, keepdim=True)
            ux = ((f[1] - f[3] + f[5] - f[6] - f[7] + f[8]) / rho.squeeze(0)).unsqueeze(0)
            uy = ((f[2] - f[4] + f[5] + f[6] - f[7] - f[8]) / rho.squeeze(0)).unsqueeze(0)
            usq = ux * ux + uy * uy
            feq = torch.empty_like(f)
            for q in range(9):
                cu = c_x[q] * ux + c_y[q] * uy
                feq[q] = (w[q] * rho * (1.0 + 3.0 * cu + 4.5 * cu * cu - 1.5 * usq)).squeeze(0)
            f = f - omega * (f - feq)
            for q in range(1, 9):
                f[q] = torch.roll(f[q], shifts=(c_y[q], c_x[q]), dims=(0, 1))
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - t0
        mass1 = float(f.double().sum().item())
        mlups = (height * width * steps) / elapsed / 1e6
        lbm_results[name] = {
            "grid": f"{height}x{width}",
            "steps": steps,
            "mlups_eager_pytorch": round(mlups, 2),
            "mass_initial": mass0,
            "mass_final": mass1,
            "mass_rel_drift": abs(mass1 - mass0) / mass0,
        }
    studies["lbm_d2q9_conservation"] = lbm_results

    free_after, _ = torch.cuda.mem_get_info(0)
    report["free_vram_gb_after"] = round(float(free_after) / 1e9, 2)
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run the lightweight AMD MI300X (CDNA3 / ROCm) precision audit."
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("mi300x_cdna3_precision_audit.json"),
        help="Destination path for JSON measurements.",
    )
    parser.add_argument(
        "--min-free-gb",
        type=float,
        default=20.0,
        help="Minimum free GPU VRAM (GB) required before running.",
    )
    args = parser.parse_args(argv)
    report = _run_audit(min_free_gb=float(args.min_free_gb))
    payload = json.dumps(report, indent=2) + "\n"
    args.output.write_text(payload, encoding="utf-8", newline="\n")
    print(payload, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
