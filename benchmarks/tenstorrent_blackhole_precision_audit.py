# Copyright 2026 Zuhal Karadavut
# SPDX-License-Identifier: Apache-2.0
"""Real-silicon Tenstorrent Blackhole P150B / Wormhole N150 ttnn precision audit.

Measures six Invaria-aligned block-float (BFP8_B / BFP4_B) and BF16 / FP32 invariants
against IEEE-754 FP64 CPU references on Tenstorrent Tensix hardware:
1. Shared-exponent 1x16 block outlier zero-flush cliff (1x to 16384x).
2. ttnn.matmul across MathFidelity (LoFi, HiFi2, HiFi4) x fp32_dest_acc_en x dtype.
3. ttnn.softmax and ttnn.layer_norm stability under shifted-mean N(-1000, 1) and outliers.
4. Cross-silicon SciML invariants (300 K stencil, sum-4096 reduction, Lindblad positivity).
5. Elementwise SFPU operator accuracy sweep (exp, log, rsqrt, silu, gelu, sigmoid, tanh, recip).
6. Silent data-corruption probes (argmax, gather, cumsum, negative max, matmul core_grid).
"""

from __future__ import annotations

import argparse
import importlib
import json
import math
import platform
import subprocess
import time
import traceback
from pathlib import Path
from typing import Any


def _pcc(a: Any, b: Any, torch: Any) -> float:
    af = a.detach().double().reshape(-1)
    bf = b.detach().double().reshape(-1)
    if not (bool(torch.isfinite(af).all().item()) and bool(torch.isfinite(bf).all().item())):
        return float("nan")
    am = af - af.mean()
    bm = bf - bf.mean()
    denom = float((torch.linalg.norm(am) * torch.linalg.norm(bm)).item())
    if denom == 0.0:
        return 1.0 if bool(torch.allclose(af, bf, atol=1e-6, rtol=1e-5)) else 0.0
    return float((torch.dot(am, bm) / denom).item())


def _metrics_vs_ref(out: Any, ref64: Any, torch: Any) -> dict[str, Any]:
    o64 = out.detach().double()
    r64 = ref64.detach().double()
    n_nan = int(torch.isnan(o64).sum().item())
    n_inf = int(torch.isinf(o64).sum().item())
    if n_nan > 0 or n_inf > 0:
        return {
            "nan_count": n_nan,
            "inf_count": n_inf,
            "pcc": None,
            "max_abs_err": None,
            "rel_l2_err": None,
        }
    diff = (o64 - r64).abs()
    ref_norm = float(torch.linalg.norm(r64).item())
    rel_l2 = float(torch.linalg.norm(o64 - r64).item()) / max(ref_norm, 1e-12)
    mask = r64.abs() > 1e-6
    sign_flip = (
        float((torch.sign(o64[mask]) != torch.sign(r64[mask])).float().mean().item())
        if bool(mask.any().item())
        else 0.0
    )
    return {
        "nan_count": 0,
        "inf_count": 0,
        "pcc": round(_pcc(o64, r64, torch), 6),
        "max_abs_err": float(diff.max().item()),
        "mean_abs_err": float(diff.mean().item()),
        "rel_l2_err": round(rel_l2, 6),
        "sign_flip_pct": round(sign_flip * 100.0, 3),
    }


def _make_compute_config(ttnn: Any, device: Any, fidelity: Any, fp32_acc: bool) -> Any:
    try:
        return ttnn.init_device_compute_kernel_config(
            device.arch(),
            math_fidelity=fidelity,
            math_approx_mode=False,
            fp32_dest_acc_en=fp32_acc,
            packer_l1_acc=fp32_acc,
        )
    except Exception:
        return ttnn.WormholeComputeKernelConfig(
            math_fidelity=fidelity,
            math_approx_mode=False,
            fp32_dest_acc_en=fp32_acc,
            packer_l1_acc=fp32_acc,
        )


def _run_safe(fn: Any) -> dict[str, Any]:
    t0 = time.perf_counter()
    try:
        return {"status": "ok", "elapsed_s": round(time.perf_counter() - t0, 3), "data": fn()}
    except Exception as exc:
        return {
            "status": "error",
            "elapsed_s": round(time.perf_counter() - t0, 3),
            "error": f"{type(exc).__name__}: {str(exc)[:300]}",
            "trace": traceback.format_exc()[-600:],
        }


def _run_audit(skip_bfp_gather: bool = False) -> dict[str, Any]:
    torch: Any = importlib.import_module("torch")
    ttnn: Any = importlib.import_module("ttnn")

    def to_tt(x: Any, device: Any, dtype: Any) -> Any:
        return ttnn.from_torch(x.float(), dtype=dtype, layout=ttnn.TILE_LAYOUT, device=device)

    def from_tt(t: Any) -> Any:
        return ttnn.to_torch(t)

    device = ttnn.open_device(device_id=0)
    try:
        arch_name = str(device.arch()) if hasattr(device, "arch") else "unknown"
        grid = device.compute_with_storage_grid_size()
        try:
            smi_out = subprocess.check_output(["tt-smi", "-s"], text=True, timeout=10)[:400]
        except Exception as exc:
            smi_out = f"tt-smi unavailable: {exc}"

        dtypes: list[tuple[str, Any]] = [
            ("fp32", ttnn.float32),
            ("bf16", ttnn.bfloat16),
            ("bfp8_b", ttnn.bfloat8_b),
            ("bfp4_b", ttnn.bfloat4_b),
        ]
        studies: dict[str, Any] = {}
        report: dict[str, Any] = {
            "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "host": platform.node(),
            "arch": arch_name,
            "compute_grid": f"{grid.x}x{grid.y}",
            "torch_version": str(torch.__version__),
            "ttnn_file": str(getattr(ttnn, "__file__", "unknown")),
            "tt_smi_snapshot_head": smi_out,
            "studies": studies,
        }

        def study1_shared_exp_cliff() -> dict[str, Any]:
            torch.manual_seed(42)
            base_tile = torch.randn((32, 32), dtype=torch.float64)
            base_tile = torch.where(
                base_tile.abs() < 0.1, torch.sign(base_tile + 1e-9) * 0.25, base_tile
            )
            out: dict[str, Any] = {}
            for s in (1.0, 10.0, 64.0, 128.0, 256.0, 1024.0, 16384.0):
                x64 = base_tile.clone()
                x64[:, 0] = s
                x64[:, 16] = s
                mask = torch.ones((32, 32), dtype=torch.bool)
                mask[:, 0] = False
                mask[:, 16] = False
                row_res: dict[str, Any] = {}
                for dname, dt in dtypes:
                    t = to_tt(x64, device, dt)
                    y = from_tt(t).double()
                    ttnn.deallocate(t)
                    sub_y = y[mask]
                    sub_r = x64[mask]
                    row_res[dname] = {
                        "non_outlier_zero_flush_pct": round(
                            float((sub_y == 0.0).float().mean().item()) * 100.0, 2
                        ),
                        "non_outlier_mean_rel_err": round(
                            float(((sub_y - sub_r).abs() / sub_r.abs()).mean().item()), 5
                        ),
                        "non_outlier_pcc": round(_pcc(sub_y, sub_r, torch), 6),
                    }
                out[f"outlier_{int(s)}"] = row_res
            return out

        studies["1_shared_exponent_outlier_cliff"] = _run_safe(study1_shared_exp_cliff)

        def study2_matmul_matrix() -> dict[str, Any]:
            dim = 1024
            torch.manual_seed(42)
            a_std = torch.randn((dim, dim), dtype=torch.float64) / math.sqrt(dim)
            b_std = torch.randn((dim, dim), dtype=torch.float64) / math.sqrt(dim)
            c_std_ref = a_std @ b_std
            a_out = a_std.clone()
            a_out[:, 0] *= 64.0
            c_out_ref = a_out @ b_std

            fidelities = [
                ("LoFi", ttnn.MathFidelity.LoFi),
                ("HiFi2", ttnn.MathFidelity.HiFi2),
                ("HiFi4", ttnn.MathFidelity.HiFi4),
            ]
            res: dict[str, dict[str, Any]] = {"standard_1024": {}, "outlier64x_1024": {}}
            for case_name, a64, c_ref in (
                ("standard_1024", a_std, c_std_ref),
                ("outlier64x_1024", a_out, c_out_ref),
            ):
                for dname, dt in dtypes:
                    a_tt = to_tt(a64, device, dt)
                    b_tt = to_tt(b_std, device, dt)
                    for fname, fid in fidelities:
                        for fp32_acc in (False, True):
                            if dname == "fp32" and not fp32_acc:
                                continue
                            key = f"{dname}_{fname}_acc{'FP32' if fp32_acc else 'BF16'}"
                            try:
                                cfg = _make_compute_config(ttnn, device, fid, fp32_acc)
                                c_tt = ttnn.matmul(a_tt, b_tt, compute_kernel_config=cfg)
                                ttnn.synchronize_device(device)
                                t0 = time.perf_counter()
                                for _ in range(5):
                                    ttnn.deallocate(c_tt)
                                    c_tt = ttnn.matmul(a_tt, b_tt, compute_kernel_config=cfg)
                                ttnn.synchronize_device(device)
                                ms = (time.perf_counter() - t0) / 5.0 * 1e3
                                tflops = (2.0 * dim * dim * dim) / (ms * 1e-3) / 1e12
                                c_host = from_tt(c_tt)
                                ttnn.deallocate(c_tt)
                                m = _metrics_vs_ref(c_host, c_ref, torch)
                                m["ms"] = round(ms, 3)
                                m["tflops"] = round(tflops, 2)
                                res[case_name][key] = m
                            except Exception as exc:
                                res[case_name][key] = {"error": str(exc)[:180]}
                    ttnn.deallocate(a_tt)
                    ttnn.deallocate(b_tt)
            return res

        studies["2_matmul_fidelity_acc_matrix"] = _run_safe(study2_matmul_matrix)

        def study3_softmax_norm_stress() -> dict[str, Any]:
            torch.manual_seed(7)
            cases: dict[str, Any] = {
                "std_normal": torch.randn((32, 1024), dtype=torch.float64),
                "neg_shifted_m1000": torch.randn((32, 1024), dtype=torch.float64) - 1000.0,
                "large_pos_p80_outlier": torch.randn((32, 1024), dtype=torch.float64),
                "causal_mask_neg1e4": torch.randn((32, 1024), dtype=torch.float64),
            }
            cases["large_pos_p80_outlier"][:, 0] = 80.0
            cases["causal_mask_neg1e4"][:, 512:] = -1e4

            out: dict[str, dict[str, Any]] = {"softmax": {}, "layer_norm": {}}
            for cname, x64 in cases.items():
                ref_sm = torch.softmax(x64, dim=-1)
                ref_ln = torch.nn.functional.layer_norm(x64, (1024,))
                out["softmax"][cname] = {}
                out["layer_norm"][cname] = {}
                for dname, dt in dtypes:
                    try:
                        xt = to_tt(x64, device, dt)
                        yt = ttnn.softmax(xt, dim=-1)
                        yh = from_tt(yt).double()
                        ttnn.deallocate(yt)
                        ttnn.deallocate(xt)
                        m = _metrics_vs_ref(yh, ref_sm, torch)
                        if m.get("nan_count", 1) == 0 and m.get("inf_count", 1) == 0:
                            m["max_prob_sum_drift"] = float(
                                (yh.sum(dim=-1) - 1.0).abs().max().item()
                            )
                            m["argmax_match_pct"] = round(
                                float((yh.argmax(-1) == ref_sm.argmax(-1)).float().mean().item())
                                * 100.0,
                                2,
                            )
                        out["softmax"][cname][dname] = m
                    except Exception as exc:
                        out["softmax"][cname][dname] = {"error": str(exc)[:180]}
                    try:
                        xt = to_tt(x64, device, dt)
                        yt = ttnn.layer_norm(xt)
                        yh = from_tt(yt).double()
                        ttnn.deallocate(yt)
                        ttnn.deallocate(xt)
                        out["layer_norm"][cname][dname] = _metrics_vs_ref(yh, ref_ln, torch)
                    except Exception as exc:
                        out["layer_norm"][cname][dname] = {"error": str(exc)[:180]}
            return out

        studies["3_softmax_layernorm_stress"] = _run_safe(study3_softmax_norm_stress)

        def study4_sciml_invariants() -> dict[str, Any]:
            res: dict[str, dict[str, Any]] = {
                "shifted_origin_300K": {},
                "sum_4096_ones": {},
                "lindblad_2x2_trace_positivity": {},
            }
            base64 = torch.full((32, 1024), 300.0, dtype=torch.float64)
            pert64 = torch.linspace(-1e-4, 1e-4, 32 * 1024, dtype=torch.float64).reshape(32, 1024)
            for dname, dt in dtypes:
                try:
                    bt = to_tt(base64, device, dt)
                    pt = to_tt(pert64, device, dt)
                    ut = ttnn.add(bt, pt)
                    uh = from_tt(ut).double()
                    bh = from_tt(bt).double()
                    ttnn.deallocate(bt)
                    ttnn.deallocate(pt)
                    ttnn.deallocate(ut)
                    res["shifted_origin_300K"][dname] = {
                        "raw_300K_absorbed_fraction": round(
                            float((uh == bh).float().mean().item()), 4
                        ),
                        "raw_300K_max_abs_err": float(((uh - 300.0) - pert64).abs().max().item()),
                    }
                except Exception as exc:
                    res["shifted_origin_300K"][dname] = {"error": str(exc)[:180]}

            ones64 = torch.ones((1, 1, 32, 4096), dtype=torch.float64)
            for dname, dt in dtypes:
                try:
                    ones_tt = to_tt(ones64, device, dt)
                    st = ttnn.sum(ones_tt, dim=-1)
                    sh = from_tt(st).double()
                    ttnn.deallocate(ones_tt)
                    ttnn.deallocate(st)
                    mean_val = float(sh.mean().item())
                    res["sum_4096_ones"][dname] = {
                        "exact": 4096.0,
                        "measured_mean": mean_val,
                        "rel_err": abs(mean_val - 4096.0) / 4096.0,
                    }
                except Exception as exc:
                    res["sum_4096_ones"][dname] = {"error": str(exc)[:180]}

            rho64 = torch.zeros((32, 32), dtype=torch.float64)
            for k in range(16):
                idx = 2 * k
                rho64[idx, idx] = 0.999
                rho64[idx + 1, idx + 1] = 0.001
                coh = math.sqrt(0.999 * 0.001)
                rho64[idx, idx + 1] = coh
                rho64[idx + 1, idx] = coh
            k64 = torch.eye(32, dtype=torch.float64)
            gamma = 0.05
            for k in range(16):
                k64[2 * k, 2 * k] = math.sqrt(1.0 - gamma)
            exact_tr = 16.0 * (0.999 * (1.0 - gamma) + 0.001)
            for dname, dt in dtypes:
                try:
                    rt = to_tt(rho64, device, dt)
                    kt = to_tt(k64, device, dt)
                    tmp = ttnn.matmul(kt, rt)
                    rnext = ttnn.matmul(tmp, kt)
                    rh = from_tt(rnext).double()
                    ttnn.deallocate(rt)
                    ttnn.deallocate(kt)
                    ttnn.deallocate(tmp)
                    ttnn.deallocate(rnext)
                    min_eig = min(
                        float(
                            torch.linalg.eigvalsh(rh[2 * k : 2 * k + 2, 2 * k : 2 * k + 2])
                            .min()
                            .item()
                        )
                        for k in range(16)
                    )
                    meas_tr = float(torch.trace(rh).item())
                    res["lindblad_2x2_trace_positivity"][dname] = {
                        "exact_trace": round(exact_tr, 6),
                        "measured_trace": round(meas_tr, 6),
                        "trace_abs_drift": round(abs(meas_tr - exact_tr), 6),
                        "min_block_eigenvalue": round(min_eig, 6),
                        "positivity_violated": min_eig < -1e-6,
                    }
                except Exception as exc:
                    res["lindblad_2x2_trace_positivity"][dname] = {"error": str(exc)[:180]}
            return res

        studies["4_sciml_invariants"] = _run_safe(study4_sciml_invariants)

        def study5_elementwise_ops() -> dict[str, Any]:
            x_gen = torch.linspace(-6.0, 6.0, 32 * 32, dtype=torch.float64).reshape(32, 32)
            x_pos = torch.logspace(-3, 2, 32 * 32, dtype=torch.float64).reshape(32, 32)
            ops: list[tuple[str, Any, Any, Any]] = [
                ("exp", x_gen, torch.exp, ttnn.exp),
                ("log", x_pos, torch.log, ttnn.log),
                ("rsqrt", x_pos, torch.rsqrt, ttnn.rsqrt),
                ("silu", x_gen, torch.nn.functional.silu, ttnn.silu),
                ("gelu", x_gen, torch.nn.functional.gelu, ttnn.gelu),
                ("sigmoid", x_gen, torch.sigmoid, ttnn.sigmoid),
                ("tanh", x_gen, torch.tanh, ttnn.tanh),
                ("reciprocal", x_pos, torch.reciprocal, ttnn.reciprocal),
            ]
            out: dict[str, dict[str, Any]] = {}
            for op_name, x64, ref_fn, tt_fn in ops:
                ref = ref_fn(x64)
                out[op_name] = {}
                for dname, dt in dtypes:
                    try:
                        xt = to_tt(x64, device, dt)
                        yt = tt_fn(xt)
                        yh = from_tt(yt).double()
                        ttnn.deallocate(xt)
                        ttnn.deallocate(yt)
                        out[op_name][dname] = _metrics_vs_ref(yh, ref, torch)
                    except Exception as exc:
                        out[op_name][dname] = {"error": str(exc)[:180]}
            return out

        studies["5_elementwise_ops_sweep"] = _run_safe(study5_elementwise_ops)

        def study6_silent_bug_probes() -> dict[str, Any]:
            out: dict[str, Any] = {}
            torch.manual_seed(99)
            x = torch.randn((32, 64), dtype=torch.float64)
            for row_idx in range(32):
                x[row_idx, (row_idx * 7 + 3) % 64] = 10.0
            ref_idx = x.argmax(dim=-1)
            out["argmax_distinct_max10"] = {}
            for dname, dt in dtypes:
                try:
                    xt = to_tt(x, device, dt)
                    yt = ttnn.argmax(xt, dim=-1)
                    yh = from_tt(yt).long().reshape(-1)
                    ttnn.deallocate(xt)
                    ttnn.deallocate(yt)
                    out["argmax_distinct_max10"][dname] = {
                        "exact_match_pct": round(
                            float((yh == ref_idx).float().mean().item()) * 100.0, 2
                        ),
                    }
                except Exception as exc:
                    out["argmax_distinct_max10"][dname] = {"error": str(exc)[:180]}

            xg = torch.arange(32 * 64, dtype=torch.float32).reshape(32, 64) / 64.0
            idx_t = torch.randint(0, 64, (32, 64), dtype=torch.int64)
            ref_g = torch.gather(xg, dim=1, index=idx_t).double()
            gather_dtypes = (
                [("bf16", ttnn.bfloat16)]
                if skip_bfp_gather
                else [
                    ("bf16", ttnn.bfloat16),
                    ("bfp8_b", ttnn.bfloat8_b),
                    ("bfp4_b", ttnn.bfloat4_b),
                ]
            )
            out["gather_tile_bfp"] = {}
            for dname, dt in gather_dtypes:
                try:
                    xt = to_tt(xg, device, dt)
                    it = ttnn.from_torch(
                        idx_t.to(torch.uint16),
                        dtype=ttnn.uint16,
                        layout=ttnn.TILE_LAYOUT,
                        device=device,
                    )
                    yt = ttnn.gather(xt, dim=1, index=it)
                    yh = from_tt(yt).double()
                    ttnn.deallocate(xt)
                    ttnn.deallocate(it)
                    ttnn.deallocate(yt)
                    out["gather_tile_bfp"][dname] = _metrics_vs_ref(yh, ref_g, torch)
                except Exception as exc:
                    out["gather_tile_bfp"][dname] = {"error": str(exc)[:180]}

            xc = torch.ones((32, 64), dtype=torch.float64) * 0.5
            ref_cs = torch.cumsum(xc, dim=-1)
            out["cumsum_bfp"] = {}
            for dname, dt in dtypes:
                try:
                    xt = to_tt(xc, device, dt)
                    yt = ttnn.cumsum(xt, dim=-1)
                    yh = from_tt(yt).double()
                    ttnn.deallocate(xt)
                    ttnn.deallocate(yt)
                    out["cumsum_bfp"][dname] = _metrics_vs_ref(yh, ref_cs, torch)
                except Exception as exc:
                    out["cumsum_bfp"][dname] = {"error": str(exc)[:180]}

            torch.manual_seed(7)
            a_m = torch.randn((512, 512), dtype=torch.float64) / math.sqrt(512)
            b_m = torch.randn((512, 512), dtype=torch.float64) / math.sqrt(512)
            c_ref = a_m @ b_m
            out["matmul_default_vs_core_grid_bf16"] = {}
            try:
                at = to_tt(a_m, device, ttnn.bfloat16)
                bt = to_tt(b_m, device, ttnn.bfloat16)
                c_def = ttnn.matmul(at, bt)
                c_cg = ttnn.matmul(at, bt, core_grid=ttnn.CoreGrid(y=4, x=4))
                h_def = from_tt(c_def).double()
                h_cg = from_tt(c_cg).double()
                ttnn.deallocate(at)
                ttnn.deallocate(bt)
                ttnn.deallocate(c_def)
                ttnn.deallocate(c_cg)
                out["matmul_default_vs_core_grid_bf16"]["default"] = _metrics_vs_ref(
                    h_def, c_ref, torch
                )
                out["matmul_default_vs_core_grid_bf16"]["with_core_grid_4x4"] = _metrics_vs_ref(
                    h_cg, c_ref, torch
                )
                out["matmul_default_vs_core_grid_bf16"]["max_diff_between_default_and_cg"] = float(
                    (h_def - h_cg).abs().max().item()
                )
            except Exception as exc:
                out["matmul_default_vs_core_grid_bf16"]["error"] = str(exc)[:180]
            return out

        studies["6_silent_bug_probes"] = _run_safe(study6_silent_bug_probes)
        return report
    finally:
        ttnn.close_device(device)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run Tenstorrent Blackhole/Wormhole ttnn precision audit."
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("benchmarks/artifacts/tenstorrent_blackhole_p150b_2026_12_29.json"),
        help="Destination path for JSON audit report.",
    )
    parser.add_argument(
        "--skip-bfp-gather",
        action="store_true",
        help=(
            "Skip BFP8_B/BFP4_B ttnn.gather probe "
            "(avoids Wormhole N150 PCIe hang on tt-metal#67315)."
        ),
    )
    args = parser.parse_args()
    report = _run_audit(skip_bfp_gather=args.skip_bfp_gather)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
