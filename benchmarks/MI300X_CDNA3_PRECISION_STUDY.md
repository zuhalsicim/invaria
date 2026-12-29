# Cross-Vendor Numerical Precision Study: AMD Instinct MI300X (`gfx942`, ROCm 7.14) vs. NVIDIA Blackwell (`sm_120`, CUDA 13.0)

- **Author:** Zuhal Karadavut ([zuhalsicimkaradavut.com](https://zuhalsicimkaradavut.com), `Apache-2.0`)
- **AMD CDNA3 Hardware:** `AMD Instinct MI300X VF` (`gfx942:sramecc+:xnack-`, `304` CUs, `205.82 GB` HBM3, `PyTorch 2.14.0+rocm7.14`, `HIP 7.14.60850`, Ubuntu 24.04)
- **Measured Live:** `2026-12-29T14:33:47Z`
- **Reproducer & Raw Artifacts:**
  - Script: [benchmarks/mi300x_cdna3_precision_audit.py](mi300x_cdna3_precision_audit.py)
  - Raw MI300X JSON: [benchmarks/artifacts/mi300x_cdna3_rocm714_2026_12_29.json](artifacts/mi300x_cdna3_rocm714_2026_12_29.json)
  - Companion Blackwell `sm_120` Study: [benchmarks/BLACKWELL_GPU_VERIFICATION_STUDY.md](BLACKWELL_GPU_VERIFICATION_STUDY.md)

---

## Executive Summary

This companion study extends Invaria's empirical GPU verification suite from NVIDIA Blackwell (`sm_120`, CUDA 13.0) to **AMD Instinct MI300X (`gfx942`, CDNA3, ROCm 7.14)**. Across both vendors, silent numerical and conservation failures recur whenever aggregate scalar metrics pass: narrow-precision prefix scans lose tail increments, shifted-origin stencils absorb micro-kelvin updates, `bf16` reverse-mode PDE adjoints degrade `8.6x` faster than scalar loss, and `bf16` lattice-Boltzmann rollouts report `0.0` relative drift while carrying a `+512.0` (`+0.195%`) initial mass quantization bias.

---

## 1. MI300X MFMA GEMM (`2048 x 2048`) Throughput and Error vs. FP64

| Dtype / Kernel | Mean Latency | Throughput | Rel. Frobenius Error vs. `fp64` | Max Abs Error vs. `fp64` |
| :--- | ---: | ---: | ---: | ---: |
| `fp32` | `0.181 ms` | `94.69 TFLOPS` | `8.11e-7` | `2.78e-7` |
| `fp16` | `0.052 ms` | `332.66 TFLOPS` | `3.59e-4` (`0.036%`) | `5.56e-5` |
| `bf16` | `0.049 ms` | `347.45 TFLOPS` | `2.87e-3` (`0.287%`) | `4.08e-4` |
| `fp8_e4m3fnuz` (`_scaled_mm`) | - | CDNA3 FNUZ FP8 | `3.84e-2` (`3.84%`) | `4.39e-3` |

---

## 2. 1D Viscous Burgers PDE Reverse-Mode Adjoint (`N = 256`, `60` CFL-Stable Steps)

Parameters: `dx = 2*pi / 256`, `nu = 0.05`, `dt = 0.002`, `steps = 60`, `fp64` reference loss `0.522085`.

| Dtype | Scalar Loss | Loss Rel. Error | Adjoint Grad Rel. L2 Error | Grad Cosine Sim | Amplification (`Grad / Loss`) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `fp32` | `0.522085` | `9.62e-8` | `0.000000` | `1.000000` | `~1x` |
| `fp16` | `0.520020` | `0.396%` | `0.577%` | `0.999984` | `1.5x` |
| `bf16` | `0.519531` | `0.489%` | `4.191%` | `0.999122` | `8.6x` |

Even on a short, smooth, CFL-stable rollout that clears a `< 0.5%` scalar loss threshold, `bf16` reverse-mode gradients already accumulate `4.19%` relative L2 error (`8.6x` worse than scalar loss). This matches the horizon amplification curve measured on NVIDIA Blackwell `sm_120` in [blackwell_sm120_wave9_adjoint_horizon_2026_12_27.json](artifacts/blackwell_sm120_wave9_adjoint_horizon_2026_12_27.json), where `bf16` Burgers adjoint L2 error grows from `4.62%` (`T = 10`) to `22.63%` (`T = 50`, `7.03%` sign flips) and `97.38%` (`T = 400`, `50.78%` sign flips).

---

## 3. Narrow-Precision Reduction and ROCm 7.14 Prefix Scan (`N = 4096` Ones)

| Dtype | `torch.sum` (Tree) | `torch.cumsum[-1]` (ROCm 7.14) | Prefix-Scan Rel. Error |
| :--- | ---: | ---: | ---: |
| `fp64` | `4096.0` | `4096.0` | `0.0` |
| `fp32` | `4096.0` | `4096.0` | `0.0` |
| `fp16` | `4096.0` | `4080.0` (`-16`) | `0.391%` |
| `bf16` | `4096.0` | `4080.0` (`-16`) | `0.391%` |

Direct device scalar probes confirm the exact ULP stall boundaries on `gfx942`:
- `bf16(256.0) + bf16(1.0) == 256.0` (`stalled = true`)
- `fp16(2048.0) + fp16(1.0) == 2048.0` (`stalled = true`)

---

## 4. Shifted-Origin Thermal Stencil Absorption (`T_base = 300.0 K`, `|dT| <= 1e-4 K`)

| Dtype | Raw `300 K` Absorbed Fraction | Raw `300 K` Max Abs Error | Centered `0 K` Absorbed Fraction |
| :--- | ---: | ---: | ---: |
| `fp64` | `0.00%` | `2.74e-14` | `0.00%` |
| `fp32` | `15.23%` | `1.52e-5` | `0.00%` |
| `fp16` | `100.00%` | `1.00e-4` | `0.00%` |
| `bf16` | `100.00%` | `1.00e-4` | `0.00%` |

Re-centering updates around `0 K` eliminates `100%` of silent update absorption across every precision, consistent with the `precision.float32_stagnation` climate-stencil measurements on NVIDIA Blackwell `sm_120` in [blackwell_tf32_and_fp_matrix_2026_12_27.json](artifacts/blackwell_tf32_and_fp_matrix_2026_12_27.json) (`100.6%` raw `fp32` relative error vs. `1.0e-6` perturbed-origin error).

---

## 5. 2D D2Q9 Lattice-Boltzmann Conservation (`512 x 512`, `50` Steps, Eager PyTorch)

| Dtype | Eager Throughput | Initial Mass (`exact = 262,144`) | Final Mass | Reported `mass_rel_drift` |
| :--- | ---: | ---: | ---: | ---: |
| `fp32` | `285.19 MLUPS` | `262,144.002` | `262,143.943` | `2.24e-7` |
| `bf16` | `289.46 MLUPS` | `262,656.000` (`+512.0` bias) | `262,656.000` | `0.0` (false-clean!) |

In `bf16`, `mass_rel_drift` reports an exact `0.0` only because the `1e-3` velocity perturbation is absorbed and initial equilibrium weights quantize upward by `+512.0` (`+0.195%`) across the `512 x 512` grid. Auditing only relative drift without an absolute conservation reference misses the static bias completely.

---

## Cross-Vendor Summary: Blackwell `sm_120` vs. MI300X `gfx942`

| Failure Mode (Invaria Gate) | NVIDIA Blackwell `sm_120` (CUDA 13.0) | AMD Instinct MI300X `gfx942` (ROCm 7.14) |
| :--- | :--- | :--- |
| Shifted-origin stencil (`precision.float32_stagnation`) | `100.6%` raw `fp32` rel. err; `151x` `bf16` err (`0.0` after origin shift) | `15.23%` `fp32` / `100%` `fp16` & `bf16` updates absorbed at `300 K` (`0.0%` at `0 K`) |
| Reverse-mode Burgers adjoint (`precision.quantization_collapse`) | `bf16` L2 err `4.62%` (`T=10`) -> `22.63%` (`T=50`) -> `97.38%` (`T=400`, `50.78%` flips) | `bf16` L2 err `4.191%` (`8.6x` scalar loss err) at `T=60` CFL-stable steps |
| Narrow-precision accumulation (`precision.reduction_determinism`) | Batch-size `tf32` non-associativity across `512/512` lanes | ROCm `torch.cumsum` drops `-16` (`4080` vs. `4096`) in `fp16`/`bf16`; scalar stall at `2048`/`256` |
| Native 8-bit float GEMM | OCP `fp8_e4m3` (`ESM-2` contact Jaccard `0.8885-0.9126`) | CDNA3 `fp8_e4m3fnuz` (`_scaled_mm` `3.84%` Frobenius err vs. `fp64` at `2048^2`) |
