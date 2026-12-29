# Cross-Vendor Numerical Precision Audit: Tenstorrent Blackhole P150B (`Arch.BLACKHOLE`) Baseline

**Measured Live:** December 29, 2026 (`16:11–16:21 UTC`)  
**Hardware:** Tenstorrent Blackhole P150B (`Arch.BLACKHOLE`, `11×10` compute grid, 32 GB LPDDR5, firmware `19.17.1`, KMD `2.11.0`) + Wormhole N150 (`Arch.WORMHOLE_B0`) cross-check  
**Stack:** `tt-metal` (`d80d9482a41`, Tenstorrent Cloud Console) · PyTorch `2.11.0+cpu`  
**Reproducer & Raw JSON:** [`tenstorrent_blackhole_precision_audit.py`](tenstorrent_blackhole_precision_audit.py) · [`artifacts/tenstorrent_blackhole_p150b_2026_12_29.json`](artifacts/tenstorrent_blackhole_p150b_2026_12_29.json)

---

## Executive Summary

Third silicon vendor baseline in [`invaria`](https://github.com/zuhalsicim/invaria), extending the [NVIDIA Blackwell `sm_120`](BLACKWELL_GPU_VERIFICATION_STUDY.md) and [AMD Instinct MI300X (`gfx942`)](MI300X_CDNA3_PRECISION_STUDY.md) studies to **Tenstorrent RISC-V Tensix** shared-exponent block floating-point (`BFLOAT8_B`, `BFLOAT4_B`) and `BF16`/`FP32` execution.

### 1. `ttnn.matmul` (`1024 × 1024`) Fidelity × Accumulator × Dtype Matrix vs. FP64

| Config | Std Rel. L2 Err | Std PCC | Outlier (`64×`) Rel. L2 Err | Outlier PCC | Outlier Latency / TFLOPS |
|---|---:|---:|---:|---:|---:|
| `fp32` `HiFi4` `accFP32` | `0.00117` | `1.000000` | `0.00122` | `1.000000` | `0.105 ms` / `20.53` |
| `bf16` `HiFi4` `accBF16` | `0.02417` | `0.999838` | `0.02786` | `0.999852` | `0.070 ms` / `30.63` |
| `bf16` `HiFi4` `accFP32` | `0.00289` | `0.999996` | `0.00290` | `0.999996` | `0.069 ms` / `31.12` |
| `bfp8_b` `HiFi2` `accBF16` | `0.13740` | `0.997040` | `0.21812` | `0.995652` | `0.066 ms` / `32.52` |
| **`bfp8_b` `HiFi2` `accFP32`** | **`0.01316` (`10.4×` better)** | **`0.999917`** | **`0.01622` (`13.4×` better)** | **`0.999872`** | **`0.073 ms` / `29.47`** |
| `bfp4_b` `HiFi2` `accBF16` | `0.85046` | `0.592919` | `0.94918` | `0.408249` | `0.138 ms` / `15.52` |
| **`bfp4_b` `HiFi2` `accFP32`** | **`0.25791` (`3.3×` better)** | **`0.971025`** | **`0.24858` (`3.8×` better)** | **`0.975202`** | `~0.12 ms` |

- **Live reproduction of `tenstorrent/tt-metal#70817` on P150B:** passing `core_grid=ttnn.CoreGrid(y=4, x=4)` to `bf16` `ttnn.matmul` (`512 × 512`) degrades `rel_l2_err` **3.22×** (`0.00752` → `0.02423`, `max_abs_err`: `0.00251` → `0.00613`, `sign_flip`: `0.166%` → `0.444%`).

### 2. Shared-Exponent `1 × 16` Block Outlier Zero-Flush Cliff (`32 × 32` Tile)

| Outlier Scale | `fp32` / `bf16` Zero-Flush | `bfp8_b` Zero-Flush (PCC) | `bfp4_b` Zero-Flush (PCC) |
|---:|---:|---:|---:|
| `1×` | `0.00%` (`1.000000`) | `0.00%` (`0.999977`) | `9.90%` (`0.992497`) |
| `10×` | `0.00%` (`1.000000`) | `0.00%` (`0.999440`) | **`68.85%`** (`0.858790`) |
| `64×` | `0.00%` (`1.000000`) | **`36.77%`** (`0.959174`) | **`100.00%`** (`0.000000`) |
| `128×` | `0.00%` (`1.000000`) | **`68.85%`** (`0.858790`) | `100.00%` (`0.000000`) |
| `256×` | `0.00%` (`1.000000`) | **`95.10%`** (`0.510153`) | `100.00%` (`0.000000`) |
| `1024×` | `0.00%` (`1.000000`) | **`100.00%`** (`0.000000`) | `100.00%` (`0.000000`) |

### 3. Shifted-Mean `N(-1000, 1)` `FP32` Loss in `ttnn.softmax` & `ttnn.layer_norm`
On CPU IEEE-754 `float32`, both `softmax` and `layer_norm` stay at `PCC = 1.000000` (`argmax = 100.0%`). On Blackhole P150B, even with `FLOAT32` inputs + `HiFi4` + `fp32_dest_acc_en=True` + `numeric_stable=True`:
- `ttnn.softmax`: **`PCC = 0.98381`** (`argmax = 59.38%`, `rel_l2 = 0.144`) in `fp32`; `0.6996` in `bf16`; `0.1937` in `bfp8_b`.
- `ttnn.layer_norm`: **`PCC = 0.98921`** (`max_abs_err = 0.702`) in `fp32`; `0.4973` in `bf16`; `0.0347` in `bfp8_b`.

### 4. Cross-Silicon SciML Invariants & Silent-Corruption Probes
- **300.0 K Shifted-Origin Stencil (`|dT| <= 1e-4 K`):** Blackhole P150B `fp32` absorbs **`15.26%`** (matching AMD MI300X CDNA3 `15.23%` within `0.03 pp`); `bf16` and `bfp8_b` absorb `100.0%`; `bfp4_b` adds a `20.0 K` base offset.
- **Quantum Amplitude-Damping Density Matrix Step (`16 × 2×2` blocks, exact trace `15.2008`):** `fp32` (`min_eig = +2.0e-6`) and `bf16` (`+1.5e-5`) preserve positivity, while **`bfp8_b` (`-2.6e-5`, trace drift `0.560`)** and **`bfp4_b` (`-1.19e-3`, trace drift `5.201`)** violate physical positivity.
- **`ttnn.gather` on `BFLOAT8_B` / `BFLOAT4_B` TILE tensors (`tenstorrent/tt-metal#67315`):** Silently corrupts output on Blackhole P150B (`bfp8_b PCC = 0.185`, `max_abs_err = 31.98`; `bfp4_b PCC = 0.105`, `max_abs_err = 55.11` vs. `bf16 PCC = 0.999995`), and hard-hangs Wormhole N150 (`Read 0xffffffff over PCIe ID 5` even after `tt-smi -r 0`).
