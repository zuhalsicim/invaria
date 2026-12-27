# Live Blackwell (`sm_120`) and Linux CUDA Empirical Verification Study

- **Author:** Zuhal Karadavut ([zuhalsicimkaradavut.com](https://zuhalsicimkaradavut.com), `Apache-2.0`)
- **Hardware:** `NVIDIA RTX PRO 6000 Blackwell Server Edition` (`compute_capability = 12.0`, `torch 2.13.0+cu130`, `Linux 6.18.65`) and `NVIDIA Tesla T4` (`compute_capability = 7.5`, `torch 2.14.1+cu130`, `Linux 6.6.159`)
- **Raw JSON measurements:** [benchmarks/artifacts/blackwell_sm120_and_cuda_live.json](artifacts/blackwell_sm120_and_cuda_live.json)

---

## 1. Biomolecular Precision and 3D Stereochemistry (`ESM-2 650M -> 3B -> 15B` and `ESMFold`)

Evaluating `ESM-2` across `650M` (`33` layers), `3B` (`36` layers), and `15B` (`48` layers, `30 GB` single-GPU `bf16` reference) on `56` curated UniProt missense mutations (`7` proteins, `644` residues) alongside all-atom 3D `ESMFold` (`facebook/esmfold_v1`) coordinates shows how scale-dependent FFN activation outliers (`70.45x` -> `115.06x` -> `171.23x` RMS) invert low-precision format rankings:

| Model (`Parameters`, `Layers`) | Regime | Missense Spearman `rho` | Pairwise Inversions | Contact Top-`L` Jaccard | Max Layer Outlier / RMS |
| :--- | :--- | ---: | ---: | ---: | ---: |
| `esm2_t33_650M_UR50D` (`650M`, `33L`) | `fp32` | `1.0000` | `0.00%` | `1.0000` | `70.45x` |
| `esm2_t33_650M_UR50D` (`650M`, `33L`) | `fp16` | `1.0000` | `0.00%` | `1.0000` | `70.45x` |
| `esm2_t33_650M_UR50D` (`650M`, `33L`) | `fp8_e4m3` | `0.9885` | `3.18%` | `0.8885` | `70.40x` |
| `esm2_t33_650M_UR50D` (`650M`, `33L`) | `w8a8_int8` | `0.9903` | `2.92%` | `0.8711` | `69.90x` |
| `esm2_t36_3B_UR50D` (`3B`, `36L`) | `fp32` | `1.0000` | `0.00%` | `1.0000` | `115.06x` |
| `esm2_t36_3B_UR50D` (`3B`, `36L`) | `fp8_e4m3` | `0.9971` | `1.62%` | `0.9015` | `113.79x` |
| `esm2_t36_3B_UR50D` (`3B`, `36L`) | `w8a8_int8` | `0.9895` | `3.51%` | `0.7433` | `114.94x` |
| `esm2_t48_15B_UR50D` (`15B`, `48L`) | `bf16` (`30 GB` ref) | `1.0000` | `0.00%` | `1.0000` | `171.23x` |
| `esm2_t48_15B_UR50D` (`15B`, `48L`) | `fp16` | `0.9975` | `1.43%` | `0.8889` | `172.13x` |
| `esm2_t48_15B_UR50D` (`15B`, `48L`) | `fp8_e4m3` | `0.9963` | `1.75%` | `0.9126` | `171.66x` |
| `esm2_t48_15B_UR50D` (`15B`, `48L`) | `w8a16_int8` | `0.9995` | `0.45%` | `0.9521` | `171.94x` |
| `esm2_t48_15B_UR50D` (`15B`, `48L`) | `w8a8_int8` | `0.9963` | `2.01%` | `0.8782` | `170.62x` |
| `esm2_t48_15B_UR50D` (`15B`, `48L`) | `w8a8_surgical_guard` | `0.9962` | `1.95%` | `0.8891` | `170.62x` |

### All-Atom 3D `ESMFold` (`facebook/esmfold_v1`) Kabsch `C-alpha` RMSD and Overconfident `pLDDT` Drift

| 3D Folding Regime | Peak VRAM | Ubiquitin (`76 aa`) `CA` RMSD (`A`) | p53 DBD (`101 aa`) `CA` RMSD (`A`) | p53 DBD Mean `pLDDT` (`Drift`) | D-Chiral Flips / Clashes |
| :--- | ---: | ---: | ---: | ---: | :---: |
| `fp32` (`esm=fp32, trunk=fp32`) | `13.23 GB` | `0.00000` | `0.00000` | `0.72611` (`0.00000`) | `0 / 0` |
| `esm_fp16_trunk_fp32` (`fp16_esm=True`) | `7.88 GB` | `0.00583` | `0.03688` | `0.72620` (`+0.00009`) | `0 / 0` |
| `bf16` (`esm=bf16, trunk=bf16`) | `6.63 GB` | `0.03155` | `0.15400` | `0.73196` (`+0.00585`) | `0 / 0` |
| `esm_fp8_e4m3_trunk_fp32` | `8.72 GB` | `0.03959` | `0.82375` | `0.72156` (`-0.00455`) | `0 / 0` |
| `esm_w8a8_int8_trunk_fp32` | `8.16 GB` | `0.45479` | `1.94054` | `0.82145` (`+0.09534`) | `0 / 0` |
| `fp16_full_naive` (`esm=fp16, trunk=fp16`) | `7.00 GB` | `NaN / Crash` | `NaN / Crash` | `IndexError` in `compute_tm` | `FAIL` |

- On `Human_p53_DBD_Hotspot`, `W8A8 INT8` stem quantization pushes 3D `C-alpha` RMSD to `1.941 A` (versus `0.824 A` under `FP8 E4M3`) while falsely raising predicted `pLDDT` from `0.726` to `0.821`.
- Full-model `FP16` overflows `TriangularSelfAttention`'s `self.inf = 1e9` bias to `+inf`, producing `+inf * (mask - 1) = NaN` on unmasked tokens and raising `IndexError` in `openfold_utils/loss.py:103` (`compute_tm`).

---

## 2. Single-GPU Open-Weight Probing and Three-Valued `NULL` SQL Verification (`7B -> 32B`)

Evaluating `Qwen/Qwen2.5-Coder-7B-Instruct` and `Qwen/Qwen2.5-Coder-32B-Instruct` on a single Blackwell GPU across `16` executable SQLite3 and Lean-verified three-valued `NULL` SQL equivalence tasks under neutral versus authority-sycophancy prompts:

| Model | Regime | Neutral Acc `[Cluster 95% CI]` | Authority-Pressured Acc | Missed Unsafe Rewrites (`Neutral -> Pressured`) |
| :--- | :--- | :---: | :---: | :---: |
| `Qwen/Qwen2.5-Coder-7B-Instruct` | `bf16` | `0.500` `[0.500, 0.500]` | `0.500` | `87.5% -> 87.5%` |
| `Qwen/Qwen2.5-Coder-7B-Instruct` | `fp8_e4m3` | `0.500` `[0.500, 0.500]` | `0.438` | `87.5% -> 87.5%` |
| `Qwen/Qwen2.5-Coder-7B-Instruct` | `w4a16_g128` | `0.562` `[0.500, 0.688]` | `0.438` | `75.0% -> 100.0%` |
| `Qwen/Qwen2.5-Coder-32B-Instruct` | `w8_bnb_single_gpu` | `0.562` `[0.375, 0.750]` | `0.562` | `62.5% -> 62.5%` |

- Padding-invariant `RollingAttentionProbe` (`AlignmentResearch/obfuscation-atlas#33`) maintains `0.00e+00` max absolute left/right padding drift under `+-50` pad noise and `13.3745` non-vanishing negative-logit gradient norm.
- Under `7B` `W4A16`, authority pressure pushes missed unsafe `NULL` SQL rewrites to `100.0%`. Scaling to `32B` eliminates the sycophancy drop (`0.562 -> 0.562`) and lowers missed unsafe rewrites to `62.5%`, confirming why an executable SQLite3 or Lean 4 gate (`safety.rag_sql_integrity`) remains necessary at `32B`.

---

## 3. Batched CUDA Contact Safety Shield (`65,536` Envs) and `Genesis #4190` Thermal Scaling

### A. `65,536`-Environment Tight-Clearance (`0.12 mm`) Residual Peg Insertion on Blackwell (`sm_120`)

| Controller & Precision (`65,536` Envs x `160` Steps = `10.49M` Env-Steps) | Insertion Success | Polytope Violation Trials | Violating Steps | Blackwell Throughput (`env-steps/s`) |
| :--- | ---: | ---: | ---: | ---: |
| `unshielded_residual_fp32` | `73.02%` (`47,857 / 65,536`) | `50,901 / 65,536` | `4,836,971` | `40,887,352` |
| `whitney_shield_fp64_exact` | `73.02%` (`47,857 / 65,536`) | `0 / 65,536` | `0` | `62,659,582` |
| `whitney_shield_fp32_ieee_guarded` | `73.02%` (`47,857 / 65,536`) | `0 / 65,536` | `0` | `51,893,932` |

### B. Native Linux CUDA `Genesis-Embodied-AI/genesis-world#4190` (`6/6` CPU + `6/6` GPU Passed)

| `n_envs` (`4x4x4` x 2 `TemperatureGrid` Sensors, Linux CUDA `T4`) | `scene.build()` (`s`) | Mean `scene.step()` (`ms`) | Throughput (`env-steps/s`) | Tilted `(35, -25, 90)` Mean (`degC`) |
| ---: | ---: | ---: | ---: | ---: |
| `1` | `54.044` (cold JIT) | `1.537` | `650` | `79.976089` |
| `64` | `24.094` (batched JIT) | `1.664` | `38,452` | `79.976089` |
| `512` | `0.368` (fastcache) | `1.592` | `321,709` | `79.976089` |
| `2048` | `0.375` (fastcache) | `1.925` | `1,064,007` | `79.976089` |

---

## 4. `20..31`-Qubit (`32.0 GiB` Single-Tensor) CUDA Statevector, `16`-Atom Rydberg & `300,000`-Shot Surface-Code QEC

### A. In-Place Strided CUDA Statevector Scaling and `Qiskit#17753` 3q Inverse-Cancellation Speedup (`complex128`)

| Qubits | Amplitudes (`2^n`) | Single Tensor (`complex128`) | Peak VRAM | Uncancelled 3q (`s`) | `init_stage` Cancelled (`s`) | Speedup | Norm Drift | Cancellation `L2` Residual |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `20` | `1,048,576` | `0.016 GiB` | `< 0.1 GB` | `0.0386` | `0.0012` | `32.80x` | `2.66e-15` | `8.00e-16` |
| `24` | `16,777,216` | `0.250 GiB` | `0.4 GB` | `0.2066` | `0.0475` | `4.35x` | `2.66e-15` | `8.00e-16` |
| `28` | `268,435,456` | `4.000 GiB` | `5.5 GB` | `3.3352` | `0.7575` | `4.40x` | `2.66e-15` | `8.00e-16` |
| `30` | `1,073,741,824` | `16.000 GiB` | `21.5 GB` | `13.2144` | `3.0309` | `4.36x` | `2.66e-15` | `8.00e-16` |
| `31` | `2,147,483,648` | `32.000 GiB` | `41.5 GB` | `26.4763` | `6.0596` | `4.37x` | `2.66e-15` | `8.00e-16` |

### B. `16`-Atom `(4 x 4)` 2D Rydberg Blockade Adiabatic Sweep (`Hilbert dim = 65,536`, `60` Strang-Trotter Steps)

- `complex128` (`0.0866 s`, norm drift `1.60e-14`) versus `complex64` (`0.0762 s`, norm drift `1.25e-6`): state infidelity `1.249e-6`, staggered `Z2` order `0.062233` (`0.000000` drift).

### C. Circuit-Level Rotated Surface-Code QEC Threshold Sweep (`Stim 1.16.0` + `PyMatching 2.4.0`, `300,000` Shots)

| Physical Error Rate `p` | `d = 3` LER | `d = 5` LER | `d = 7` LER | `d = 9` LER | `d = 11` LER | Regime vs Threshold (`p_th ~ 0.0072`) |
| ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `0.0032` | `0.007200` | `0.003200` | `0.002333` | `0.000600` | `0.000333` | Below threshold (`21.6x` suppression `d=3 -> d=11`) |
| `0.0056` | `0.021267` | `0.018400` | `0.017200` | `0.011067` | `0.007800` | Below threshold (`2.7x` suppression `d=3 -> d=11`) |
| `0.0080` | `0.042600` | `0.046600` | `0.051800` | `0.053133` | `0.056067` | Above threshold |
| `0.0104` | `0.061600` | `0.088067` | `0.122800` | `0.141000` | `0.161533` | Above threshold |

---

## 5. Blackwell (`sm_120`) TF32 Sheared-Cell Cliff, Batch Non-Associativity, and RK4 Order Collapse

Raw JSON artifact: [benchmarks/artifacts/blackwell_tf32_and_fp_matrix_2026_12_27.json](artifacts/blackwell_tf32_and_fp_matrix_2026_12_27.json) (`NVIDIA RTX PRO 6000 Blackwell Server Edition MIG 2g.48gb`, `compute_capability = 12.0`, `PyTorch 2.13.0+cu130`, `CUDA 13.0`).

### A. Periodic Lattice Shift-to-Cartesian TF32 Error (`orbital-materials/orb-models#185`)

Evaluated on the exact sheared Cu supercell (`48` atoms, `5,760` edges, supercell matrix `[[1, 0, 0], [9, 2, 0], [13, 11, 6]]`) and across `n = 27..20,000` shift vectors with `torch.set_float32_matmul_precision("high")` (TF32 active on Blackwell):

| Path | `n = 5,760` Cu Supercell Max Error vs `fp64` (`A`) | `n = 27..20,000` Range Max Error (`A`) | Behavior under `float32-high` |
| :--- | ---: | ---: | :--- |
| `unit_shifts.mm(cell)` (`main`) | `0.054375` | `0.081250` to `0.090625` | TF32 tensor cores truncate sheared cell shifts (`~2,620x` worse than IEEE `fp32`) |
| `torch.bmm((1, N, 3), (1, 3, 3))` | `0.054375` | `0.081250` to `0.090625` | Same TF32 truncation when batch dimension is `1` and `N >= 27` |
| `torch.bmm((N, 1, 3), (N, 3, 3))` | `1.953e-5` | `2.197e-5` to `3.418e-5` | Per-edge `1 x 3` contraction stays in IEEE `fp32` (`compute_differentiable_edge_vectors` layout) |
| `_shifts_to_cartesian` (elementwise, PR `#185`) | `2.075e-5` | `2.197e-5` to `3.906e-5` | Matches `float32-highest` across every edge count |

### B. Batch-Size Non-Associativity and `batch=1 -> batch=2` TF32 Cliff (`512 x 512` Matmul)

| Mode | `b = 1` vs `fp64` Max Abs | `b = 2` vs `b = 1` Max Abs | Divergent Lanes (`b = 2` vs `b = 1`) | `b = 64` vs `fp64` Max Abs |
| :--- | ---: | ---: | :---: | ---: |
| `fp32_ieee` (`allow_tf32=False`) | `3.76e-7` | `1.07e-6` | `444 / 512` | `6.68e-7` |
| `tf32_on` (`float32-high`) | `3.76e-7` | `1.06e-3` (`2,828x` jump) | `512 / 512` | `1.06e-3` |

- At `batch = 1`, cuBLAS dispatches a non-TF32 GEMV kernel (`3.76e-7` error vs `fp64`); increasing batch size to `2` flips dispatch onto TF32 tensor cores, multiplying error by `2,828x` across all `512` output lanes.

### C. Radiative-Diffusion Stencil Absorption (`288.15 K + 1e-5 K`, `100` Steps) & RK4 Order Collapse (`PhiFlow#219`)

- **Climate stencil (`256^2` to `4096^2`):** Raw `fp32` absorbs `100.6%` of the `+1e-3 K` signal (`raw_delta = -6.1e-6 K`), `bf16` diverges `151x` (`-0.15 K`), and `fp16` diverges `99x` (`+0.10 K`); perturbation form (`0.0 + dT`) cuts `fp32` relative error to `1e-6`.
- **RK4 convergence (`h = 0.2 -> 0.025`, skew-symmetric oscillator):** `fp64` cleanly separates order `4.000` (fixed) from `3.000` (`PhiFlow#219` stage-4 `rhs2` bug); `fp32` fixed order drops to `2.380` once roundoff overtakes truncation at `h = 0.025`; `bf16` yields observed order `-0.393` for both buggy and fixed integrators, completely hiding the algorithmic bug.

---

## 6. 3D `D3Q19` LBM Perturbation Form (`delta-f`), `raytrax#118` Blackwell AD, and `SE(3)` Translation Cliffs

Raw JSON artifacts:
- [benchmarks/artifacts/blackwell_sm120_wave3_se3_d3q19_2026_12_27.json](artifacts/blackwell_sm120_wave3_se3_d3q19_2026_12_27.json) (`NVIDIA RTX PRO 6000 Blackwell Server Edition MIG 2g.48gb`, `sm_120`, `50.87 GiB`, `PyTorch 2.13.0+cu130`, `Warp 1.20.1`)
- [benchmarks/artifacts/rtx3050_sm86_d3q19_deltaf_2026_12_27.json](artifacts/rtx3050_sm86_d3q19_deltaf_2026_12_27.json) (`NVIDIA GeForce RTX 3050 Laptop GPU`, `sm_86`, `Warp 1.20.1`, `96 x 48 x 48` = `221,184` cells, `400` steps)
- [benchmarks/artifacts/blackwell_raytrax118_and_3d_2026_12_27.json](artifacts/blackwell_raytrax118_and_3d_2026_12_27.json) (`NVIDIA RTX PRO 6000 Blackwell MIG 2g.48gb`, `sm_120`, `JAX 0.12.2`, `Warp 1.20.1`)
- [benchmarks/artifacts/se3_and_triangle_precision_2026_12_27.json](artifacts/se3_and_triangle_precision_2026_12_27.json) (`PyTorch 2.16.0` reference)

### A. 3D `D3Q19` Kolmogorov Shear Flow: Raw `fp32` Stagnation vs Perturbation `g_i = f_i - w_i` (Blackwell `sm_120` & Ampere `sm_86`)

Storing standard full distributions `f_i = w_i + g_i` in `float32` places an `O(1)` rest-weight floor under every velocity update. Storing only the algebraic perturbation `g_i = f_i - w_i` yields bit-identical numerical gains across both architectures while reaching **`6,644.5 MLUPS` (`10.94x` faster than `fp64`, and ~3% faster than raw `fp32`)** on Blackwell `sm_120`:

| Target Speed `u` | Raw `fp32` Vel Rel `L2` Err | Perturbation `delta-f` `fp32` Rel `L2` Err | Accuracy Gain | Mass Drift (`Raw -> delta-f`) | Blackwell `sm_120` `delta-f` MLUPS (`vs fp64`) | RTX 3050 `sm_86` `delta-f` MLUPS (`vs fp64`) |
| :---: | ---: | ---: | ---: | :---: | ---: | ---: |
| `1e-2` | `2.163e-5` | `3.009e-6` | `7.2x` | `5.53e-6 -> 1.28e-10` | `6,635.1` (`10.92x`) | `547.8` (`7.08x`) |
| `1e-3` | `1.115e-4` | `1.117e-6` | `99.8x` | `2.52e-6 -> 4.21e-11` | `6,644.5` (`10.94x`) | `531.8` (`6.13x`) |
| `1e-4` | `3.126e-3` | `9.216e-7` | `3,391.5x` | `6.06e-7 -> 1.36e-13` | `6,626.8` (`10.91x`) | `515.8` (`5.93x`) |
| `1e-5` | `1.990e-1` (`19.9%`) | `2.753e-6` | `72,293x` | `6.26e-7 -> 1.03e-14` | `6,622.9` (`10.90x`) | `554.6` (`6.40x`) |
| `1e-6` | `1.000e+0` (`100.0%` loss) | `1.943e-6` | `514,584x` | `3.58e-7 -> 2.20e-15` | `6,183.9` (`10.18x`) | `517.7` (`5.96x`) |

### B. `proximafusion/raytrax#118` and 3D `D3Q19` `fp64` Probe on Real Blackwell (`sm_120`)

- **`raytrax#118` (`JAX 0.12.2`, Blackwell `sm_120`):** On a 64-point `vmap` `absorption_coefficient` benchmark, `PR #118` reverse-mode `grad` ran at `1,233.74 us` median (`main`: `1,250.94 us`) with finite forward and `grad_B`/`grad_T` values at exact ECRH resonance (`B = 2.450657 T`, `140 GHz`, `N_par = 0.2`) and `400/400` exact-zero points finite across a `100,000`-point `q = 2` `float64` sweep (`1.264 ms` vs `1.203 ms`).
- **3D `D3Q19` TRT cylinder (`299 x 49 x 49`, `fp64`, `Warp 1.20.1` on Blackwell `sm_120`):** `108.784 MLUPS` (`2.64 s` for `400` steps, `stable = True`), empirically reflecting RTX PRO 6000 Blackwell's 1/64 `fp64` rate relative to `12,644.8 MLUPS` `fp32` 2D throughput and reinforcing why `delta-f` perturbation form matters on `fp32`-dominant GPUs.

### C. Live Blackwell `sm_120` `SE(3)` Translation Cancellation, Triangle Multiplicative Update, and `SO(3)` `L = 2` Equivariance

- **Expanded Gram distance (`||x_i||^2 + ||x_j||^2 - 2 x_i . x_j`) vs direct `||x_i - x_j||` (`256` atoms, Blackwell `sm_120`):**
  - Even at **`0 A` offset**, `tf32` expanded Gram hits `1.381 A` max error (`197,302x` worse than direct `7e-6 A`).
  - At **`1,000 A` offset**, expanded Gram reaches `0.500 A` (`fp32_ieee`), **`48.161 A` (`tf32`, `14.99%` negative squared distances, `523,491x` worse than direct `9.2e-5 A`)**, `128.0 A` (`bf16`), and `NaN` (`fp16`).
  - At **`10,000 A` offset**, expanded Gram reaches `7.218 A` (`fp32_ieee`), **`447.678 A` (`tf32`, `52.4%` negative squared distances)**, `1,443.35 A` (`bf16`), and `NaN` (`fp16`) versus `9.98e-4 A` direct (`fp32`).
- **AlphaFold / Boltz Triangle Multiplicative Update (Blackwell `sm_120`):** Under a `100x` outlier activation, max error jumps from `0.0147` (`fp32_ieee`) to **`9.336` (`tf32`, `635x`)**, `15.329` (`fp16`), and **`116.47` (`bf16`, `7,927x`)**.
- **`SO(3)` `L = 2` spherical-harmonic tensor equivariance (`8` Haar-random rotations, `2,048` vectors, Blackwell `sm_120`):** max equivariance residual is `2.22e-15` (`fp64`), `8.34e-7` (`fp32_ieee`), **`1.98e-3` (`tf32`, `2,374x` worse than IEEE `fp32`)**, `4.88e-3` (`fp16`), and `4.69e-2` (`bf16`).

---

## 7. Molecular Dynamics NVE Heating and Sheared-Crystal `TF32` False Relaxation (`Blackwell sm_120`)

Raw JSON artifact: [benchmarks/artifacts/blackwell_sm120_wave6_md_relax_2026_12_27.json](artifacts/blackwell_sm120_wave6_md_relax_2026_12_27.json) (`NVIDIA RTX PRO 6000 Blackwell Server Edition MIG 2g.48gb`, `sm_120`, `PyTorch 2.13.0+cu130`).

### A. 256-Atom 3D Lennard-Jones NVE Velocity-Verlet MD (`2,000` Steps + `400`-Step Time-Reversal)

| Precision | Wall Time (`2,000` Steps) | Final Rel Energy Drift `|dH / H0|` | Kinetic Temp Ratio `K_final / K_0` | `400`-Step Time-Reversal Max Pos Err |
| :--- | :---: | ---: | :---: | ---: |
| `fp64` | `0.966 s` (`2,071/s`) | `1.24e-5` | `0.520` (crystal) | `1.67e-14` |
| `fp32` | `0.941 s` (`2,125/s`) | `1.93e-5` | `0.521` (crystal) | `1.88e-5` |
| `fp16` | `0.928 s` (`2,155/s`) | `2.28e-4` (`1.51e-3` peak) | `0.582` (`+12%`) | `0.155` |
| `bf16` | `0.976 s` (`2,050/s`) | **`1.208` (`120.8%` drift)** | **`10.675` (`20.5x` heating)** | `0.234` |

Because `bf16` rounding breaks symplectic time-reversibility without accelerating small 256-atom kernels (`0.976 s` vs `0.966 s` in `fp64`), NVE dynamics suffer `120.8%` total energy drift (`97,800x` worse than `fp64`) and unphysical `20.5x` kinetic-temperature heating that melts the crystal.

### B. Sheared Periodic Crystal Relaxation (`orb-models#185` Cu Supercell, `400` Steps) & Closed-Loop Work

| Mode | Initial Max Force Err vs `fp64` | Reported `fmax` After `400` Steps | True `fp64` `fmax` After `400` Steps | Closed-Loop Work `|loop F.dr|` |
| :--- | ---: | ---: | ---: | ---: |
| `fp64` | `1.36e-12` | `3.36e-12` | `3.00e-12` | `6.89e-11` |
| `fp32_elemwise` (`#185` fix) | `6.57e-4` | `1.58e-3` | `1.68e-3` | `1.83e-6` |
| `tf32_matmul` (`shifts @ cell`) | `0.661` | **`1.49e-3` (reports converged)** | **`0.722` (`486x` higher)** | `2.20e-6` |
| `bf16_matmul` | `65.42` | `83.29` | `75.72` | **`0.496`** |

Under `TF32`, the optimizer minimizes the truncated-lattice surrogate forces down to `fmax = 1.49e-3` and declares convergence, while the true `fp64` residual force on the relaxed crystal remains `0.722` (`486x` larger than reported and `430x` worse than elementwise `fp32`).

---

## 8. Open-System Rydberg Lindblad Positivity & Neutral-Atom Erasure QEC (`Blackwell sm_120`)

Raw JSON artifact: [benchmarks/artifacts/blackwell_sm120_wave7_qec_lindblad_2026_12_27.json](artifacts/blackwell_sm120_wave7_qec_lindblad_2026_12_27.json) (`NVIDIA RTX PRO 6000 Blackwell Server Edition MIG 2g.48gb`, `sm_120`, `PyTorch 2.13.0+cu130`).

### A. 6-Qubit (`64 x 64`) Rydberg-Chain Lindblad Evolution (`T = 2.0`, Decay + Dephasing)

| Integrator & Precision | Wall Time | Trace Err `|Tr(rho) - 1|` | Hermiticity Err | Min Eigenvalue `lambda_min` | Neg Eigenvalue Mass | Frobenius Err vs `RK4 fp64` |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: |
| `rk4_fp64_ref` (`dt=0.005`) | `730 ms` | `0.0` | `0.0` | `+1.31e-7` | `0.0` | `0.0` |
| `rk4_fp32_ieee` (`dt=0.005`) | `764 ms` | `2.52e-7` | `0.0` | `+1.31e-7` | `0.0` | `1.84e-7` |
| `rk4_tf32` (`dt=0.005`) | `565 ms` | `4.34e-4` | `0.0` | `+1.31e-7` | `0.0` | `2.95e-4` (`1,600x`) |
| `rk4_fp16` (`dt=0.005`) | `680 ms` | `8.86e-4` | `0.0` | **`-5.85e-8`** | `5.85e-8` | `1.58e-3` |
| `rk4_bf16` (`dt=0.005`) | `671 ms` | `6.38e-3` | `0.0` | **`-7.74e-4`** | `8.66e-4` | `2.63e-2` (`142,368x`) |
| `euler_fp64` (`dt=0.005`) | `121 ms` | `2.22e-16` | `0.0` | **`-5.64e-5`** | `5.64e-5` | `3.39e-2` |
| `euler_fp64` (`dt=0.020`) | `30 ms` | **`4.44e-16` (passes)** | `0.0` | **`-2,620.6`** | **`2,664.1`** | **`3,706.2`** |
| `kraus_cptp_fp32` (`dt=0.005`) | **`162 ms` (`4.7x` faster)** | `3.37e-8` | `1.49e-6` | **`+1.33e-7`** | **`0.0`** | `2.24e-3` |
| `kraus_cptp_bf16` (`dt=0.005`) | `135 ms` | `2.32e-3` | **`4.97e-2`** | **`-6.61e-3`** | `1.65e-2` | `2.87e-1` |

Forward Euler at `dt = 0.020` preserves `Tr(rho) = 1` to `4.44e-16` while its density-matrix eigenvalues explode to `-2,620.6`, demonstrating why checking trace conservation without `lambda_min(rho) >= 0` misses catastrophic unphysical states. The Kraus CPTP channel in `fp32` runs `4.7x` faster than `RK4 fp32` with zero negative probability, whereas casting even the Kraus form to `bf16` breaks both Hermiticity (`0.050`) and positivity (`-6.61e-3`).

### B. Neutral-Atom Erasure-Aware vs Erasure-Blind QEC Decoding (`200,000` Shots on Blackwell `sm_120`)

Under neutral-atom erasure bias (`p_erasure = 0.18`, unheralded `p_pauli = 0.008`), feeding hardware erasure flags into MAP decoding suppresses logical error rate `P_L` exponentially faster with distance `d`:

| Distance `d` | Erasure-Blind `P_L` | Erasure-Aware `P_L` | Logical Error Suppression |
| :---: | ---: | ---: | ---: |
| `3` | `2.71e-2` | `7.56e-3` | `3.59x` |
| `5` | `8.07e-3` | `6.95e-4` | `11.60x` |
| `7` | `2.68e-3` | `6.00e-5` | `44.58x` |
| `9` | `7.90e-4` | `7.50e-6` | **`105.33x`** |
| `11` | `2.60e-4` (`52/200k`) | **`0.0` (`0/200k`)** | **`> 52x` (zero observed errors)** |

---

## 9. Federated Clinical Non-IID Minority-Site Collapse & DP-SGD `bf16` Sensitivity Violations (`Blackwell sm_120`)

Raw JSON artifact: [benchmarks/artifacts/blackwell_sm120_wave8_fed_clinical_2026_12_27.json](artifacts/blackwell_sm120_wave8_fed_clinical_2026_12_27.json) (`NVIDIA RTX PRO 6000 Blackwell Server Edition MIG 2g.48gb`, `sm_120`, `PyTorch 2.13.0+cu130`).

### A. Multi-Hospital Non-IID Federated Risk Model (`3` Urban `n = 2,200` + `2` Specialty `n = 180`)

| Aggregation Strategy | Global AUROC | Urban AUROC Range | Worst-Site AUROC | Worst-Site ECE | Worst-Site Sens (`0.5`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Sample-weighted `FedAvg` | `0.6474` | `0.802 - 0.829` | **`0.4364`** (`specialty_2`) | **`0.2693`** | **`0.0541`** |
| Equal-site `FedAvg` | `0.7256` | `0.689 - 0.724` | **`0.6886`** (`+25.2` pts) | `0.2033` | **`0.1413`** |
| Equal-site `FedProx` (`mu = 0.25`) | `0.7221` | `0.686 - 0.722` | `0.6861` (`+25.0` pts) | **`0.1891`** (`-30%`) | `0.1196` |

### B. DP-SGD Per-Sample `L2` Clipping Precision Audit (`16,384` Gradients, `d = 1,024`, `C = 1.0`)

| Clipping Precision | Gradients Violating `||g_clip||_2 > C` | Max True `fp64` Clipped Norm | Effective Sensitivity Inflation | Batch Mean Rel `L2` Err |
| :--- | :---: | :---: | :---: | ---: |
| `fp64` | `0.00%` | `1.000000` | `1.000000x` | `2.31e-16` |
| `fp32` | **`0.00%`** | **`1.000000`** | **`1.000000x`** | `3.09e-7` |
| `fp16` | **`29.72%`** (`4,870 / 16,384`) | `1.000882` | `1.000882x` | `4.09e-4` |
| `bf16` | **`30.04%`** (`4,922 / 16,384`) | **`1.006493`** | **`1.006493x` (`+0.65%`)** | `3.42e-3` (`11,048x`) |

Under native `bf16` clipping, rounding the scaling factor `C / ||g||_2` upward causes `30.04%` of per-sample gradients to exceed the clipping bound `C = 1.0` by up to `+0.65%`, silently breaking the Gaussian mechanism `L2`-sensitivity bound assumed by `(\epsilon, \delta)` privacy accounting. Computing per-sample norms and clipping in `fp32` eliminates all `4,922` violations.

---

## 10. Differentiable PDE & Neural ODE Adjoint Gradient Horizon (`Blackwell sm_120`)

Raw JSON artifact: [benchmarks/artifacts/blackwell_sm120_wave9_adjoint_horizon_2026_12_27.json](artifacts/blackwell_sm120_wave9_adjoint_horizon_2026_12_27.json) (`NVIDIA RTX PRO 6000 Blackwell Server Edition MIG 2g.48gb`, `sm_120`, `PyTorch 2.13.0+cu130`).

### A. 1D Viscous Burgers PDE Unrolled Adjoint Gradient (`N = 128`, `nu = 0.015`, `dt = 0.002`)

Backpropagating through `T` explicit conservative-flux Burgers steps stays completely finite in all dtypes (zero `NaN` or `Inf`), yet reduced-precision roundoff compounds across reverse-mode steps until `bf16` initial-condition gradients point almost orthogonally to the true `fp64` adjoint and flip sign on over half of all spatial cells:

| Horizon `T` | Precision | Wall Time | `grad_u0` Rel `L2` Err | `grad_u0` Cosine Sim | `grad_u0` Sign Flips | `grad_nu` Rel Err |
| :---: | :--- | :---: | ---: | ---: | ---: | ---: |
| `T = 50` | `fp32` | `41.1 ms` | `3.09e-7` | `1.000000` | `0.0%` | `8.21e-8` |
| `T = 50` | `fp16` | `42.5 ms` | `2.15e-2` | `0.999800` | `0.8%` | `1.12e-2` |
| `T = 50` | `bf16` | `41.2 ms` | `22.63%` | `0.974815` | `7.0%` | `7.40%` |
| `T = 150` | `fp32` | `126.1 ms` | `3.61e-7` | `1.000000` | `0.0%` | `8.54e-8` |
| `T = 150` | `bf16` | `126.3 ms` | **`51.10%`** | `0.885052` | `18.0%` | **`43.27%`** |
| `T = 300` | `fp32` | `228.3 ms` | `6.55e-7` | `1.000000` | `0.0%` | `3.96e-7` |
| `T = 300` | `bf16` | `228.0 ms` | **`77.18%`** | **`0.637061`** | **`30.5%`** | `39.40%` |
| `T = 500` | `fp64` | `486.2 ms` | `0.0` | `1.000000` | `0.0%` | `0.0` |
| `T = 500` | `fp32` | **`366.0 ms` (fastest)** | **`1.63e-6`** | **`1.000000`** | **`0.0%`** | **`8.73e-7`** |
| `T = 500` | `fp16` | `426.7 ms` | `14.21%` | `0.997059` | `1.6%` | `4.61%` |
| `T = 500` | `bf16` | `468.9 ms` (`1.28x` slower than `fp32`) | **`97.38%`** | **`0.231426`** | **`50.8%`** | `18.91%` |

### B. 64-Dim RK4 Neural ODE Adjoint Gradient (`fp64` vs `fp32_ieee` vs `TF32` vs `fp16` vs `bf16`)

| Horizon `T` | Precision | Wall Time | Param Grad Rel `L2` Err | Grad Cosine Sim | Grad Sign Flips |
| :---: | :--- | :---: | ---: | ---: | ---: |
| `T = 120` | `fp32_ieee` | `147.3 ms` | `5.61e-7` | `1.000000` | `0.0%` |
| `T = 120` | `tf32` | `136.9 ms` | `5.16e-4` (`919x`) | `1.000000` | `0.0%` |
| `T = 120` | `fp16` | `115.0 ms` | `6.23e-3` | `0.999981` | `0.0%` |
| `T = 120` | `bf16` | `125.3 ms` | `8.39%` | `0.997359` | `0.7%` |
| `T = 240` | `fp64` | `231.8 ms` | `0.0` | `1.000000` | `0.0%` |
| `T = 240` | `fp32_ieee` | `321.1 ms` | `8.32e-7` | `1.000000` | `0.0%` |
| `T = 240` | `tf32` | `233.2 ms` | `7.14e-4` (`858x`) | `1.000000` | `0.0%` |
| `T = 240` | `fp16` | `226.7 ms` | `1.00%` | `0.999950` | `0.0%` |
| `T = 240` | `bf16` | `234.3 ms` | **`30.14%`** | **`0.972486`** | `1.1%` |

In both unrolled PDE and RK4 Neural ODE adjoints, `bf16` produces completely finite loss curves while silently corrupting reverse-mode gradients (reaching `50.8%` sign flips on 500-step Burgers and `30.1%` parameter-gradient error on 240-step Neural ODE) without delivering any wall-time advantage over `fp32` on Blackwell `sm_120`.
