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
