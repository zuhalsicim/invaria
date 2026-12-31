# Invaria

<p>
  <a href="https://github.com/zuhalsicim/invaria/releases/latest"><img src="https://img.shields.io/github/v/release/zuhalsicim/invaria" alt="Latest Release"></a>
  <a href="https://zuhalsicimkaradavut.com/blackwell-atlas/"><img src="https://img.shields.io/badge/Interactive_Atlas-Blackwell_sm__120-0f766e" alt="Blackwell sm_120 Interactive Atlas"></a>
  <a href="https://invaria.zuhal.dev"><img src="https://img.shields.io/endpoint?url=https%3A%2F%2Finvaria.zuhal.dev%2Fbadge%2Fsilicon" alt="Cross-Silicon Atlas Live"></a>
  <a href="https://huggingface.co/spaces/ZuhalSicim/invaria-cross-silicon-h200"><img src="https://img.shields.io/badge/HF_Space-ZeroGPU_H200_Lab-f59e0b" alt="Hugging Face ZeroGPU H200 Space"></a>
  <a href="https://huggingface.co/datasets/ZuhalSicim/blackwell-sciml-precision-bench"><img src="https://img.shields.io/badge/HF_Dataset-11_Cross--Silicon_Waves-f59e0b" alt="Hugging Face Dataset"></a>
  <a href="https://zuhalsicimkaradavut.com/invaria/"><img src="https://img.shields.io/badge/Live%20Demo-invaria-1d4ed8" alt="Live Demo"></a>
  <a href="https://github.com/zuhalsicim/invaria/actions/workflows/ci.yml"><img src="https://github.com/zuhalsicim/invaria/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <a href="https://codecov.io/gh/zuhalsicim/invaria"><img src="https://codecov.io/gh/zuhalsicim/invaria/graph/badge.svg" alt="Codecov"></a>
  <a href="https://www.bestpractices.dev/projects/18920"><img src="https://www.bestpractices.dev/projects/18920/badge" alt="OpenSSF Best Practices"></a>
  <a href="https://doi.org/10.5281/zenodo.24952062"><img src="https://zenodo.org/badge/DOI/10.5281/zenodo.24952062.svg" alt="DOI"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache_2.0-1B6B73.svg" alt="License: Apache-2.0"></a>
  <a href="https://codespaces.new/zuhalsicim/invaria"><img src="https://img.shields.io/badge/Open_in-GitHub_Codespaces-black?logo=github" alt="Open in GitHub Codespaces"></a>
</p>

[![M8ven Score](https://m8ven.ai/badge/mcp/zuhalsicim-invaria-fgyuzh?v=73f2ffa3b368f13629cfba8883f944d4)](https://m8ven.ai/mcp/zuhalsicim-invaria-fgyuzh?s=readme)

<p align="center">
  <a href="https://zuhalsicimkaradavut.com/blackwell-atlas/"><img src="docs/invaria-hero.png" alt="Invaria v1.3.0: domain invariants, SimulationDAG, TF32/bf16 adjoint audits, and live Blackwell sm_120 Atlas" width="100%"></a>
</p>

Invaria is a lightweight Python and NumPy verification library (`numpy`, `pydantic`, and `PyYAML` only) that catches silent numerical, physical, geometric, optical, quantum, stereochemical, statistical, and SQL or sandbox failures that stay hidden when aggregate metrics pass. A solver, surrogate, or evaluation run can post low root-mean-square error while flipping `50.8%` of reverse-mode `bf16` PDE gradients, losing sub-ULP float32 state increments, violating heat or Hamiltonian conservation, breaking Lindblad density positivity, or marking a small benchmark green without statistical power.

- Interactive **Blackwell `sm_120` Precision Atlas** (7 live domains, zero install): https://zuhalsicimkaradavut.com/blackwell-atlas/
- Public raw GPU benchmark dataset (all 9 Blackwell waves): https://huggingface.co/datasets/ZuhalSicim/blackwell-sciml-precision-bench
- Interactive browser studio (runs CPython 3.12 and NumPy in WebAssembly): https://zuhalsicimkaradavut.com/invaria/
- Pure-Python wheel (`v1.3.0` on GitHub Releases): https://github.com/zuhalsicim/invaria/releases/tag/v1.3.0
- Companion Zenodo note: https://doi.org/10.5281/zenodo.24952062

```bash
pip install https://github.com/zuhalsicim/invaria/releases/download/v1.3.0/invaria-1.3.0-py3-none-any.whl
invaria demo --mode coupled
```

## What it is for

1. **Catching silent float32 and quantized surrogate failures before long cluster runs:** Audit mixed-precision PDE stencils, Krylov solvers, neural thermal surrogates, 2000 Hz Verlet structural graphs, and symplectic rollouts for sub-ULP stagnation, non-associative reduction drift, boundary flux breaches, and secular energy drift before committing multi-day compute budgets.
2. **Auditing differentiable-physics custom `JVP`/`VJP` adjoints and Bayesian MCMC diagnostics:** Verify step-size-free bilinear adjoint duality `<JVP(v), u> = <v, VJP(u)>` across differentiable solver stages (separating transpose bugs from C0 kinks) and check `arviz.InferenceData` or `xarray.DataTree` chains for NUTS divergences, `E-BFMI < 0.30`, omitted observation noise, and exact rational Frechet-Boole interval bounds.
3. **Preventing underpowered AI and ML evaluation releases:** Replace noisy unpaired accuracy deltas with exact binomial sign tests, Tango paired confidence intervals, trinomial sample-size power bounds, Rogan-Gladen imperfect-judge bias correction, Kish cluster design effects (`DEFF`), and canonical SHA-256 train-to-test split-leakage checks.
4. **Gating CAD meshes, protein stereochemistry, wave optics, and SQL or sandbox parity in CI:** Check half-edge watertight topology, 15-axis OBB clearance, Whitney peg-insertion jamming margins, FFT Nyquist phase-chirp limits, quantum density-matrix positivity, L-peptide chirality, restricted Python sandbox semantics (`-0.0`, `NaN`, `bool` versus `int`), PII placeholder roundtrips, and read-only SQLite execution parity on every pull request.

## How Invaria compares to existing tools

| Capability | `pytest.approx` and scalar RMSE thresholds | Tabular schema validators (`Pandera`, `Great Expectations`) | Framework-locked ML evaluation harnesses | Binary pass/fail test runners | Invaria (`v1.3.0`) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Catches sub-ULP float32 stagnation, conservation breaches, and rank collapse when RMSE passes | No | No | No | No | Yes (22 domain invariants) |
| Zero-dependency duck-typed ingestion for PyTorch, JAX, Warp DLPack, Array API, `xarray`, and Arrow PyCapsule | Manual NumPy conversion | DataFrame-centric | Locks heavy runtime stack | N/A | Yes (`numpy`, `pydantic`, `PyYAML` only) |
| Four calibrated outcomes (`PASS`, `HOLD`, `INSUFFICIENT_POWER`, `FAIL`) | Binary assertion | Binary schema error | Summary table without power gate | Binary exit status | Yes (separates rescued and underpowered runs) |
| Exact rational `L D L^T` sum-of-squares certificates to Lean 4 and `physdeck.trace.v1` permalinks | No | No | No | No | Yes (`invaria.adapters.cps` and VeriCore C11 FFI) |
| Runs identically in CPython CLI, GitHub Actions SARIF 2.1.0, MCP `stdio`, and browser WebAssembly | Local Python only | Server or local Python | Server Python | Local or CI | Yes (pure-Python wheel + Pyodide studio) |

## Drop into PyTorch, JAX, Warp, PyMC, Apache Arrow, or GitHub Actions in 3 lines

### Python tensors and Arrow columns (`invaria.check`)

Pass Python lists, NumPy arrays, PyTorch CUDA tensors, JAX or NVIDIA Warp DLPack buffers, Python Array API tensors, `xarray.DataArray`, or Apache Arrow PyCapsule (`__arrow_c_array__`) columns directly without installing extra adapter packages:

```python
import invaria

report = invaria.check("precision.float32_stagnation", base_offset=288.15)
print(report.verdict.value, report.to_physdeck_permalink())
```

### Differentiable simulators and Bayesian posteriors (`invaria.adapters`)

```python
from invaria.adapters.cps import certify_polynomial_lyapunov
from invaria.adapters.pymc import audit_inference_data
from invaria.adapters.tesseract import audit_tesseract_pipeline

adj_report = audit_tesseract_pipeline(stages=[flux_stage], x0=state_f64)
mcmc_report = audit_inference_data(idata)
lyap_cert = certify_polynomial_lyapunov([[2, 1], [1, 3]], [[4, 1], [1, 2]])
```

### GitHub Actions (SARIF 2.1.0)

```yaml
- name: Run Invaria checks
  uses: zuhalsicim/invaria@v1.3.0
  with:
    manifest: examples/invaria.toml
    format: sarif
    sarif-output: invaria-results.sarif
```

## Twenty-two checks across six domains

| Domain | Check | Silent failure caught | Mechanism |
| :--- | :--- | :--- | :--- |
| **Precision** | `precision.float32_stagnation` | Small per-step increments disappear on a large float32 state baseline (such as micro-kelvin warming on 288.15 K). | Measures the fraction of updates smaller than half a ULP that round back to the baseline and compares against shifted-origin accumulation in float64. |
| **Precision** | `precision.krylov_defect` | A float32 Conjugate Gradient solve reports internal convergence while its true residual stalls on a large background field. | Evaluates the float64 relative residual `\|\|b - Ax\|\|_2 / \|\|b\|\|_2` and tests whether one mixed-precision defect-correction step restores convergence. |
| **Precision** | `precision.quantization_collapse` | Reduced-precision outputs keep aggregate RMSE low while inverting candidate rankings or dropping long-range contacts. | Computes tie-adjusted Spearman rank correlation and optional binary contact-map F1 drop alongside scalar RMSE. |
| **Precision** | `precision.reduction_determinism` | Batch-order shuffles and parallel tree reductions produce inconsistent float32 or bfloat16 totals on cancelling terms. | Compares sequential forward, reverse, pairwise tree, and permuted sums against Kahan-Babuska-Neumaier and float64 accumulation. |
| **Physics & Simulation** | `physics.thermal_conservation` | A neural or quantized thermal surrogate posts low interior temperature MAE while creating or destroying net boundary heat flux. | Audits global boundary energy balance (`q_in` versus `q_out` plus internal heat sources) and per-cell finite-volume PDE residuals, with an optional exact tridiagonal solver fallback. |
| **Physics & Simulation** | `physics.jbeam_2000hz_stability` | Individual spring-damper beams pass pairwise limits while a multi-spoke hub blows up under 2000 Hz explicit Verlet integration. | Checks coupled nodal stiffness against Gershgorin stability bounds at `dt = 0.0005 s` and inspects Hann-windowed steering torque spectra above 35 Hz. |
| **Physics & Simulation** | `physics.degradation_window_drift` | A whole-history linear fit masks a late knee-point capacity drop and overestimates remaining useful life. | Compares full-history linear end-of-life extrapolation against a trailing-window degradation slope. |
| **Physics & Simulation** | `physics.symplectic_energy` | Non-symplectic updates or stiff penalty contacts inject monotonic energy drift that hides inside short-rollout bounds. | Separates bounded shadow-Hamiltonian oscillation from normalized ordinary-least-squares secular energy slope per step. |
| **Geometry, Optics & Quantum** | `geometry.manifold_watertight` | CAD tessellators drop secondary solid shells, leave boundary cracks, or invert face normals while wireframes look intact. | Verifies half-edge `(u, v)` / `(v, u)` watertight pairing, connected component counts, Euler characteristic `chi = V - E + F`, and positive signed volume. |
| **Geometry, Optics & Quantum** | `geometry.oriented_aabb_clearance` | Unrotated world extents miss rotated box collisions, or lateral peg tilt causes frictional jamming despite geometric clearance. | Evaluates 15-axis 3D Separating Axis Theorem OBB clearance alongside inflated world AABBs and Whitney peg-insertion jamming margins. |
| **Geometry, Optics & Quantum** | `optics.nyquist_propagation` | FFT angular-spectrum propagation beyond `z_critical` wraps undersampled high-frequency phase chirps into ghost fringes. | Audits wavelength, grid pitch, aperture padding, propagation distance `z_critical`, and adjacent unwrapped phase steps `\|dphi\| <= pi`. |
| **Geometry, Optics & Quantum** | `quantum.cptp_trace_positivity` | Fixed-step master-equation solvers preserve `Tr(rho) = 1` while coherence overshoots create negative density eigenvalues. | Checks Hermiticity `\|\|rho - rho^dagger\|\|_F`, unit trace, minimum Hermitian eigenvalue `lambda_min >= -tol`, and physical purity `Tr(rho^2) <= 1 + tol`. |
| **Biomolecular Geometry** | `bio.structure_stereochemistry` | Predicted protein coordinates pass distance-matrix checks while emitting mirror-image D-amino acids or 0-based pocket indices. | Verifies 1-based pocket bounds, paired-MSA row uniqueness, signed tetrahedral chiral volume around `CA`, Engh-Huber backbone bond lengths, and Kabsch-aligned seed stability. |
| **Biomolecular Geometry** | `bio.e3_equivariance` | A 3D molecular or medical-imaging network learns axis-aligned shortcuts that drift when inputs rotate in space. | Checks `3x3` orthogonality with `det(R) = +1` (`SO(3)`) and measures prediction discrepancy across rotated and translated coordinates. |
| **Biomolecular Geometry** | `bio.morozov_tomography` | Sparse tomographic or optical reconstructions hallucinate sharp features that disagree with sensor rays or overfit detector noise. | Compares the forward-projected residual norm `\|\|A x_hat - y\|\|_2` against the Morozov discrepancy floor `tau * sqrt(m) * sigma`. |
| **Statistical Power** | `stats.paired_release_gate` | Small unpaired benchmark gains ship random noise or hide paired item regressions. | Computes exact binomial sign-test p-values, Tango paired score confidence intervals, and trinomial power on `(wins, losses, ties)`. |
| **Statistical Power** | `stats.judge_cluster_audit` | Correlated multi-rubric LLM-judge scores and imperfect judge sensitivity produce overconfident pass rates. | Applies Rogan-Gladen sensitivity/specificity correction with cluster-robust design-effect (`DEFF`) variance bounds. |
| **Statistical Power** | `stats.sample_size_power` | A small evaluation set is treated as proof of non-regression when it cannot detect the target accuracy drop. | Solves exact trinomial paired sample counts required to reach target power `(1 - beta)` at significance `alpha`. |
| **Statistical Power** | `stats.split_leakage` | In-context tabular splits collapse on constant-target context chunks (`0/0 -> NaN`) or leak duplicate rows into test sets. | Audits global and per-chunk `ptp(y_train) == 0` variance collapse plus canonical SHA-256 and `L_inf` near-duplicate train-to-test row leakage. |
| **Sandbox & SQL Parity** | `safety.python_sandbox_diff` | Restricted execution sandboxes turn `-0.0` into `+0.0`, convert `NaN` in lists to `None`, or conflate `bool` and `int`. | Evaluates snippets against CPython reference semantics and minimizes failing inputs via AST delta debugging. |
| **Sandbox & SQL Parity** | `safety.pii_masking_roundtrip` | Redaction pipelines leak raw PII into prompts or lose `[PII_*]` placeholders during model roundtrips. | Checks masked prompts for literal and pattern PII leaks and measures placeholder retention in model outputs. |
| **Sandbox & SQL Parity** | `safety.rag_sql_integrity` | Fixed-window chunkers separate Markdown table rows from headers, or compressed text-to-SQL models shift boundary predicates (`>` versus `>=`). | Audits pipe-table chunks for missing headers and compares read-only SQLite result sets between reference and candidate SQL queries. |

## Four outcomes

- `PASS` (CLI exit `0`): the measured invariant holds within configured tolerances.
- `HOLD` (CLI exit `2`): a borderline practical effect size appeared, a C0 kink was localized, or a runtime fallback to an exact solver repaired a surrogate conservation breach.
- `INSUFFICIENT_POWER` (CLI exit `2`): the paired sample size, rollout window, or Freivalds sample count is too small to rule out the target failure rate.
- `FAIL` (CLI exit `2`): the invariant failed, with measured drift, the violated threshold, and a concrete fix note.

## Ecosystem adapters (`invaria.adapters`)

- `invaria.adapters.tesseract`: `audit_tesseract_pipeline` checks `eps`-free bilinear adjoint duality `<JVP(v), u> = <v, VJP(u)>`, distinguishes broken custom VJPs from C0 kinks and float32 stagnation via Richardson central differences, and localizes faulty stages.
- `invaria.adapters.cps`: `certify_polynomial_lyapunov` runs square-root-free exact rational `L D L^T` sum-of-squares decomposition, emitting a constructive zero-`sorry` Lean 4 proof via `.emit_lean4()` or an exact rational counterexample witness via `.to_physdeck_trace()`.
- `invaria.adapters.pymc`: `audit_inference_data` (duck-typing `arviz.InferenceData` and `xarray.DataTree` for NUTS divergences, `E-BFMI < 0.3`, `mu` versus `posterior_predictive` observation-noise omission, and Frechet-Boole posterior consistency) and `audit_pytensor_rewrite`.
- `invaria.adapters.inspect_ai`: `audit_eval_pair` for paired evaluation logs and `audit_lean_submission` scanning comment-stripped `.lean` sources for `sorry`, `native_decide`, `@[extern]`, `@[implemented_by]`, `@[csimp]`, `ofReduceBool`, and `trustCompiler`.
- `invaria.adapters.eleuther`: `compare_lm_eval_samples` (exact Clopper-Pearson and Tango paired CIs without `0%`/`100%` zero-stderr collapse) and `audit_sae_forward_backward` (detached `AuxK` encoder gradients and non-power-of-two TopK masks).
- `invaria.adapters.fp_witness`: `audit_prover_witness` checking BF16/FP32 ULP distance, reduction sum parity, and exact `2^-k` Freivalds soundness bounds.
- `invaria.adapters.genesis` and `invaria.adapters.astera`: `audit_rollout`, `audit_ringtest_eval`, `audit_world_rollout`, and `audit_bio_design_batch`.
- `invaria.adapters.verifiers` and `invaria.adapters.vericore`: `make_finite_reward` (guaranteed-finite `[0.0, 1.0]` `NaN`-proof RL reward wrapper), `audit_arc_replay` (frame-0 contiguous SHA-256 chain check), `log_to_trackio`, `audit_gpu_suballoc`, and `run_vericore_pipeline`.

## Package architecture (`src/invaria/*`)

```text
src/invaria/
  core/
    array_io.py             Zero-copy Array API, DLPack, PyTorch, xarray, and Arrow PyCapsule coercion
    config.py               Pydantic v2 SuiteManifest and TOML parser
    models.py               Verdict, Finding, GateReport, SuiteReport, SARIF 2.1.0, and PhysDeckTrace v1
    registry.py             Extensible @register_gate decorator and fuzzy resolver
    runner.py               Crash-atomic O(1) JSONL checkpointed manifest runner
    catalog/                Per-domain plain-English specs, fixtures, and Python/TOML snippet renderers
  packs/
    precision/              stagnation, krylov, quantization, reduction
    physics_sim/            thermal, jbeam, degradation, symplectic
    geometry_quantum/       manifold, obb_clearance, optics, quantum
    bio_imaging/            stereochemistry, equivariance, tomography
    stats_eval/             paired_gate, judge_cluster, sample_power, split_leakage
    agent_data_safety/      sandbox_diff, pii_masking, rag_sql
  adapters/                 10 zero-dependency duck-typed framework and certificate adapters
  _vericore_bridge.py       Exact rational Frechet-Boole and LDL^T SOS kernel + VeriCore C11 FFI/CLI
  api/                      FastAPI routes, Prometheus metrics, W3C traceparent, and local HTML UI
  mcp/                      JSON-RPC 2.0 Model Context Protocol stdio server
  storage/                  Tamper-evident SHA-256 hash-chained SQLite WAL and PostgreSQL 16 RLS ledger
```

See [ARCHITECTURE.md](ARCHITECTURE.md) for the four-outcome state diagram, protocol coercion rules, C11 FFI bridge details, and steps to register a custom domain gate.

## CLI, MCP server, and RLS audit ledger

```bash
# Generate a commented invaria.toml manifest (minimal = 6 checks, full = all 22 checks)
invaria init --preset minimal --output invaria.toml

# Read plain-English notes, parameter defaults, and snippets for all 22 checks or one check
invaria explain
invaria explain nyquist_propagation

# Run the closed-loop coupled showcase (gate -> exact rational SOS/Frechet -> PhysDeckTrace v1)
invaria demo --mode coupled
invaria demo coupled --format physdeck --output coupled-trace.json

# Execute a manifest and emit Markdown, JSON, SARIF 2.1.0, or PhysDeckTrace v1
invaria run invaria.toml
invaria run invaria.toml --format sarif --output invaria.sarif

# Run a local self-check across all 22 checks, checkpoint recovery, and SQLite hash chaining
invaria doctor

# Expose list_gates, explain_gate, run_gate, run_demo_suite, and audit_manifest_toml over MCP stdio
invaria mcp

# Start the local FastAPI web interface and REST API
invaria serve --host 127.0.0.1 --port 8000
```

MCP `tools/list` includes explicit behavior annotations. Catalog tools (`list_gates`, `explain_gate`) only read metadata; execution tools (`run_gate`, `run_demo_suite`, `audit_manifest_toml`) are conservatively marked as potentially modifying or interacting with their environment and not guaranteed idempotent because registered plugins and optional VeriCore backends can execute outside the server. These annotations are hints, not a sandbox or authorization mechanism. The differential Python evaluator runs AST-validated code in-process; do not expose it as an untrusted multi-tenant code-execution service. See [SECURITY.md](SECURITY.md).

Each recorded suite run stores `prev_hash` and `entry_hash = sha256(prev_hash | tenant_id | run_id | canonical_report_json)` so out-of-band edits to stored rows fail `ledger.verify_chain(tenant_id)`. Local runs use SQLite in WAL mode; multi-tenant server deployments use `sql/001_audit_ledger_rls.sql` on PostgreSQL 16 with `ENABLE ROW LEVEL SECURITY` and `FORCE ROW LEVEL SECURITY` scoped to `current_setting('app.tenant_id', true)`.

## Runnable examples and benchmarks

```bash
python examples/01_quickstart_precision_and_physics.py
python examples/02_zero_copy_array_and_arrow_ingestion.py
python examples/03_tesseract_adjoint_jvp_vjp_audit.py
python examples/04_pymc_and_paired_eval_power.py
python examples/05_coupled_lyapunov_to_lean4_and_physdeck.py
python benchmarks/bench_gates.py
```

For live datacenter GPU verification benchmarks on `NVIDIA RTX PRO 6000 Blackwell` (`sm_120`) and Linux CUDA across `ESM-2` (`650M` to `15B`) plus 3D `ESMFold`, single-GPU `7B` to `32B` activation probing on three-valued `NULL` SQL tasks, `65,536`-environment CUDA contact safety shielding (`51.9M` env-steps/s) plus `Genesis #4190` batched thermal simulation (`1.06M` env-steps/s), and `31`-qubit (`32.0 GiB` single `complex128` tensor) CUDA statevectors plus `300,000`-shot `d = 3..11` rotated surface-code QEC curves, see [benchmarks/BLACKWELL_GPU_VERIFICATION_STUDY.md](benchmarks/BLACKWELL_GPU_VERIFICATION_STUDY.md) and [benchmarks/artifacts/blackwell_sm120_and_cuda_live.json](benchmarks/artifacts/blackwell_sm120_and_cuda_live.json).

For the companion cross-vendor **AMD Instinct MI300X (`gfx942`, CDNA3, ROCm 7.14)** baseline covering MFMA `fp32`/`fp16`/`bf16`/`fp8_e4m3fnuz` GEMM error, ROCm `cumsum` narrow-precision drop (`4080` vs. `4096`), `300 K` shifted-origin stencil absorption, `8.6x` Burgers adjoint error amplification, and D2Q9 LBM `bf16` static mass bias, see [benchmarks/MI300X_CDNA3_PRECISION_STUDY.md](benchmarks/MI300X_CDNA3_PRECISION_STUDY.md) and [benchmarks/artifacts/mi300x_cdna3_rocm714_2026_12_29.json](benchmarks/artifacts/mi300x_cdna3_rocm714_2026_12_29.json).

For the third-vendor **Tenstorrent Blackhole P150B (`Arch.BLACKHOLE`) & Wormhole N150** block-float (`BFP8_B`/`BFP4_B`) Tensix baseline, measuring the `10.4x`-`13.4x` `fp32_dest_acc_en` accuracy jump on `BFP8_B` matmul, the `1x16` shared-exponent outlier zero-flush cliff, unexpected `FP32` shifted-mean loss in `ttnn.softmax`/`ttnn.layer_norm`, Lindblad density positivity violations in `BFP8_B`/`BFP4_B`, and live silicon verification of `tt-metal#67315` and `#70817`, see [benchmarks/BLACKHOLE_P150B_PRECISION_STUDY.md](benchmarks/BLACKHOLE_P150B_PRECISION_STUDY.md) and [benchmarks/artifacts/tenstorrent_blackhole_p150b_2026_12_29.json](benchmarks/artifacts/tenstorrent_blackhole_p150b_2026_12_29.json).

For the offline/hardware **Tenstorrent Tensix (`BFP8_b` / `BFP4_b` / `BF16`)** precision audit (`benchmarks/tenstorrent_bfp_precision_audit.py`), **Harbor-format containerized benchmarks** ([benchmarks/harbor/README.md](benchmarks/harbor/README.md)) verified locally or in isolated **Daytona** sandboxes (`scripts/run_harbor_verify.py`), and zero-dependency **multi-provider API evaluation** (`scripts/eval_multi_provider.py` supporting Google AI Studio, Vertex AI, NVIDIA NIM, AMD Token Lab, Groq, Cerebras, SambaNova, and OpenRouter gated by `stats.paired_release_gate`):

```bash
python scripts/run_harbor_verify.py --backend local --mode both
python benchmarks/tenstorrent_bfp_precision_audit.py --backend simulate --compare-artifacts
python scripts/eval_multi_provider.py --baseline-provider mock-baseline --provider mock-candidate
```

## Scope and limits

- **Synthetic presets versus real inputs:** The built-in presets use small deterministic arrays and synthetic SQLite tables so every check finishes in a few milliseconds locally and inside WebAssembly. To audit a real solver, CAD export, wave-optics propagator, protein pipeline, or evaluation benchmark, pass your own measured arrays, meshes, density matrices, or evaluation logs to `invaria.check(...)`, `invaria.adapters`, or `invaria.toml`.
- **Domain calibration of thresholds:** Default tolerances (such as `0.02` relative thermal flux imbalance, `1.25` Morozov discrepancy factor, `0.80` target statistical power, or standard Engh-Huber bond lengths) are practical starting baselines rather than universal physical constants. Sensor noise floors, mesh resolutions, and assay variances still need calibration for each domain problem.
- **Necessary but not sufficient:** A `PASS` outcome confirms only the specific numerical, conservation, geometric, quantum, or statistical invariant checked; it does not certify full physical accuracy or clinical safety.

## Development checks

```bash
python scripts/check_spdx.py
ruff check .
ruff format --check .
mypy --strict src tests examples benchmarks scripts
python scripts/build_web.py
pytest -v
```

## Companion Blackwell `sm_120` Audit Repositories

Every finding in [benchmarks/BLACKWELL_GPU_VERIFICATION_STUDY.md](benchmarks/BLACKWELL_GPU_VERIFICATION_STUDY.md) and the interactive [Blackwell sm_120 Atlas](https://zuhalsicimkaradavut.com/blackwell-atlas/) is backed by standalone reproducible repositories:

- [volumetric-dose-audit](https://github.com/zuhalsicim/volumetric-dose-audit): 2D CPU & 3D `128^3` NVIDIA Warp / Blackwell light-sheet inverse optics (`bf16` silent micro-channel overcure despite `99.0%` IoU).
- [qec-lindblad-audit](https://github.com/zuhalsicim/qec-lindblad-audit): 6-qubit Rydberg Lindblad positivity collapse (`Tr(rho)=1` while `lambda_min=-2,620.6`) and `200,000`-shot neutral-atom erasure QEC.
- [causal-tipping-audit](https://github.com/zuhalsicim/causal-tipping-audit): `10,100`-trajectory Blackwell R-tipping ensemble, Kelvin CSD AUROC collapse, and `bf16` ULP-asymmetry causal reversal (`F=353.30`).
- [federated-clinical-audit](https://github.com/zuhalsicim/federated-clinical-audit): 5-hospital non-IID minority-site collapse and `16,384`-gradient DP-SGD `bf16` clipping violations (`30.04%`).
- [sql-rewrite-scorecard](https://github.com/zuhalsicim/sql-rewrite-scorecard): Lean 4 three-valued SQL `NULL` rewrite proofs, pre-commit hook, and GitHub Action.

If Invaria caught a silent numerical or conservation bug in your workflow, starring the repository helps other engineers find it.

## License

Apache License, Version 2.0. See [LICENSE](LICENSE) and [NOTICE](NOTICE).
