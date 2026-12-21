# Invaria

Invaria is a Python and NumPy package of 22 deterministic checks across 6 domains, plus zero-dependency duck-typed ecosystem adapters and an exact rational SOS/Frechet bridge, for numerical, physical, geometric, optical, quantum, stereochemical, statistical, and SQL or sandbox failures that stay hidden when aggregate metrics pass. A solver or quantized model can post low root-mean-square error while losing small state updates to float32 rounding, violating heat or Hamiltonian energy conservation, dropping CAD sub-meshes, aliasing Fresnel phase chirps, emitting negative density-matrix eigenvalues, flipping L-amino acid chirality, or marking a 20-question evaluation green without enough statistical power.

- Interactive note (runs CPython 3.12 and NumPy in WebAssembly): https://zuhalsicimkaradavut.com/invaria/
- Hugging Face Space mirror: https://huggingface.co/spaces/ZuhalSicim/invaria
- Python wheel (`v1.1.1` on GitHub Releases): https://github.com/zuhalsicim/invaria/releases/tag/v1.1.1
- Companion Zenodo note: https://doi.org/10.5281/zenodo.24952062

## Try in 10 seconds

1. **Zero install in your browser:** open https://zuhalsicimkaradavut.com/invaria/ to run all 22 checks in CPython 3.12 WebAssembly and inspect failure traces visually in PhysDeck (`#trace=`).
2. **One-line pure-Python wheel (`numpy`, `pydantic`, `PyYAML` only):**
   ```bash
   pip install https://github.com/zuhalsicim/invaria/releases/download/v1.1.1/invaria-1.1.1-py3-none-any.whl
   invaria demo --mode coupled
   ```
3. **Drop into PyTorch, JAX, Warp, PyMC, or Apache Arrow without extra dependencies:**
   ```python
   import invaria

   report = invaria.check("precision.float32_stagnation", base_offset=288.15)
   print(report.verdict.value, report.to_physdeck_permalink())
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

## Four outcomes instead of binary pass or fail

- `PASS` (CLI exit `0`): the measured invariant holds within configured tolerances.
- `HOLD` (CLI exit `2`): a borderline practical effect size appeared, a C0 kink was localized, or a runtime fallback to an exact solver repaired a surrogate conservation breach.
- `INSUFFICIENT_POWER` (CLI exit `2`): the paired sample size, rollout window, or Freivalds sample count is too small to rule out the target failure rate.
- `FAIL` (CLI exit `2`): the invariant failed, with measured drift, the violated threshold, and a concrete fix note.

## Install and Python usage

 Core dependencies are strictly limited to `numpy`, `pydantic`, and `PyYAML`. All tensor, tabular, and evaluation framework integrations use `typing.Protocol` duck-typing and zero-copy buffer inspection:

```bash
pip install https://github.com/zuhalsicim/invaria/releases/download/v1.1.1/invaria-1.1.1-py3-none-any.whl

# Local editable install with FastAPI, PostgreSQL, and test dependencies
pip install -e ".[dev,api,postgres]"
```

Pass Python lists, NumPy arrays, PyTorch GPU tensors (`.detach().cpu()`), DLPack arrays (`wp.array`, `jax.Array`), Python Array API (`__array_namespace__`) objects, `xarray.DataArray`, or Apache Arrow PyCapsule (`__arrow_c_array__`) columns directly into `invaria.check(...)`, and export any `GateReport` or `SuiteReport` to `physdeck.trace.v1`:

```python
import invaria

report = invaria.check("precision.float32_stagnation", base_offset=288.15)
print(report.verdict.value, report.summary)

trace = report.to_physdeck_trace("trace.json")
permalink = report.to_physdeck_permalink()
```

### Ecosystem adapters and exact rational certificates (`invaria.adapters`)

- `invaria.adapters.tesseract`: `audit_tesseract_pipeline` checks `eps`-free bilinear adjoint duality `<JVP(v), u> = <v, VJP(u)>`, distinguishes broken custom VJPs from C0 kinks and float32 stagnation via Richardson central differences, and localizes faulty stages.
- `invaria.adapters.cps`: `certify_polynomial_lyapunov` runs square-root-free exact rational `L D L^T` sum-of-squares decomposition, emitting a constructive zero-`sorry` Lean 4 proof via `.emit_lean4()` or an exact rational counterexample witness via `.to_physdeck_trace()`.
- `invaria.adapters.pymc`: `audit_inference_data` (duck-typing `arviz.InferenceData` and `xarray.DataTree` for NUTS divergences, `E-BFMI < 0.3`, `mu` vs `posterior_predictive` observation-noise omission, and Frechet-Boole posterior consistency) and `audit_pytensor_rewrite`.
- `invaria.adapters.inspect_ai`: `audit_eval_pair` for paired evaluation logs and `audit_lean_submission` scanning comment-stripped `.lean` sources for `sorry`, `native_decide`, `@[extern]`, `@[implemented_by]`, `@[csimp]`, `ofReduceBool`, and `trustCompiler`.
- `invaria.adapters.eleuther`: `compare_lm_eval_samples` (exact Clopper-Pearson + Tango paired CIs without `0%`/`100%` zero-stderr collapse) and `audit_sae_forward_backward` (detached `AuxK` encoder gradients and non-power-of-two TopK masks).
- `invaria.adapters.fp_witness`: `audit_prover_witness` checking BF16/FP32 ULP distance, reduction sum parity, and exact `2^-k` Freivalds soundness bounds.
- `invaria.adapters.genesis` & `invaria.adapters.astera`: `audit_rollout`, `audit_ringtest_eval`, `audit_world_rollout`, and `audit_bio_design_batch`.
- `invaria.adapters.verifiers`: `make_finite_reward` (guaranteed-finite `[0.0, 1.0]` `NaN`-proof RL reward wrapper), `audit_arc_replay` (frame-0 contiguous SHA-256 chain check), and `log_to_trackio`.

## Command-line interface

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

# Start the local FastAPI web interface and REST API
invaria serve --host 127.0.0.1 --port 8000
```

## MCP server, GitHub Action, and SHA-256 run log

### MCP server (`stdio`)

Expose `list_gates`, `explain_gate`, `run_gate`, `run_demo_suite`, and `audit_manifest_toml` over JSON-RPC 2.0 standard input/output:

```bash
invaria mcp
```

### GitHub Action (SARIF 2.1.0)

```yaml
- name: Run Invaria checks
  uses: zuhalsicim/invaria@v1.1.1
  with:
    manifest: examples/invaria.toml
    format: sarif
    sarif-output: invaria-results.sarif
```

### Hash-chained run log and PostgreSQL Row-Level Security

Each recorded suite run stores `prev_hash` and `entry_hash = sha256(prev_hash | tenant_id | run_id | canonical_report_json)` so out-of-band edits to stored rows fail `ledger.verify_chain(tenant_id)`. Local runs use SQLite in WAL mode. For multi-tenant server deployments, `sql/001_audit_ledger_rls.sql` defines a PostgreSQL 16 table with `ENABLE ROW LEVEL SECURITY` and `FORCE ROW LEVEL SECURITY` scoped to `current_setting('app.tenant_id', true)`.

## Building the static WebAssembly note locally

`scripts/build_web.py` builds the pure-Python wheel, precomputes passing, failure, and coupled outputs for all 22 checks into `web/dist/catalog.json`, and copies the static HTML, CSS, and Pyodide loader into `web/dist/`:

```bash
python scripts/build_web.py
python -m http.server 8080 --directory web/dist
```

## Scope and limits

- **Synthetic presets versus real inputs:** The built-in presets use small deterministic arrays and synthetic SQLite tables so every check finishes in a few milliseconds locally and inside WebAssembly. To audit a real solver, CAD export, wave-optics propagator, protein pipeline, or evaluation benchmark, pass your own measured arrays, meshes, density matrices, or evaluation logs to `invaria.check(...)`, `invaria.adapters`, or `invaria.toml`.
- **Domain calibration of thresholds:** Default tolerances (such as `0.02` relative thermal flux imbalance, `1.25` Morozov discrepancy factor, `0.80` target statistical power, or standard Engh-Huber bond lengths) are practical starting baselines rather than universal physical constants. Sensor noise floors, mesh resolutions, and assay variances still need calibration for each domain problem.
- **Necessary but not sufficient:** A `PASS` outcome confirms only the specific numerical, conservation, geometric, quantum, or statistical invariant checked; it does not certify full physical accuracy or clinical safety.

## Development checks

```bash
ruff check .
ruff format --check .
mypy src
mypy --strict scripts/build_web.py
python scripts/build_web.py
pytest -v
```

## License

MIT License. See [LICENSE](LICENSE).
