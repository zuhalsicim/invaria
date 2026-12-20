# Invaria

Invaria is a Python and NumPy package of 15 deterministic checks for numerical, physical, stereochemical, statistical, and SQL or sandbox failures that stay hidden when aggregate metrics pass. A solver or quantized model can post low root-mean-square error while losing small state updates to float32 rounding, violating heat conservation at domain boundaries, flipping L-amino acid chirality, or marking a 20-question evaluation green without enough statistical power.

- Interactive note (runs CPython 3.12 and NumPy in WebAssembly): https://zuhalsicimkaradavut.com/invaria/
- Hugging Face Space mirror: https://huggingface.co/spaces/ZuhalSicim/invaria
- Python wheel (`v1.0.1` on GitHub Releases): https://github.com/zuhalsicim/invaria/releases/tag/v1.0.1
- Companion Zenodo note: https://doi.org/10.5281/zenodo.24952062

## Fifteen checks across five domains

| Domain | Check | Silent failure caught | Mechanism |
| :--- | :--- | :--- | :--- |
| **Precision** | `precision.float32_stagnation` | Small per-step increments disappear on a large float32 state baseline (such as micro-kelvin warming on 288.15 K). | Measures the fraction of updates smaller than half a ULP that round back to the baseline and compares against shifted-origin accumulation in float64. |
| **Precision** | `precision.krylov_defect` | A float32 Conjugate Gradient solve reports internal convergence while its true residual stalls on a large background field. | Evaluates the float64 relative residual `\|\|b - Ax\|\|_2 / \|\|b\|\|_2` and tests whether one mixed-precision defect-correction step restores convergence. |
| **Precision** | `precision.quantization_collapse` | Reduced-precision outputs keep aggregate RMSE low while inverting candidate rankings or dropping long-range contacts. | Computes tie-adjusted Spearman rank correlation and optional binary contact-map F1 drop alongside scalar RMSE. |
| **Physics & Simulation** | `physics.thermal_conservation` | A neural or quantized thermal surrogate posts low interior temperature MAE while creating or destroying net boundary heat flux. | Audits global boundary energy balance (`q_in` versus `q_out` plus internal heat sources) and per-cell finite-volume PDE residuals, with an optional exact tridiagonal solver fallback. |
| **Physics & Simulation** | `physics.jbeam_2000hz_stability` | Individual spring-damper beams pass pairwise limits while a multi-spoke hub blows up under 2000 Hz explicit Verlet integration. | Checks coupled nodal stiffness against Gershgorin stability bounds at `dt = 0.0005 s` and inspects Hann-windowed steering torque spectra above 35 Hz. |
| **Physics & Simulation** | `physics.degradation_window_drift` | A whole-history linear fit masks a late knee-point capacity drop and overestimates remaining useful life. | Compares full-history linear end-of-life extrapolation against a trailing-window degradation slope. |
| **Biomolecular Geometry** | `bio.structure_stereochemistry` | Predicted protein coordinates pass distance-matrix checks while emitting mirror-image D-amino acids or 0-based pocket indices. | Verifies 1-based pocket bounds, paired-MSA row uniqueness, signed tetrahedral chiral volume around `CA`, Engh-Huber backbone bond lengths, and Kabsch-aligned seed stability. |
| **Biomolecular Geometry** | `bio.e3_equivariance` | A 3D molecular or medical-imaging network learns axis-aligned shortcuts that drift when inputs rotate in space. | Checks `3x3` orthogonality with `det(R) = +1` (`SO(3)`) and measures prediction discrepancy across rotated and translated coordinates. |
| **Biomolecular Geometry** | `bio.morozov_tomography` | Sparse tomographic or optical reconstructions hallucinate sharp features that disagree with sensor rays or overfit detector noise. | Compares the forward-projected residual norm `\|\|A x_hat - y\|\|_2` against the Morozov discrepancy floor `tau * sqrt(m) * sigma`. |
| **Statistical Power** | `stats.paired_release_gate` | Small unpaired benchmark gains ship random noise or hide paired item regressions. | Computes exact binomial sign-test p-values, Tango paired score confidence intervals, and trinomial power on `(wins, losses, ties)`. |
| **Statistical Power** | `stats.judge_cluster_audit` | Correlated multi-rubric LLM-judge scores and imperfect judge sensitivity produce overconfident pass rates. | Applies Rogan-Gladen sensitivity/specificity correction with cluster-robust design-effect (`DEFF`) variance bounds. |
| **Statistical Power** | `stats.sample_size_power` | A small evaluation set is treated as proof of non-regression when it cannot detect the target accuracy drop. | Solves exact trinomial paired sample counts required to reach target power `(1 - beta)` at significance `alpha`. |
| **Sandbox & SQL Parity** | `safety.python_sandbox_diff` | Restricted execution sandboxes turn `-0.0` into `+0.0`, convert `NaN` in lists to `None`, or conflate `bool` and `int`. | Evaluates snippets against CPython reference semantics and minimizes failing inputs via AST delta debugging. |
| **Sandbox & SQL Parity** | `safety.pii_masking_roundtrip` | Redaction pipelines leak raw PII into prompts or lose `[PII_*]` placeholders during model roundtrips. | Checks masked prompts for literal and pattern PII leaks and measures placeholder retention in model outputs. |
| **Sandbox & SQL Parity** | `safety.rag_sql_integrity` | Fixed-window chunkers separate Markdown table rows from headers, or compressed text-to-SQL models shift boundary predicates (`>` versus `>=`). | Audits pipe-table chunks for missing headers and compares read-only SQLite result sets between reference and candidate SQL queries. |

## Four outcomes instead of binary pass or fail

- `PASS` (CLI exit `0`): the measured invariant holds within configured tolerances.
- `HOLD` (CLI exit `2`): a borderline practical effect size appeared, or a runtime fallback to an exact solver repaired a surrogate conservation breach.
- `INSUFFICIENT_POWER` (CLI exit `2`): the paired sample size or observation window is too small to detect the target regression size at the requested power.
- `FAIL` (CLI exit `2`): the invariant failed, with measured drift, the violated threshold, and a concrete fix note.

## Install and Python usage

Install the pure-Python wheel directly from GitHub Releases, or install from a local clone with optional server and PostgreSQL extras:

```bash
pip install https://github.com/zuhalsicim/invaria/releases/download/v1.0.1/invaria-1.0.1-py3-none-any.whl

# Local editable install with FastAPI, PostgreSQL, and test dependencies
pip install -e ".[dev,api,postgres]"
```

Run a single check in Python:

```python
import invaria

report = invaria.check("precision.float32_stagnation", base_offset=288.15)
print(report.verdict.value, report.summary)
```

List checks by domain or run a multi-check `invaria.toml` manifest with crash-resumable JSONL checkpoints:

```python
import invaria

precision_checks = invaria.gates(domain="precision")
suite_report = invaria.run("examples/invaria.toml", checkpoint_file=".invaria/ckpt.jsonl")
```

## Command-line interface

```bash
# Generate a commented invaria.toml manifest (minimal = 5 checks, full = all 15 checks)
invaria init --preset minimal --output invaria.toml

# Read plain-English notes, parameter defaults, and snippets for all 15 checks or one check
invaria explain
invaria explain float32_stagnation

# Execute a manifest and emit Markdown, JSON, or SARIF 2.1.0
invaria run invaria.toml
invaria run invaria.toml --format sarif --output invaria.sarif

# Run a local self-check across all 15 checks, checkpoint recovery, and SQLite hash chaining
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
  uses: zuhalsicim/invaria@v1.0.1
  with:
    manifest: examples/invaria.toml
    format: sarif
    sarif-output: invaria-results.sarif
```

### Hash-chained run log and PostgreSQL Row-Level Security

Each recorded suite run stores `prev_hash` and `entry_hash = sha256(prev_hash | tenant_id | run_id | canonical_report_json)` so out-of-band edits to stored rows fail `ledger.verify_chain(tenant_id)`. Local runs use SQLite in WAL mode. For multi-tenant server deployments, `sql/001_audit_ledger_rls.sql` defines a PostgreSQL 16 table with `ENABLE ROW LEVEL SECURITY` and `FORCE ROW LEVEL SECURITY` scoped to `current_setting('app.tenant_id', true)`.

## Building the static WebAssembly note locally

`scripts/build_web.py` builds the pure-Python wheel, precomputes passing and failure outputs for all 15 checks into `web/dist/catalog.json`, and copies the static HTML, CSS, and Pyodide loader into `web/dist/`:

```bash
python scripts/build_web.py
python -m http.server 8080 --directory web/dist
```

## Scope and limits

- **Synthetic presets versus real inputs:** The built-in presets use small deterministic arrays and synthetic SQLite tables so every check finishes in a few milliseconds locally and inside WebAssembly. To audit a real solver, protein pipeline, or evaluation benchmark, pass your own measured state increments, residuals, atomic coordinates, or paired win/loss counts to `invaria.check(...)` or `invaria.toml`.
- **Domain calibration of thresholds:** Default tolerances (such as `0.02` relative thermal flux imbalance, `1.25` Morozov discrepancy factor, `0.80` target statistical power, or standard Engh-Huber bond lengths) are practical starting baselines rather than universal physical constants. Sensor noise floors, mesh resolutions, and assay variances still need calibration for each domain problem.
- **Necessary but not sufficient:** A `PASS` outcome confirms only the specific numerical, conservation, geometric, or statistical invariant checked; it does not certify full physical accuracy or clinical safety.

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
