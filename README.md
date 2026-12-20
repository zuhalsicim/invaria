# Invaria

[![CI](https://github.com/zuhalsicim/invaria/actions/workflows/ci.yml/badge.svg)](https://github.com/zuhalsicim/invaria/actions/workflows/ci.yml)
[![Live WASM Playground](https://img.shields.io/badge/live%20playground-CPython%20%2B%20NumPy%20WASM-0284c7.svg)](https://zuhalsicimkaradavut.com/invaria/)
[![Release v1.0.0](https://img.shields.io/badge/release-v1.0.0-10b981.svg)](https://github.com/zuhalsicim/invaria/releases/tag/v1.0.0)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://www.python.org/downloads/)
[![Typed: PEP 561](https://img.shields.io/badge/typing-PEP%20561%20strict-blue.svg)](src/invaria/py.typed)
[![License: MIT](https://img.shields.io/badge/License-MIT-slate.svg)](LICENSE)

**Try Live in Browser (Zero Install, Real CPython 3.12 + NumPy + SQLite in WebAssembly):** https://zuhalsicimkaradavut.com/invaria/

Invaria (`v1.0.0`) is a unified scientific, numerical, physical, biomolecular, statistical, and agent verification control plane. It consolidates 26 standalone domain audit tools and reproducibility harnesses into one typed Python library, zero-install Pyodide WebAssembly browser playground, zero-friction CLI, crash-resumable runner, multi-tenant hash-chained audit ledger, interactive FastAPI Mission Control Web UI, Model Context Protocol (MCP) server, and GitHub Action.

## Live Browser Playground (Zero Install via Pyodide WebAssembly)

Open https://zuhalsicimkaradavut.com/invaria/ to run all 15 verification gates directly inside your browser with zero local setup:

- **Real in-browser Python execution:** loads `invaria-1.0.0-py3-none-any.whl` onto CPython 3.12, NumPy, Pydantic, PyYAML, and SQLite compiled to WebAssembly, with instant `0 ms` precomputed telemetry while the WASM kernel boots.
- **Interactive Single-Gate Playground:** pick any of the 15 gates, inspect what silent bug it catches, toggle passing and buggy presets, edit JSON parameters freely, and get live verdicts, remediation advice, exact metrics, and copyable `invaria.check(...)` snippets.
- **Custom `invaria.toml` Manifest Runner:** edit a declarative TOML manifest in the browser, run `tomllib.loads` + `SuiteManifest` + `SqliteAuditLedger` SHA-256 hash chaining live in WebAssembly, and export SARIF 2.1.0 or Markdown reports.

To build and preview the static playground locally:

```bash
python scripts/build_web.py
python -m http.server 8080 --directory web/dist
```

## Why Standard Tests and Aggregate Metrics Miss Silent Domain Bugs

Unit tests on happy-path inputs and top-line metrics (`RMSE`, `MAE`, average benchmark accuracy) regularly pass when underlying mathematical or physical invariants fail:

- **Numerical precision:** `float32` state accumulators drop small climate or PDE updates once increments fall below half an ULP of a large baseline offset, and low-bit quantization collapses candidate rankings while keeping aggregate `RMSE` low.
- **Physics and simulation:** neural thermal surrogates violate global energy balance at domain walls, explicit `2000 Hz` spring-damper hubs cross multi-beam Gershgorin stability limits even when every individual beam passes pairwise tests, and full-history battery trendlines mask recent knee-point fade.
- **Biology and medical imaging:** structure pipelines emit mirror-image D-amino acids or 0-based pocket indices that distance matrices miss, 3D networks drift under `SO(3)` rotations, and sparse CT reconstructions hallucinate features or overfit noise below Morozov's discrepancy floor.
- **Statistics and evaluation:** small unpaired benchmark diffs promote random noise, underpowered suites claim non-regression without adequate sample power, and correlated LLM-judge rubrics inflate confidence bounds when treated as independent coin flips.
- **Agent and data safety:** restricted Python sandboxes normalize `-0.0` to `+0.0` or turn `NaN` inside lists into `None`, redaction pipelines lose `[PII_*]` tokens during model roundtrips, and compressed text-to-SQL models shift query result sets (`>` versus `>=`) while remaining syntactically valid.

Invaria turns those domain checks into deterministic release gates that emit four calibrated verdicts:

- `PASS`: invariant holds within tolerance.
- `HOLD`: borderline effect or rescued at runtime by an exact solver fallback.
- `INSUFFICIENT_POWER`: sample size or observation window is too small to prove non-regression.
- `FAIL`: domain invariant violated, with measured values and concrete remediation steps.

## 30-Second Quickstart

### Install (`v1.0.0` Release Wheel or Editable Source)

```bash
# Direct one-line install from the v1.0.0 GitHub Release wheel
pip install https://github.com/zuhalsicim/invaria/releases/download/v1.0.0/invaria-1.0.0-py3-none-any.whl

# Or install from a local clone with API, Postgres, and development extras
pip install -e ".[dev,api,postgres]"
```

### Three-Line Python API

```python
import invaria

report = invaria.check("precision.float32_stagnation", base_offset=288.15)
print(report.verdict.value, report.summary)
```

You can also list registered gates, run built-in 5-domain demos, or execute declarative `invaria.toml` suites directly from Python:

```python
import invaria

precision_gates = invaria.gates(domain="precision")
demo_report = invaria.demo("passing")
suite_report = invaria.run("examples/invaria.toml", checkpoint_file=".invaria/ckpt.jsonl")
```

### Zero-Friction Command-Line Interface

```bash
# Show the interactive command overview
invaria
python -m invaria

# Run an end-to-end self-diagnostic across all 15 gates, checkpoints, and SQLite WAL (< 250 ms)
invaria doctor

# Explain all 15 gates in plain English, or inspect one gate (supports substring and typo hints)
invaria explain
invaria explain float32_stagnation

# Generate a well-commented invaria.toml manifest (minimal = 5 gates, full = all 15 gates)
invaria init --preset minimal --output invaria.toml

# Run the manifest with O(1) crash-resumable JSONL checkpointing or emit SARIF 2.1.0
invaria run invaria.toml --checkpoint .invaria/checkpoints.jsonl
invaria run invaria.toml --format sarif --output invaria.sarif

# Run built-in passing baseline or silent-bug failure showcase
invaria demo --mode passing
invaria demo --mode showcase_failures
```

## Architecture

```mermaid
flowchart LR
    Entry["Python API / Browser WASM / CLI / FastAPI / MCP / GitHub Action"] --> Runner["Crash-Resumable Runner (O(1) Fsynced Checkpoints)"]
    Runner --> Catalog["Plain-English Catalog & Typed Gate Registry (5 Packs, 15 Gates)"]
    Catalog --> P1["Precision Pack (IEEE-754, Krylov, Quantization)"]
    Catalog --> P2["Physics & Sim Pack (Conservation, 2000 Hz JBeam, Fade)"]
    Catalog --> P3["Bio & Imaging Pack (Stereochemistry, E(3), Morozov)"]
    Catalog --> P4["Stats & Eval Pack (Tango CI, Judge DEFF, Power)"]
    Catalog --> P5["Agent & Data Safety Pack (Sandbox Diff, PII, RAG/SQL)"]
    Runner --> Outputs["JSON / Markdown PR Summary / SARIF 2.1.0"]
    Runner --> Ledger["Tamper-Evident SHA-256 Audit Ledger (SQLite WAL & Postgres 16 RLS)"]
```

## Five Domain Packs (15 Verification Gates Unifying 26 Repositories)

| Pack | Gate ID | Invariant Checked | Unified Source Work |
| :--- | :--- | :--- | :--- |
| **Precision** | `precision.float32_stagnation` | Detects stagnant IEEE-754 `float32` updates against a large baseline offset and verifies shifted-origin recovery against `float64`. | `mixed-precision-stencils`, `Scientia-finita/physics`, `float32-explorable` |
| **Precision** | `precision.krylov_defect` | Measures true residual `\|\|b - Ax\|\|_2 / \|\|b\|\|_2` stagnation in `float32` conjugate-gradient solves versus mixed-precision defect correction. | `sciml-precision-audit`, `sciml-precision-workbench` |
| **Precision** | `precision.quantization_collapse` | Catches candidate ranking inversions (Spearman rho drop) and structural contact-map F1 collapse when aggregate `RMSE` stays below threshold. | `esm2-precision-audit`, `tunnel-taught` |
| **Physics & Sim** | `physics.thermal_conservation` | Verifies global energy balance (`q_in == q_out`) and cell PDE residuals, with automatic exact tridiagonal fallback when a surrogate violates conservation. | `cooling-surrogate`, `thermal-conservation-env`, `dynamics-release-gate` |
| **Physics & Sim** | `physics.jbeam_2000hz_stability` | Audits node-beam structural topology, `2000 Hz` explicit Verlet pairwise/coupled/Gershgorin bounds, and Hann-windowed FFT `>35 Hz` FFB wheel rattle. | `beamng-jbeam-stability-verifier` |
| **Physics & Sim** | `physics.degradation_window_drift` | Compares whole-history linear remaining-useful-life extrapolation against recent-window degradation slope to flag knee-point acceleration. | `battery-fade-explorer` |
| **Bio & Imaging** | `bio.structure_stereochemistry` | Enforces 1-based pocket residue bounds, paired-MSA row uniqueness, L-amino acid tetrahedral chiral volume sign, Engh-Huber bond lengths, and Kabsch seed stability. | `boltz-invariants-gate`, `verified-bio-ledger` |
| **Bio & Imaging** | `bio.e3_equivariance` | Tests 3D proper `SO(3)` rotation matrices (`det(R) = +1`) and `SE(3)` equivariance or invariance across coordinate transformations. | `mol-equivariant-pipeline`, `geo-med-vision` |
| **Bio & Imaging** | `bio.morozov_tomography` | Checks sparse reconstruction residual norm against the Morozov noise floor (`tau * sqrt(m) * sigma`) to catch hallucinations and noise overfitting. | `sparse-tomography-lab`, `differentiable-optics`, `inverse-uq-bench`, `geo-med-vision` |
| **Stats & Eval** | `stats.paired_release_gate` | Computes exact binomial sign-test p-values, Tango paired score confidence intervals, and trinomial power to return `PASS`, `HOLD`, `INSUFFICIENT_POWER`, or `FAIL`. | `release-gate`, `Scientia-finita/gate` |
| **Stats & Eval** | `stats.judge_cluster_audit` | Applies Rogan-Gladen misclassification correction and cluster-robust design-effect (`DEFF`) confidence bounds to grouped judge outcomes. | `ringtest-eval-audit`, `prime-verifiers` |
| **Stats & Eval** | `stats.sample_size_power` | Solves minimum paired question counts for target statistical power `(1 - beta)` at significance `alpha` and blocks underpowered benchmark claims. | `how-many-questions` |
| **Agent & Data Safety** | `safety.python_sandbox_diff` | Compares restricted sandbox outcomes against CPython semantics (signed `-0.0`, `NaN` containers, `bool`/`int` identity, exception types) with AST delta minimization. | `monty-diff-fuzz` |
| **Agent & Data Safety** | `safety.pii_masking_roundtrip` | Checks zero raw PII leakage in masked prompts alongside `[PII_*]` and `<PII_*>` placeholder roundtrip retention across model outputs. | `masking-roundtrip` |
| **Agent & Data Safety** | `safety.rag_sql_integrity` | Detects orphaned pipe-table chunks split from their Markdown headers and measures real SQLite query result-set drift under model compression. | `table-aware-chunking`, `retrieval-model-choice`, `sql-under-compression`, `Text-2-SQL` |

Runtime storage and execution also unify `resumable-eval` (crash-safe SHA-256 checksummed JSONL step checkpointing), `tenant-guard` (PostgreSQL 16 `FORCE ROW LEVEL SECURITY` tenant isolation), and `verified-bio-ledger` (tamper-evident SHA-256 hash chaining).

## FastAPI Mission Control Web UI & REST API

```bash
invaria serve --host 127.0.0.1 --port 8000
```

Open `http://127.0.0.1:8000/` for the interactive Mission Control Web UI featuring:

- **4-state verdict legend** (`PASS`, `HOLD`, `INSUFFICIENT_POWER`, `FAIL`) and instant **domain filter pills**.
- **Interactive Single-Gate Playground** with plain-English failure explanations, one-click passing and buggy presets, live JSON parameter editing, metrics inspection, and remediation guidance.
- **Tenant-isolated SHA-256 audit ledger viewer**, SARIF 2.1.0 export, and Markdown report copy.

REST endpoints (with `X-Tenant-ID` isolation and W3C `traceparent` propagation):

- `GET /healthz` and `GET /metrics` (Prometheus text exposition)
- `GET /v1/gates` and `GET /v1/gates/{gate_name}` (plain-English catalog metadata and presets)
- `POST /v1/gates/{gate_name}/run` (execute one gate directly with JSON parameters)
- `POST /v1/verify` (execute a multi-gate `SuiteManifest` and append to the tenant ledger)
- `POST /v1/demo/{mode}` (`passing` or `showcase_failures`)
- `GET /v1/runs`, `GET /v1/runs/{run_id}`, and `GET /v1/runs/{run_id}/sarif`

## Model Context Protocol (MCP) Server

Expose all 15 gates and plain-English parameter guides to MCP-compatible coding and scientific agents over JSON-RPC 2.0 `stdio`:

```bash
invaria mcp
```

Tools exposed: `list_gates`, `explain_gate`, `run_gate`, `run_demo_suite`, and `audit_manifest_toml`.

## Multi-Tenant Audit Ledger & PostgreSQL 16 Row-Level Security

Every persisted suite run records `prev_hash` and `entry_hash = sha256(prev_hash | tenant_id | run_id | canonical_report_json)` so out-of-band row tampering fails `ledger.verify_chain(tenant_id)`. Local deployments run on SQLite in WAL mode (`synchronous=NORMAL`, `busy_timeout=5000`). For multi-tenant server deployments, `sql/001_audit_ledger_rls.sql` configures PostgreSQL 16 `ENABLE ROW LEVEL SECURITY` and `FORCE ROW LEVEL SECURITY` keyed on `current_setting('app.tenant_id', true)`:

```bash
docker compose up --build
```

## GitHub Action

```yaml
- name: Run Invaria Verification Suite
  uses: zuhalsicim/invaria@v1.0.0
  with:
    manifest: examples/invaria.toml
    format: sarif
    sarif-output: invaria-results.sarif
```

## Verification & Development

```bash
ruff check .
ruff format --check .
mypy src
python scripts/build_web.py
pytest -v
```

## License

MIT License. See [LICENSE](LICENSE).
