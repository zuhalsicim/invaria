# Invaria

[![CI](https://github.com/zuhalsicim/invaria/actions/workflows/ci.yml/badge.svg)](https://github.com/zuhalsicim/invaria/actions/workflows/ci.yml)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-slate.svg)](LICENSE)

Invaria is a unified scientific, numerical, physical, biomolecular, statistical, and agent verification control plane. It consolidates 26 standalone domain audit tools and reproducibility harnesses into one typed Python package, crash-resumable runner, multi-tenant hash-chained audit ledger, FastAPI Mission Control service, Model Context Protocol (MCP) server, and GitHub Action.

Standard test suites and aggregate error metrics (`RMSE`, `MAE`, top-line accuracy) routinely pass when underlying invariants fail: `float32` accumulation drops small climate stencil updates around a large offset, quantized thermal surrogates violate heat conservation, explicit `2000 Hz` spring-damper graphs cross their nodal Gershgorin stability limit, sparse tomographic reconstructions overfit noise past the Morozov discrepancy floor, or compressed text-to-SQL models alter query execution results. Invaria turns those domain checks into deterministic release gates that emit four-state calibrated verdicts (`PASS`, `HOLD`, `INSUFFICIENT_POWER`, `FAIL`) and SARIF 2.1.0 diagnostics.

## Architecture

```mermaid
flowchart LR
    Manifest["TOML Manifest / API / MCP / Action"] --> Runner["Crash-Resumable Runner (Atomic JSONL Checkpoints)"]
    Runner --> Registry["Typed Gate Registry (5 Packs, 15 Gates)"]
    Registry --> P1["Precision Pack (IEEE-754, Krylov, Quantization)"]
    Registry --> P2["Physics & Sim Pack (Conservation, 2000 Hz JBeam, Fade)"]
    Registry --> P3["Bio & Imaging Pack (Stereochemistry, E(3), Morozov)"]
    Registry --> P4["Stats & Eval Pack (Bootstrap CI, Judge ICC, Power)"]
    Registry --> P5["Agent & Data Safety Pack (Sandbox Diff, PII, RAG/SQL)"]
    Runner --> Outputs["JSON / Markdown PR Summary / SARIF 2.1.0"]
    Runner --> Ledger["Tamper-Evident SHA-256 Audit Ledger (SQLite & Postgres 16 RLS)"]
```

## Five Domain Packs (15 Verification Gates Unifying 26 Repositories)

| Pack | Gate ID | Invariant Checked | Unified Source Work |
| :--- | :--- | :--- | :--- |
| **Precision** | `precision.float32_stagnation` | Detects stagnant IEEE-754 `float32` updates against a large baseline offset and verifies shifted-origin recovery against `float64`. | `mixed-precision-stencils`, `Scientia-finita/physics`, `float32-explorable` |
| **Precision** | `precision.krylov_defect` | Measures true residual `\|\|b - Ax\|\|_2 / \|\|b\|\|_2` stagnation in `float32` conjugate-gradient / Krylov solves versus iterative `float64` refinement. | `sciml-precision-audit`, `sciml-precision-workbench` |
| **Precision** | `precision.quantization_collapse` | Catches candidate ranking inversions (Kendall tau drop) and structural contact-map F1 collapse when aggregate error metrics stay below threshold. | `esm2-precision-audit`, `tunnel-taught` |
| **Physics & Sim** | `physics.thermal_conservation` | Verifies global energy balance (`q_in == q_out + dE/dt`) and automatic fallback routing when a neural or quantized surrogate violates conservation. | `cooling-surrogate`, `thermal-conservation-env`, `dynamics-release-gate` |
| **Physics & Sim** | `physics.jbeam_2000hz_stability` | Audits node-beam structural topology, `2000 Hz` explicit Verlet pairwise/coupled/Gershgorin bounds, and Hann-windowed FFT `>35 Hz` FFB wheel rattle. | `beamng-jbeam-stability-verifier` |
| **Physics & Sim** | `physics.degradation_window_drift` | Compares whole-history linear remaining-useful-life extrapolation against recent-window degradation slope to flag knee-point acceleration. | `battery-fade-explorer` |
| **Bio & Imaging** | `bio.structure_stereochemistry` | Enforces 1-based pocket residue bounds, paired-MSA row uniqueness, L-amino acid tetrahedral chiral volume sign, steric clash limits, and deterministic coordinates. | `boltz-invariants-gate`, `verified-bio-ledger` |
| **Bio & Imaging** | `bio.e3_equivariance` | Tests 3D `SO(3)` rotation and translation equivariance / invariance and finite-difference versus analytical Jacobian consistency across batch dimensions. | `mol-equivariant-pipeline` |
| **Bio & Imaging** | `bio.morozov_tomography` | Checks sparse reconstruction residual norm against the Morozov noise floor (`tau * sqrt(m) * sigma`) to prevent noise overfitting or under-regularization. | `sparse-tomography-lab`, `differentiable-optics`, `inverse-uq-bench`, `geo-med-vision` |
| **Stats & Eval** | `stats.paired_release_gate` | Computes deterministic paired bootstrap confidence intervals and returns `PASS`, `HOLD`, `INSUFFICIENT_POWER`, or `FAIL` rather than noisy point-mean diffs. | `release-gate`, `Scientia-finita/gate` |
| **Stats & Eval** | `stats.judge_cluster_audit` | Audits intra-class correlation (`ICC`), design-effect inflation (`1 + (m - 1) * ICC`), effective sample size, and missing rubric criteria in clustered LLM-judge runs. | `ringtest-eval-audit`, `prime-verifiers` |
| **Stats & Eval** | `stats.sample_size_power` | Computes minimum paired/unpaired trial counts for target statistical power `(1 - beta)` at significance `alpha` and flags underpowered benchmark suites. | `how-many-questions` |
| **Agent & Data Safety** | `safety.python_sandbox_diff` | Compares restricted sandbox outcomes against CPython semantics (signed `-0.0`, `NaN` containers, `bool`/`int` identity, exception types) with AST delta minimization. | `monty-diff-fuzz` |
| **Agent & Data Safety** | `safety.pii_masking_roundtrip` | Checks zero raw PII leakage in masked prompts alongside `[PII_*]` / `<PII_*>` placeholder roundtrip retention across model outputs. | `masking-roundtrip` |
| **Agent & Data Safety** | `safety.rag_sql_integrity` | Detects orphaned pipe-table chunks split from their Markdown headers and measures real SQLite query result-set drift under model compression. | `table-aware-chunking`, `retrieval-model-choice`, `sql-under-compression`, `Text-2-SQL` |

Production runtime components also unify `resumable-eval` (crash-safe JSONL step checkpointing), `tenant-guard` (PostgreSQL 16 `FORCE ROW LEVEL SECURITY` tenant isolation), and `verified-bio-ledger` (tamper-evident SHA-256 hash chaining).

## Quickstart

### Installation

```bash
pip install -e ".[dev]"
```

### Command-Line Interface

```bash
# List all 15 registered verification gates and their domain packs
invaria list-gates

# Run a declarative TOML verification suite with crash-resumable checkpointing
invaria run examples/invaria.toml --checkpoint .invaria/checkpoints.jsonl --format markdown

# Emit SARIF 2.1.0 for GitHub Code Scanning
invaria run examples/invaria.toml --format sarif --output invaria.sarif

# Run built-in 15-gate synthetic suites (clean baseline or failure showcase)
invaria demo --mode passing --format markdown
invaria demo --mode showcase_failures --format json
```

### FastAPI Mission Control & Prometheus Metrics

```bash
invaria serve --host 127.0.0.1 --port 8000
```

Open `http://127.0.0.1:8000/` for the built-in Mission Control dashboard, or query the REST API directly with tenant isolation and W3C `traceparent` propagation:

- `GET /healthz` and `GET /metrics` (Prometheus text exposition)
- `GET /v1/gates`
- `POST /v1/verify` (headers: `X-Tenant-ID`, `traceparent`)
- `POST /v1/demo/{mode}` (`passing` or `showcase_failures`)
- `GET /v1/runs` and `GET /v1/runs/{run_id}` (strictly scoped to `X-Tenant-ID`)
- `GET /v1/runs/{run_id}/sarif`

### Model Context Protocol (MCP) Server

Expose all 15 gates to MCP-compatible coding and scientific agents over JSON-RPC 2.0 `stdio`:

```bash
invaria mcp
```

Tools exposed: `list_gates`, `run_gate`, `run_demo_suite`, and `audit_manifest_toml`.

### Multi-Tenant Audit Ledger & PostgreSQL 16 Row-Level Security

Every persisted suite run records `prev_hash` and `entry_hash = sha256(tenant_id | run_id | verdict | canonical_report_json | prev_hash)` so out-of-band row tampering fails `ledger.verify_chain(tenant_id)`. For multi-tenant deployments, `sql/001_audit_ledger_rls.sql` configures PostgreSQL 16 `ENABLE ROW LEVEL SECURITY` and `FORCE ROW LEVEL SECURITY` keyed on `current_setting('app.tenant_id', true)`:

```bash
docker compose up --build
```

### GitHub Action

```yaml
- name: Run Invaria Verification Suite
  uses: zuhalsicim/invaria@main
  with:
    manifest: examples/invaria.toml
    format: sarif
    sarif-output: invaria-results.sarif
```

## Verification & Development

The test suite covers all 15 domain gates, crash-resumable JSONL checkpoint recovery, 28 multi-tenant isolation and SHA-256 tamper-detection checks, FastAPI endpoints, MCP JSON-RPC 2.0 roundtrips, and CLI SARIF 2.1.0 validation (82 tests, `mypy --strict`).

```bash
ruff check .
ruff format --check .
mypy src
pytest -v
```

## License

MIT License. See [LICENSE](LICENSE).
