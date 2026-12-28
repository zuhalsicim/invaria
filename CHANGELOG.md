# Changelog

All notable changes to Invaria are documented in this file.

## [1.3.0] - 2026-12-28

### Added
- Add content-addressed `SimulationDAG` (`invaria.core.dag`) with Kahn parallel wave scheduling, canonical `-0.0` digesting, `NaN`/`Inf` rejection, and per-node invariant blocking (`examples/06_simulation_dag_provenance_and_tf32_gate.py`).
- Add exact IEEE-754 `TF32` precision cliff audits (`invaria.packs.precision.tf32`) and differentiable adjoint gradient sign-flip / horizon audits (`invaria.packs.precision.adjoint`: `audit_adjoint_gradient`, `audit_adjoint_horizon_curve`).
- Publish live `NVIDIA RTX PRO 6000 Blackwell` (`sm_120`) Waves 3 through 9 in `benchmarks/BLACKWELL_GPU_VERIFICATION_STUDY.md`, interactive explorer at `https://zuhalsicimkaradavut.com/blackwell-atlas/`, and raw JSON dataset at `https://huggingface.co/datasets/ZuhalSicim/blackwell-sciml-precision-bench`.

### Fixed
- Name the missing packages (`fastapi`, `uvicorn`, `psycopg`) in the two install hints. The old hints named `invaria[...]`, and `invaria` on PyPI is a different project.
- Find near-duplicate rows that straddle a bucket edge in `stats.split_leakage` when `len(X_train) * len(X_test) > 50000`. The bucket lookup read only the test row's own bucket, so such a pair was missed and the gate could return `PASS`.

## [1.2.0] - 2026-12-21

### Changed
- Relicense package from MIT to `Apache-2.0` with `NOTICE` attribution and enforced 2-line SPDX headers across all Python, SQL, JavaScript, and CSS source files (`scripts/check_spdx.py`).
- Refactor all `>550`-line monoliths into focused `<500`-line subpackages with 100% backwards-compatible parent `__init__.py` re-exports (`invaria.core.catalog.*`, `invaria.packs.precision.*`, `invaria.packs.physics_sim.*`, `invaria.packs.geometry_quantum.*`, `invaria.packs.bio_imaging.*`, `invaria.packs.stats_eval.*`, `invaria.packs.agent_data_safety.*`, and `invaria.api.*`).
- Reorganize `tests/` into a 1:1 domain mirror (`tests/{core,packs,adapters,api,cli,web}/`) checked under `mypy --strict`.
- Clean temporary `build/` artifacts automatically during `scripts/build_web.py` wheel builds.

### Added
- Add five self-verifying runnable scripts in `examples/` (`01_quickstart_precision_and_physics.py` through `05_coupled_lyapunov_to_lean4_and_physdeck.py`) and a 22-gate latency suite in `benchmarks/bench_gates.py`, executed on every CI and release run.
- Add `ARCHITECTURE.md`, `CONTRIBUTING.md`, `SECURITY.md`, `CHANGELOG.md`, `CITATION.cff`, `.typos.toml`, `cliff.toml`, and `.github/pull_request_template.md`.
- Pin all GitHub Actions by commit SHA, enforce `typos` and `zizmor` in CI, and publish `invaria-web-dist.zip`, `SHA256SUMS.txt`, and SLSA build provenance attestations (`actions/attest-build-provenance`) on GitHub Releases.

## [1.1.1] - 2026-12-21

### Added
- Wire `_vericore_bridge` directly to VeriCore's C11 `ctypes` FFI (`vericore.h` 4-symbol byte-buffer ABI) and `vericore invoke --stdin` CLI with automatic pure-Python `Fraction` fallback.
- Add `invaria.adapters.vericore` (`audit_gpu_suballoc`, `run_vericore_pipeline`) and cross-suite browser deep links between Invaria, VeriCore (`#domain=`), and PhysDeck (`#trace=`).

## [1.1.0] - 2026-12-21

### Added
- Expand built-in catalog from 15 to 22 deterministic checks across 6 domains (`precision.reduction_determinism`, `physics.symplectic_energy`, `geometry.manifold_watertight`, `geometry.oriented_aabb_clearance`, `optics.nyquist_propagation`, `quantum.cptp_trace_positivity`, and `stats.split_leakage`).
- Add `invaria.core.array_io` zero-copy duck-typed coercion for Python Array API, DLPack, PyTorch CUDA/BFloat16 tensors, `xarray.DataArray`, and Apache Arrow PyCapsule columns.
- Add ecosystem adapters (`tesseract`, `cps`, `pymc`, `inspect_ai`, `eleuther`, `fp_witness`, `genesis`, `astera`, `verifiers`) and `physdeck.trace.v1` export (`to_physdeck_trace`, `to_physdeck_permalink`).

## [1.0.3] - 2026-12-20

### Fixed
- Harden restricted Python AST sandbox against reflection, frame traversal, and allocation bombs, and add lexical read-only SQLite validation for WebAssembly builds without `set_authorizer`.
- Add `NaN`/`Inf` metric guards, exact PDB L/D-alanine enantiomer fixtures, Kish unequal-cluster design-effect bounds, and offline `503` PWA service-worker responses.

## [1.0.2] - 2026-12-20

### Added
- Add installable Web App Manifest (`manifest.webmanifest`), offline service worker (`sw.js`), geometric icons, and mobile safe-area layout rules to `scripts/build_web.py`.

## [1.0.1] - 2026-12-20

### Changed
- Redesign static Pyodide WebAssembly note and local FastAPI UI with light/dark monograph styling, `invaria init`, `invaria explain`, and `invaria doctor`.

## [1.0.0] - 2026-12-20

### Added
- Initial release of Invaria with 15 deterministic scientific, biomolecular, statistical, and sandbox checks, crash-resumable JSONL checkpoints, SARIF 2.1.0 reporting, MCP `stdio` server, and SHA-256 hash-chained SQLite WAL / PostgreSQL 16 RLS audit ledger.
