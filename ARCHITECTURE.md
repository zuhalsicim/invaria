# Architecture

Invaria is a modular scientific, physical, biomolecular, statistical, and sandbox verification package written in pure Python 3.11+ on top of `numpy`, `pydantic`, and `PyYAML`. Every built-in gate runs deterministically in milliseconds in CPython, GitHub Actions, Model Context Protocol (`stdio`), and browser WebAssembly (Pyodide).

## 1. Four-Verdict State Model

Binary test runners collapse rescued runs and underpowered evaluations into a single pass or fail bit. Each Invaria check and suite evaluates to one of four ordered verdicts:

```mermaid
stateDiagram-v2
    [*] --> EvaluateGate
    EvaluateGate --> PASS: Invariant holds within tolerance (exit 0)
    EvaluateGate --> HOLD: Exact solver fallback rescued breach, C0 kink localized, or borderline practical effect (exit 2)
    EvaluateGate --> INSUFFICIENT_POWER: Sample count, rollout window, or Freivalds trials below target power (exit 2)
    EvaluateGate --> FAIL: Invariant violated beyond threshold (exit 2)
```

When aggregating a `SuiteReport` across multiple steps, blocking precedence is `FAIL > HOLD > INSUFFICIENT_POWER > PASS`.

## 2. Package Boundaries (`src/invaria/*`)

- `core/`:
  - `models.py`: immutable Pydantic v2 models (`Verdict`, `Severity`, `Finding`, `GateReport`, `SuiteReport`) plus `to_markdown()`, `to_sarif()` (SARIF 2.1.0), `to_physdeck_trace()`, and `to_physdeck_permalink()`.
  - `array_io.py`: zero-dependency duck-typed tensor and columnar coercion (`as_f64_array`, `as_int64_array`, `as_complex128_array`, `preserve_namespace_info`).
  - `config.py`: `GateInvocationConfig` and `SuiteManifest` TOML loader via standard-library `tomllib`.
  - `registry.py`: `@register_gate` decorator, lazy pack loader, and fuzzy gate-name resolver.
  - `runner.py`: deterministic step runner with crash-atomic O(1) append-only JSONL checkpointing (`sha256` per record and truncated-tail recovery on resume).
  - `catalog/`: per-domain plain-English explanations, parameter tables, passing and failing fixtures, and Python/TOML snippet generators (`types.py`, `precision_specs.py`, `physics_specs.py`, `geometry_specs.py`, `bio_specs.py`, `stats_specs.py`, `safety_specs.py`).
- `packs/`: six domain subpackages (`precision`, `physics_sim`, `geometry_quantum`, `bio_imaging`, `stats_eval`, `agent_data_safety`), each split into focused `<450`-line modules and re-exported from the subpackage `__init__.py`.
- `adapters/`: ten zero-dependency `typing.Protocol` adapters (`tesseract`, `cps`, `pymc`, `inspect_ai`, `eleuther`, `fp_witness`, `genesis`, `astera`, `verifiers`, `vericore`).
- `_vericore_transport.py` and `_vericore_bridge.py`: exact rational `fractions.Fraction` kernel for Frechet-Boole interval consistency and square-root-free `Q = L D L^T` sum-of-squares decomposition, wired to VeriCore over C11 `ctypes` FFI or `vericore invoke --stdin` CLI when present.
- `storage/ledger.py`: tamper-evident SHA-256 hash-chained run log (`SqliteAuditLedger` in WAL mode and `PostgresRlsAuditLedger` enforcing `SET LOCAL app.tenant_id` under PostgreSQL 16 `FORCE ROW LEVEL SECURITY`).
- `api/` and `mcp/`: optional FastAPI HTTP server (`app.py`, `routes.py`, `schemas.py`, `dashboard_html.py`) with W3C `traceparent` propagation and Prometheus `/metrics`, plus a zero-extra-dependency JSON-RPC 2.0 MCP `stdio` server (`mcp/server.py`).

## 3. Zero-Dependency Protocol Coercion (`core/array_io.py`)

Invaria never imports `torch`, `jax`, `warp`, `xarray`, `arviz`, or `pyarrow` at module load time. Instead, `core/array_io.py` inspects structural protocols in a deterministic order:

1. `numpy.ndarray` direct fast path.
2. PyTorch-style autograd tensors exposing `.detach()` and `.cpu()`, with automatic BFloat16 `.float()` fallback before `.numpy()`.
3. `xarray.DataArray` wrappers exposing `.dims` and `.values`.
4. Apache Arrow C Data Interface PyCapsule objects exposing `__arrow_c_array__` or `__arrow_c_stream__` (using `pyarrow` zero-copy import if installed, or `.to_numpy(zero_copy_only=False)` / `.to_pylist()` / `__dlpack__` fallback otherwise).
5. Python Array API standard objects exposing `__array_namespace__()`, preferring DLPack handoff and falling back to explicit namespace `reshape` indexing when `__array__` is forbidden (as in `array_api_strict`).
6. Standalone DLPack buffers (`__dlpack__` and `__dlpack_device__`, such as NVIDIA Warp `wp.array`) via `np.from_dlpack(...)`.

## 4. Exact Rational Kernel and VeriCore C11 FFI Bridge

Floating-point Cholesky factorization can misclassify rank-deficient or near-singular Gram matrices. `_vericore_bridge.py` converts inputs to exact `Fraction` rationals and runs division-only symmetric `Q = L D L^T` decomposition and Frechet-Boole polytope witness construction:

- **Native C11 FFI (`vericore_ffi`):** When `INVARIA_VERICORE_FFI` or a sibling `vericore` shared library (`vericore_wasm.dll`, `libvericore_wasm.so`, `libvericore_wasm.dylib`) exposing the 4-symbol byte-buffer ABI (`vericore_ffi_reset_input`, `vericore_ffi_push_input_byte`, `vericore_ffi_invoke`, `vericore_ffi_read_output_byte`) is detected, queries execute natively through `ctypes.CDLL`.
- **CLI RPC (`vericore_cli`):** Falls back to `vericore invoke --stdin` when `INVARIA_VERICORE_BIN` or `vericore` is on `PATH`.
- **Pure-Python fallback (`python_fraction`):** In Emscripten/Pyodide or standalone wheel installs, `_vericore_bridge.py` computes identical exact `Fraction` witnesses and feeds `invaria.adapters.cps.certify_polynomial_lyapunov(...).emit_lean4()` to emit constructive Lean 4 proofs with zero `sorry`.

## 5. Cross-Suite `physdeck.trace.v1` Emission

Every `GateReport`, `SuiteReport`, and failed `LyapunovCertificateResult` serializes directly to the `physdeck.trace.v1` JSON schema (`to_physdeck_trace()`) and encodes URL-safe unpadded base64 `#trace=<token>` deep links (`to_physdeck_permalink()`) routed to the matching visual workbench (`precision-workbench`, `conservation-rollout`, `cad-contact-clearance`, `wave-optics-bench`, `quantum-density-deck`, `cps-lyapunov-phase`, `biomolecular-geometry`, `statistical-power-deck`, or `sandbox-sql-parity`).

## 6. How to Add a New Domain Gate

1. **Implement the gate module:** Add a focused `<350`-line module under `src/invaria/packs/<domain>/` decorated with `@register_gate(name="<prefix>.<slug>", domain="<domain>", description="...", source_repos=(...))`. Coerce numeric arrays with `as_f64_array` / `as_int64_array` / `as_complex128_array`, guard against `NaN`/`Inf`, and return a frozen `GateReport` with finite metrics and actionable `Finding` remediations.
2. **Re-export from the pack:** Import the new module and re-export the handler in `src/invaria/packs/<domain>/__init__.py`.
3. **Register catalog metadata:** Add a `GateCatalogEntry` (with `plain_title`, `plain_why`, `key_params`, `passing_example`, and `failing_example`) in `src/invaria/core/catalog/<domain>_specs.py`. Remember to keep prose free of em-dashes and exclamation marks.
4. **Add mirrored unit tests:** Add passing, silent-failure, `INSUFFICIENT_POWER` / `HOLD` boundary, and malformed-input tests in `tests/packs/test_<domain>.py`.
5. **Rebuild the WebAssembly bundle:** Run `python scripts/build_web.py` and `pytest -v` to verify precomputed `catalog.json` snapshots and Emscripten compatibility.
