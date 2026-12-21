# Contributing to Invaria

Thank you for contributing to Invaria. Contributions are welcome for new deterministic scientific or statistical gates, zero-dependency framework adapters, numerical edge-case regressions, and documentation improvements.

## Local Development Setup

Invaria targets Python 3.11 and newer. Core runtime dependencies are restricted to `numpy`, `pydantic`, and `PyYAML`.

```bash
git clone https://github.com/zuhalsicim/invaria.git
cd invaria
python -m pip install --upgrade pip
pip install -e ".[dev,api,postgres]"
```

If you use `uv`:

```bash
uv sync --all-extras
```

## Design and Hygiene Standards

1. **Zero heavy runtime dependencies:** Never add PyTorch, JAX, SciPy, PyArrow, or ArviZ to `[project.dependencies]`. Use `typing.Protocol` structural duck-typing and `invaria.core.array_io` coercion helpers.
2. **Modular `<450`-line files:** Keep each module focused on one invariant, protocol, or route group, and preserve backwards-compatible re-exports in parent `__init__.py` files.
3. **Strict typing and finite JSON:** All modules in `src/`, `tests/`, `examples/`, `benchmarks/`, and `scripts/` must pass `mypy --strict`. Gate metrics must serialize cleanly with `json.dumps(..., allow_nan=False)`.
4. **SPDX headers and LF line endings:** Every `.py`, `.sql`, `.js`, and `.css` source file starts with the 2-line `Apache-2.0` header verified by `python scripts/check_spdx.py`, and uses Unix LF (`\n`) line endings.
5. **Plain technical prose:** Keep documentation, catalog explanations, and UI copy clear and direct, with zero em-dashes and zero exclamation marks in prose.
6. **Emscripten / Pyodide compatibility:** Built-in gates must never spawn subprocesses or write outside temporary paths when `sys.platform == "emscripten"`.

## Verification Suite Before Opening a Pull Request

Run the full local check suite (matching `.github/workflows/ci.yml`):

```bash
python scripts/check_spdx.py
typos
zizmor .github/workflows
ruff check .
ruff format --check .
mypy --strict src tests examples benchmarks scripts
pytest -v
python examples/01_quickstart_precision_and_physics.py
python examples/02_zero_copy_array_and_arrow_ingestion.py
python examples/03_tesseract_adjoint_jvp_vjp_audit.py
python examples/04_pymc_and_paired_eval_power.py
python examples/05_coupled_lyapunov_to_lean4_and_physdeck.py
python benchmarks/bench_gates.py
python scripts/build_web.py
```

## License

By submitting a contribution, you agree that your contribution will be licensed under the Apache License, Version 2.0 (see [LICENSE](LICENSE) and [NOTICE](NOTICE)).
