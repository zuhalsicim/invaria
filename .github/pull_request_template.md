## Summary

- **Mechanism or invariant changed:**
- **Domain pack or adapter:**

## Verification Checklist

- [ ] `python scripts/check_spdx.py` passes (2-line Apache-2.0 SPDX headers and LF line endings)
- [ ] `typos` and `zizmor .github/workflows` pass with zero findings
- [ ] `ruff check .` and `ruff format --check .` pass
- [ ] `mypy --strict src tests examples benchmarks scripts` passes
- [ ] `pytest -v`, all `examples/*.py` scripts, `python benchmarks/bench_gates.py`, and `python scripts/build_web.py` pass
