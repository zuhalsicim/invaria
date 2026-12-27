# 24-Class Silent Production Bugs & SARIF 2.1.0 Benchmark

- **Generated (UTC):** `2026-12-27T13:37:45.647428+00:00`
- **Platform:** `Windows-11-10.0.26300-SP0` (`Python 3.12.10`)
- **Detection Score:** `24/24` caught (`recall=1.0000`, `precision=1.0000`, `F1=1.0000`, `false_positives=0`)
- **SARIF 2.1.0 Output:** `valid=True`, `24` rules, `24` findings, `15,203` bytes
- **End-to-End Scan + SARIF Serialization Latency:** `p50=1.137 ms`, `p95=1.656 ms`, `min=0.984 ms` (`42,224` variant checks/s)

## Per-Class Matrix (24 Silent Bugs vs Repaired Counterparts)

| Rule ID | Category | CWE | Severity | Bug Caught | Repaired Clean | Diagnostic |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| `INV-001` | `sql_3vl` | `CWE-704` | `error` | `True` | `True` | got [], expected [2] |
| `INV-002` | `sql_3vl` | `CWE-682` | `warning` | `True` | `True` | got 2, expected 3 |
| `INV-003` | `sql_3vl` | `CWE-682` | `error` | `True` | `True` | got 2, expected 3 |
| `INV-004` | `sql_3vl` | `CWE-682` | `error` | `True` | `True` | row 3 mapped to 10, expected 20 |
| `INV-005` | `ieee754_sciml` | `CWE-682` | `warning` | `True` | `True` | got +0.0, expected -0.0 |
| `INV-006` | `ieee754_sciml` | `CWE-682` | `error` | `True` | `True` | got [3.0, nan, 1.0, 2.0] |
| `INV-007` | `ieee754_sciml` | `CWE-682` | `error` | `True` | `True` | got 0.0, expected 0.666667 |
| `INV-008` | `ieee754_sciml` | `CWE-190` | `error` | `True` | `True` | got inf |
| `INV-009` | `http_time` | `CWE-20` | `error` | `True` | `True` | got [nan, inf, -5.0, 12.0] |
| `INV-010` | `http_time` | `CWE-682` | `error` | `True` | `True` | got False |
| `INV-011` | `http_time` | `CWE-400` | `warning` | `True` | `True` | got 1048576.0s, cap is 30.0s |
| `INV-012` | `http_time` | `CWE-682` | `warning` | `True` | `True` | got 7200.0s, expected 3600.0s |
| `INV-013` | `compiler_parser` | `CWE-172` | `error` | `True` | `True` | got 'col0', expected 'col 0' |
| `INV-014` | `compiler_parser` | `CWE-682` | `error` | `True` | `True` | got ['call0_out_a', 'out_a'] |
| `INV-015` | `compiler_parser` | `CWE-704` | `error` | `True` | `True` | got ['UNBOUND:opt_axis'] |
| `INV-016` | `compiler_parser` | `CWE-704` | `error` | `True` | `True` | got '' |
| `INV-017` | `concurrency_state` | `CWE-362` | `error` | `True` | `True` | got 1 tombstones, expected 2 |
| `INV-018` | `concurrency_state` | `CWE-664` | `warning` | `True` | `True` | got ([1], [1, 2]) |
| `INV-019` | `concurrency_state` | `CWE-328` | `error` | `True` | `True` | keys collided: False |
| `INV-020` | `concurrency_state` | `CWE-193` | `warning` | `True` | `True` | got [20, 30] |
| `INV-021` | `security_serialization` | `CWE-20` | `error` | `True` | `True` | non-standard NaN emitted |
| `INV-022` | `security_serialization` | `CWE-22` | `error` | `True` | `True` | traversal allowed=True |
| `INV-023` | `security_serialization` | `CWE-1236` | `warning` | `True` | `True` | got "=CMD|' /C calc'!A0" |
| `INV-024` | `security_serialization` | `CWE-178` | `warning` | `True` | `True` | match=False |

## Reproducing
```bash
python benchmarks/silent_production_bugs_24_bench.py
pytest tests/test_silent_production_bugs_24.py
```
