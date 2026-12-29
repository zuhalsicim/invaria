# Invaria Harbor Benchmark Pack (`invaria-harbor-v1`)

Self-contained [Harbor](https://harborframework.com/)-format containerized verification tasks backed by deterministic `invaria` gates. Every task traps a silent numerical, adjoint, SQL three-valued logic, or quantum positivity bug where naive aggregate checks appear healthy while physical or semantic invariants fail.

Each task strictly follows the Harbor layout (`task.toml`, `instruction.md`, `environment/Dockerfile`, `environment/workspace/`, `solution/solve.sh`, `tests/test.sh`) and writes a deterministic scalar reward (`0.0` or `1.0`) to `/logs/verifier/reward.txt` (or `$HARBOR_REWARD_PATH` when overridden locally):

| Task ID | Domain | Invaria Gate | Silent Failure Trapped | No-Op Reward | Reference Reward |
| :--- | :--- | :--- | :--- | :---: | :---: |
| `01-shifted-origin-stencil-fp32` | Precision | `precision.float32_stagnation` | Sub-half-ULP update absorption on `288.15 K` float32 state | `0.0` | `1.0` |
| `02-bf16-burgers-adjoint-collapse` | Differentiable Physics | `precision.adjoint_gradient` | `bfloat16` reverse-mode Burgers adjoint drift while forward loss stays close | `0.0` | `1.0` |
| `03-sql-3vl-not-in-null-rewrite` | SQL 3VL Safety | `safety.rag_sql_integrity` | `NOT IN (SELECT ...)` returns 0 rows whenever a single `NULL` exists | `0.0` | `1.0` |
| `04-lindblad-density-positivity` | Quantum CPTP | `quantum.cptp_trace_positivity` | Explicit Euler Lindblad preserves `Tr(rho) = 1` while driving `lambda_min < 0` | `0.0` | `1.0` |

## Verify Locally (No Docker Required)

Prove deterministically that every untouched starter scores `0.0` and every `solution/solve.sh` reference patch scores `1.0`:

```bash
python scripts/run_harbor_verify.py --backend local --mode both
```

## Run in Isolated Daytona Sandboxes

Execute the exact same Harbor task suite inside remote [Daytona](https://www.daytona.io/) sandboxes (see live 4/4 verified run in [benchmarks/results/harbor_daytona_live_2026_12_29.json](../results/harbor_daytona_live_2026_12_29.json)):

```bash
export DAYTONA_API_KEY="dtn_..."
pip install "daytona[v0-sdk]"
python scripts/run_harbor_verify.py --backend daytona --mode both --output harbor_daytona_report.json
```

## Run with the Harbor CLI

```bash
harbor run --path benchmarks/harbor/tasks --agent oracle
harbor run --path benchmarks/harbor/tasks --agent nop
```
