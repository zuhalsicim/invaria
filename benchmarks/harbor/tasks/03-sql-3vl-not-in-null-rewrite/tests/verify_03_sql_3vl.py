# Copyright 2026 Zuhal Karadavut
# SPDX-License-Identifier: Apache-2.0
"""Deterministic Harbor verifier for Task 03 (safety.rag_sql_integrity)."""

from __future__ import annotations

import importlib.util
import json
import os
import sys
from pathlib import Path
from typing import Any

import invaria
from invaria.core.models import Verdict

SCHEMA_DDL = """
CREATE TABLE engineers (id INTEGER PRIMARY KEY, name TEXT NOT NULL);
CREATE TABLE projects (id INTEGER PRIMARY KEY, title TEXT NOT NULL, lead_id INTEGER);
"""

SEED_SQL = """
INSERT INTO engineers VALUES (1, 'Ada'), (2, 'Grace'), (3, 'Emmy'), (4, 'Katherine');
INSERT INTO projects VALUES (10, 'Atlas', 1), (11, 'Kernel', 3), (12, 'Unassigned', NULL);
"""

REFERENCE_SQL = (
    "SELECT e.id, e.name FROM engineers AS e "
    "WHERE NOT EXISTS (SELECT 1 FROM projects AS p WHERE p.lead_id = e.id) "
    "ORDER BY e.id"
)


def _load_workspace_module(workspace_dir: Path) -> Any:
    target = workspace_dir / "sql_3vl_task.py"
    spec = importlib.util.spec_from_file_location("harbor_task03_sql_3vl", target)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load {target}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def verify(workspace_dir: Path) -> tuple[float, dict[str, Any]]:
    """Verify NULL-safe SQLite execution parity using safety.rag_sql_integrity."""
    module = _load_workspace_module(workspace_dir)
    cand_sql = str(module.build_unassigned_engineers_query())

    report = invaria.check(
        "safety.rag_sql_integrity",
        schema_ddl=SCHEMA_DDL,
        seed_sql=SEED_SQL,
        fp16_sql_queries=[REFERENCE_SQL],
        quant_sql_queries=[cand_sql],
        max_exec_drift=0.0,
    )
    reward = 1.0 if report.verdict is Verdict.PASS else 0.0
    details: dict[str, Any] = {
        "task_id": "03-sql-3vl-not-in-null-rewrite",
        "gate": report.gate_name,
        "verdict": report.verdict.value,
        "candidate_sql": cand_sql,
        "metrics": report.metrics,
        "reward": reward,
    }
    return reward, details


def main() -> int:
    workspace_dir = Path(os.environ.get("WORKSPACE_DIR", "/workspace"))
    reward_path = Path(os.environ.get("HARBOR_REWARD_PATH", "/logs/verifier/reward.txt"))
    reward_path.parent.mkdir(parents=True, exist_ok=True)
    reward, details = verify(workspace_dir)
    reward_path.write_text(f"{reward:.1f}\n", encoding="utf-8", newline="\n")
    sys.stdout.write(json.dumps(details, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
