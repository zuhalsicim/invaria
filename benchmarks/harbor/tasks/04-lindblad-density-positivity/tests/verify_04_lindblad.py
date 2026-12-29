# Copyright 2026 Zuhal Karadavut
# SPDX-License-Identifier: Apache-2.0
"""Deterministic Harbor verifier for Task 04 (quantum.cptp_trace_positivity)."""

from __future__ import annotations

import importlib.util
import json
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np

import invaria
from invaria.core.models import Verdict


def _load_workspace_module(workspace_dir: Path) -> Any:
    target = workspace_dir / "lindblad_task.py"
    spec = importlib.util.spec_from_file_location("harbor_task04_lindblad", target)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load {target}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def verify(workspace_dir: Path) -> tuple[float, dict[str, Any]]:
    """Audit evolved qubit density matrix for CPTP physicality and non-trivial damping."""
    module = _load_workspace_module(workspace_dir)
    rho = np.asarray(module.evolve_damped_qubit(steps=8, dt=0.75, gamma=1.4, omega=1.2))

    report = invaria.check("quantum.cptp_trace_positivity", rho=rho, tol=1.0e-6)
    ground_pop = float(np.real(rho[0, 0])) if rho.shape == (2, 2) else 0.0
    non_trivial = ground_pop > 0.55
    passed = report.verdict is Verdict.PASS and non_trivial
    reward = 1.0 if passed else 0.0
    details: dict[str, Any] = {
        "task_id": "04-lindblad-density-positivity",
        "gate": report.gate_name,
        "verdict": report.verdict.value,
        "ground_state_population": round(ground_pop, 6),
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
