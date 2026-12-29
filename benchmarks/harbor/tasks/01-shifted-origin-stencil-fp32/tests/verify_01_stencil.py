# Copyright 2026 Zuhal Karadavut
# SPDX-License-Identifier: Apache-2.0
"""Deterministic Harbor verifier for Task 01 (precision.float32_stagnation)."""

from __future__ import annotations

import importlib.util
import json
import math
import os
import sys
from pathlib import Path
from typing import Any

import invaria
from invaria.core.models import Verdict


def _load_workspace_module(workspace_dir: Path) -> Any:
    target = workspace_dir / "stencil_task.py"
    spec = importlib.util.spec_from_file_location("harbor_task01_stencil", target)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load {target}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def verify(workspace_dir: Path) -> tuple[float, dict[str, Any]]:
    """Run the Invaria stagnation check against the workspace implementation."""
    updates = [float(5.0e-6 + 4.5e-5 * (idx / 63.0)) for idx in range(64)]
    expected_delta = math.fsum(updates)
    module = _load_workspace_module(workspace_dir)
    effective_base, measured_delta = module.accumulate_temperature_kelvin(288.15, updates)

    report = invaria.check(
        "precision.float32_stagnation",
        base_offset=float(effective_base),
        updates=updates,
        max_drop_fraction=0.05,
        max_rel_error=0.01,
    )
    rel_err = abs(float(measured_delta) - expected_delta) / abs(expected_delta)
    passed = report.verdict is Verdict.PASS and rel_err <= 1.0e-4
    reward = 1.0 if passed else 0.0
    details: dict[str, Any] = {
        "task_id": "01-shifted-origin-stencil-fp32",
        "gate": report.gate_name,
        "verdict": report.verdict.value,
        "effective_base_offset": float(effective_base),
        "expected_delta": expected_delta,
        "measured_delta": float(measured_delta),
        "rel_err": rel_err,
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
