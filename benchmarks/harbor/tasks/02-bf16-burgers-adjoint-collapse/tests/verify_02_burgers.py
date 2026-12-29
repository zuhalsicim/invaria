# Copyright 2026 Zuhal Karadavut
# SPDX-License-Identifier: Apache-2.0
"""Deterministic Harbor verifier for Task 02 (precision.adjoint_gradient)."""

from __future__ import annotations

import importlib.util
import json
import math
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np

from invaria.core.models import Verdict
from invaria.packs.precision.adjoint import audit_adjoint_gradient


def _reference_burgers_gradient(
    n: int = 128,
    steps: int = 60,
    nu: float = 0.05,
    dt: float = 0.002,
) -> tuple[float, np.ndarray[Any, np.dtype[np.float64]]]:
    dx = (2.0 * math.pi) / float(n)
    grid = np.linspace(0.0, 2.0 * math.pi, n + 1, dtype=np.float64)[:-1]
    u = np.sin(grid) + 0.25 * np.cos(3.0 * grid)
    c_adv = -dt / (2.0 * dx)
    c_diff = nu * dt / (dx * dx)

    tape: list[np.ndarray[Any, np.dtype[np.float64]]] = []
    for _ in range(steps):
        tape.append(u.copy())
        u_r = np.roll(u, -1)
        u_l = np.roll(u, 1)
        u = u + c_adv * (u * (u_r - u_l)) + c_diff * (u_r - 2.0 * u + u_l)

    loss = float(np.mean(u * u))
    grad = (2.0 / float(n)) * u
    for u_k in reversed(tape):
        u_r = np.roll(u_k, -1)
        u_l = np.roll(u_k, 1)
        diag = 1.0 + c_adv * (u_r - u_l) - 2.0 * c_diff
        from_left = np.roll((c_adv * u_k + c_diff) * grad, 1)
        from_right = np.roll((-c_adv * u_k + c_diff) * grad, -1)
        grad = diag * grad + from_left + from_right
    return loss, grad


def _load_workspace_module(workspace_dir: Path) -> Any:
    target = workspace_dir / "burgers_task.py"
    spec = importlib.util.spec_from_file_location("harbor_task02_burgers", target)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load {target}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def verify(workspace_dir: Path) -> tuple[float, dict[str, Any]]:
    """Audit workspace Burgers adjoint gradient against exact float64 reference."""
    ref_loss, ref_grad = _reference_burgers_gradient()
    module = _load_workspace_module(workspace_dir)
    cand_loss, cand_grad = module.compute_burgers_gradient(n=128, steps=60, nu=0.05, dt=0.002)

    report = audit_adjoint_gradient(
        cand_grad,
        ref_grad,
        max_rel_l2_err=0.01,
        min_cosine_similarity=0.999,
        max_sign_flip_frac=0.01,
    )
    loss_rel_err = abs(float(cand_loss) - ref_loss) / max(abs(ref_loss), 1.0e-12)
    passed = report.verdict is Verdict.PASS and loss_rel_err <= 1.0e-3
    reward = 1.0 if passed else 0.0
    details: dict[str, Any] = {
        "task_id": "02-bf16-burgers-adjoint-collapse",
        "gate": report.gate_name,
        "verdict": report.verdict.value,
        "loss_rel_err": loss_rel_err,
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
