"""Crash-resumable execution and atomic JSONL checkpoint verification tests."""

from __future__ import annotations

from pathlib import Path

import pytest

from invaria.core.models import Verdict
from invaria.core.runner import load_checkpoints, run_manifest
from invaria.demo import build_demo_manifest


def test_runner_crash_and_deterministic_checkpoint_resume(tmp_path: Path) -> None:
    manifest = build_demo_manifest("passing")
    assert len(manifest.steps) >= 5

    baseline = run_manifest(manifest, run_id="run_deterministic_check")
    assert baseline.verdict == Verdict.PASS
    assert all(not g.resumed_from_checkpoint for g in baseline.gates)

    ckpt_path = tmp_path / "checkpoints" / "suite.ckpt.jsonl"
    with pytest.raises(RuntimeError, match="Simulated worker crash after 2"):
        run_manifest(
            manifest,
            checkpoint_file=ckpt_path,
            resume=True,
            fail_after_steps=2,
        )

    assert ckpt_path.exists()
    saved = load_checkpoints(ckpt_path)
    assert len(saved) == 2

    resumed = run_manifest(
        manifest,
        checkpoint_file=ckpt_path,
        resume=True,
        run_id="run_deterministic_check",
    )

    assert resumed.verdict == baseline.verdict == Verdict.PASS
    assert len(resumed.gates) == len(baseline.gates)

    # First two steps were restored from the atomic JSONL checkpoint
    assert resumed.gates[0].resumed_from_checkpoint is True
    assert resumed.gates[1].resumed_from_checkpoint is True
    # Remaining steps executed freshly after resume
    for gate in resumed.gates[2:]:
        assert gate.resumed_from_checkpoint is False

    # Semantic outputs across every step match uninterrupted execution identically
    for res_gate, base_gate in zip(resumed.gates, baseline.gates, strict=True):
        assert res_gate.gate_name == base_gate.gate_name
        assert res_gate.domain == base_gate.domain
        assert res_gate.verdict == base_gate.verdict
        assert res_gate.summary == base_gate.summary
        assert res_gate.metrics == base_gate.metrics
        assert res_gate.findings == base_gate.findings


def test_runner_no_resume_ignores_prior_checkpoints(tmp_path: Path) -> None:
    manifest = build_demo_manifest("passing")
    ckpt_path = tmp_path / "no_resume.ckpt.jsonl"

    with pytest.raises(RuntimeError, match="Simulated worker crash after 2"):
        run_manifest(manifest, checkpoint_file=ckpt_path, fail_after_steps=2)

    fresh = run_manifest(manifest, checkpoint_file=ckpt_path, resume=False)
    assert fresh.verdict == Verdict.PASS
    assert all(not g.resumed_from_checkpoint for g in fresh.gates)
