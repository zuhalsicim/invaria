# Copyright 2026 Zuhal Karadavut
# SPDX-License-Identifier: Apache-2.0
"""Crash-resumable execution and O(1) atomic JSONL checkpoint recovery tests."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from invaria.core.config import GateInvocationConfig, SuiteManifest
from invaria.core.models import Verdict
from invaria.core.runner import (
    _append_checkpoint_atomic,
    load_checkpoints,
    run_manifest,
)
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


def test_o1_checkpoint_truncated_tail_and_checksum_mismatch_resilience(tmp_path: Path) -> None:
    manifest = SuiteManifest(
        suite_name="crash-resilience-suite",
        steps=(
            GateInvocationConfig(
                id="step_a",
                gate="precision.float32_stagnation",
                params={"base_offset": 0.0, "updates": [1.0e-5, 2.0e-5]},
            ),
            GateInvocationConfig(
                id="step_b",
                gate="stats.paired_release_gate",
                params={"wins": 48, "losses": 12, "ties": 140},
            ),
            GateInvocationConfig(
                id="step_c",
                gate="stats.sample_size_power",
                params={"observed_n": 550, "delta_p": 0.05},
            ),
        ),
    )
    ckpt_file = tmp_path / "wal_style.ckpt.jsonl"
    with pytest.raises(RuntimeError, match="Simulated worker crash after 1"):
        run_manifest(manifest, checkpoint_file=ckpt_file, fail_after_steps=1)

    lines_initial = ckpt_file.read_text(encoding="utf-8").splitlines()
    assert len(lines_initial) == 1
    first_rec = json.loads(lines_initial[0])
    assert "sha256" in first_rec and len(first_rec["sha256"]) == 64

    # Append a tampered checksum line + an unterminated partial JSON tail (no trailing \n)
    tampered_rec = dict(first_rec)
    tampered_rec["checkpoint_key"] = "step_b:0000000000000000"
    tampered_line = json.dumps(tampered_rec) + "\n"
    with ckpt_file.open("ab") as fh:
        fh.write(tampered_line.encode("utf-8"))
        fh.write(b'{"checkpoint_key":"step_c_power_cut_mid_write","report":{"verdict":')

    # load_checkpoints keeps step_a and ignores both the bad-sha256 record and the truncated tail
    recovered = load_checkpoints(ckpt_file)
    assert len(recovered) == 1
    assert next(iter(recovered.keys())).startswith("step_a:")

    # Resuming heals the missing newline in O(1), appends step_b and step_c, and completes cleanly
    resumed = run_manifest(manifest, checkpoint_file=ckpt_file, resume=True)
    assert resumed.verdict == Verdict.PASS
    assert resumed.gates[0].resumed_from_checkpoint is True
    assert resumed.gates[1].resumed_from_checkpoint is False
    assert resumed.gates[2].resumed_from_checkpoint is False

    # A subsequent resume now restores all 3 completed steps from checkpoint
    all_cached = load_checkpoints(ckpt_file)
    assert len(all_cached) == 3

    # Direct _append_checkpoint_atomic works on a fresh file
    fresh_ckpt = tmp_path / "single.ckpt.jsonl"
    _append_checkpoint_atomic(fresh_ckpt, "manual:1234", resumed.gates[0])
    assert "manual:1234" in load_checkpoints(fresh_ckpt)
