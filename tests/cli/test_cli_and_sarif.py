# Copyright 2026 Zuhal Karadavut
# SPDX-License-Identifier: Apache-2.0
"""Unified CLI subcommands (`init`, `explain`, `doctor`, `run`, `demo`, `gate`) and SARIF tests."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from invaria.cli import main
from invaria.core.catalog import GATE_CATALOG
from invaria.storage.ledger import SqliteAuditLedger

ALL_22_GATES: tuple[str, ...] = tuple(sorted(GATE_CATALOG.keys()))

EXPECTED_22_GATES: set[str] = {
    "precision.float32_stagnation",
    "precision.krylov_defect",
    "precision.quantization_collapse",
    "precision.reduction_determinism",
    "physics.thermal_conservation",
    "physics.jbeam_2000hz_stability",
    "physics.degradation_window_drift",
    "physics.symplectic_energy",
    "geometry.manifold_watertight",
    "geometry.oriented_aabb_clearance",
    "optics.nyquist_propagation",
    "quantum.cptp_trace_positivity",
    "bio.structure_stereochemistry",
    "bio.e3_equivariance",
    "bio.morozov_tomography",
    "stats.paired_release_gate",
    "stats.judge_cluster_audit",
    "stats.sample_size_power",
    "stats.split_leakage",
    "safety.python_sandbox_diff",
    "safety.pii_masking_roundtrip",
    "safety.rag_sql_integrity",
}


def test_cli_list_gates_json_and_table(capsys: pytest.CaptureFixture[str]) -> None:
    rc_json = main(["list-gates", "--format", "json"])
    assert rc_json == 0
    gates_json = json.loads(capsys.readouterr().out)
    assert {g["name"] for g in gates_json} == EXPECTED_22_GATES

    rc_table = main(["list-gates", "--format", "table"])
    assert rc_table == 0
    table_out = capsys.readouterr().out
    for gate_name in EXPECTED_22_GATES:
        assert gate_name in table_out


def test_cli_run_examples_manifest_and_ledger(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    repo_root = Path(__file__).resolve().parents[2]
    manifest_path = repo_root / "examples" / "invaria.toml"
    ledger_db = tmp_path / "cli_ledger.sqlite3"

    rc = main(
        [
            "run",
            str(manifest_path),
            "--format",
            "json",
            "--ledger",
            str(ledger_db),
            "--tenant",
            "ci_smoke_tenant",
        ]
    )
    assert rc == 0
    report_json = json.loads(capsys.readouterr().out)
    assert report_json["verdict"] == "PASS"
    assert report_json["tenant_id"] == "ci_smoke_tenant"
    assert len(report_json["gates"]) >= 5

    ledger = SqliteAuditLedger(ledger_db)
    assert ledger.verify_chain("ci_smoke_tenant") is True
    assert len(ledger.list_runs("ci_smoke_tenant")) == 1


def test_cli_demo_showcase_failures_sarif_2_1_0_and_single_gate(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    rc_pass = main(["demo", "--mode", "passing", "--format", "markdown"])
    assert rc_pass == 0
    md_out = capsys.readouterr().out
    assert "`PASS`" in md_out

    sarif_file = tmp_path / "showcase.sarif"
    rc_fail = main(
        [
            "demo",
            "--mode",
            "showcase_failures",
            "--format",
            "sarif",
            "--output",
            str(sarif_file),
        ]
    )
    assert rc_fail == 2
    assert sarif_file.exists()

    sarif_doc = json.loads(sarif_file.read_text(encoding="utf-8"))
    assert sarif_doc["version"] == "2.1.0"
    assert sarif_doc["$schema"] == "https://json.schemastore.org/sarif-2.1.0.json"
    assert len(sarif_doc["runs"]) == 1
    run_entry = sarif_doc["runs"][0]
    assert run_entry["tool"]["driver"]["name"] == "Invaria"
    assert len(run_entry["results"]) >= 5
    for res in run_entry["results"]:
        assert "/" in res["ruleId"]
        assert res["level"] in ("error", "warning", "note")
        assert len(res["message"]["text"]) > 5
        loc = res["locations"][0]["physicalLocation"]
        assert loc["region"]["startLine"] >= 1

    rc_gate = main(
        [
            "gate",
            "precision.float32_stagnation",
            "--params",
            '{"base_offset": 0.0, "updates": [0.01, 0.02, 0.03]}',
            "--format",
            "json",
        ]
    )
    assert rc_gate == 0
    gate_doc = json.loads(capsys.readouterr().out)
    assert gate_doc["verdict"] == "PASS"


def test_cli_zero_arguments_prints_friendly_quickstart(
    capsys: pytest.CaptureFixture[str],
) -> None:
    rc = main([])
    assert rc == 0
    out = capsys.readouterr().out
    assert "Invaria v1.2.0" in out
    for expected_cmd in (
        "invaria demo",
        "invaria init",
        "invaria explain",
        "invaria run invaria.toml",
        "invaria serve",
        "invaria doctor",
    ):
        assert expected_cmd in out
    assert "\u2014" not in out
    assert "!" not in out


def test_python_m_invaria_module_entrypoint() -> None:
    repo_root = Path(__file__).resolve().parents[2]
    env_pythonpath = str(repo_root / "src")
    proc_zero = subprocess.run(
        [sys.executable, "-m", "invaria"],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        check=False,
        env={"PYTHONPATH": env_pythonpath, "PATH": ""},
    )
    assert proc_zero.returncode == 0
    assert "Quickstart Commands:" in proc_zero.stdout

    proc_ver = subprocess.run(
        [sys.executable, "-m", "invaria", "--version"],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        check=False,
        env={"PYTHONPATH": env_pythonpath, "PATH": ""},
    )
    assert proc_ver.returncode == 0
    assert "invaria 1.2.0" in proc_ver.stdout


def test_cli_init_minimal_full_and_overwrite_protection(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    min_toml = tmp_path / "minimal_invaria.toml"
    rc_min = main(["init", "--output", str(min_toml), "--preset", "minimal"])
    assert rc_min == 0
    init_out = capsys.readouterr().out
    assert f"invaria run {min_toml}" in init_out
    assert min_toml.exists()
    assert "\r\n" not in min_toml.read_bytes().decode("utf-8")

    # Refuses overwrite without --force
    rc_refuse = main(["init", "--output", str(min_toml)])
    assert rc_refuse == 1
    err_out = capsys.readouterr().err
    assert "--force" in err_out

    # Generated minimal manifest runs cleanly with 6 gates across 6 domains
    rc_run_min = main(["run", str(min_toml), "--format", "json"])
    assert rc_run_min == 0
    rep_min = json.loads(capsys.readouterr().out)
    assert rep_min["verdict"] == "PASS"
    assert len(rep_min["gates"]) == 6
    assert len({g["domain"] for g in rep_min["gates"]}) == 6

    # Overwrite with --force and --preset full (all 22 gates)
    rc_full = main(["init", "--output", str(min_toml), "--preset", "full", "--force"])
    assert rc_full == 0
    capsys.readouterr()

    rc_run_full = main(["run", str(min_toml), "--format", "json"])
    assert rc_run_full == 0
    rep_full = json.loads(capsys.readouterr().out)
    assert rep_full["verdict"] == "PASS"
    assert len(rep_full["gates"]) == 22


def test_cli_explain_overview_single_fuzzy_and_misspelled_suggestions(
    capsys: pytest.CaptureFixture[str],
) -> None:
    # No gate_name: overview of all 6 packs and 22 gates
    rc_all = main(["explain"])
    assert rc_all == 0
    out_all = capsys.readouterr().out
    for gate_name in ALL_22_GATES:
        assert gate_name in out_all

    rc_all_json = main(["explain", "--format", "json"])
    assert rc_all_json == 0
    parsed_all = json.loads(capsys.readouterr().out)
    assert len(parsed_all) == 22

    # Exact gate name
    rc_one = main(["explain", "precision.float32_stagnation"])
    assert rc_one == 0
    out_one = capsys.readouterr().out
    assert "Why Standard Tests Miss This" in out_one
    assert "invaria.check(" in out_one
    assert "[[steps]]" in out_one

    # Unique fuzzy substring match ('morozov' -> 'bio.morozov_tomography')
    rc_sub = main(["explain", "morozov", "--format", "json"])
    assert rc_sub == 0
    parsed_sub = json.loads(capsys.readouterr().out)
    assert parsed_sub["name"] == "bio.morozov_tomography"

    # Misspelled gate name returns exit code 1 with helpful suggestion
    rc_typo = main(["explain", "float32_stagnaton"])
    assert rc_typo == 1
    err_typo = capsys.readouterr().err
    assert "Did you mean" in err_typo
    assert "precision.float32_stagnation" in err_typo


def test_cli_doctor_self_diagnostic_markdown_and_json(
    capsys: pytest.CaptureFixture[str],
) -> None:
    rc_md = main(["doctor"])
    assert rc_md == 0
    md_out = capsys.readouterr().out
    assert "Overall Status:** `OK`" in md_out
    assert "22/22" in md_out

    rc_json = main(["doctor", "--format", "json"])
    assert rc_json == 0
    doc = json.loads(capsys.readouterr().out)
    assert doc["status"] == "ok"
    assert doc["gates_verified"] == 22
    assert doc["all_gates_ok"] is True
    assert doc["checkpoint_recovery_ok"] is True
    assert doc["sqlite_wal_hash_chain_ok"] is True
    assert doc["optional_extras"]["fastapi"] is True
    # Diagnostic runs well under 1.5 s even on contended shared CI runners
    assert float(doc["duration_ms"]) < 1500.0
