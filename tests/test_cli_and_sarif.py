"""Unified CLI and SARIF 2.1.0 output validation tests."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from invaria.cli import main
from invaria.storage.ledger import SqliteAuditLedger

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
    repo_root = Path(__file__).resolve().parents[1]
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
