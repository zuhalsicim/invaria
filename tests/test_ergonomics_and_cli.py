"""Comprehensive v1.0.1 ergonomics, Python API, CLI, catalog, local web UI, and WAL/O(1) tests."""

from __future__ import annotations

import json
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import invaria
from invaria.api.app import create_app
from invaria.cli import main
from invaria.core.catalog import (
    GATE_CATALOG,
    get_catalog_entry,
)
from invaria.core.config import GateInvocationConfig, SuiteManifest
from invaria.core.models import Verdict
from invaria.core.runner import (
    _append_checkpoint_atomic,
    load_checkpoints,
    run_manifest,
    run_single_gate,
)
from invaria.mcp.server import handle_mcp_request

ALL_22_GATES: tuple[str, ...] = tuple(sorted(GATE_CATALOG.keys()))


def test_version_1_1_0_and_pep561_py_typed_marker() -> None:
    assert invaria.__version__ == "1.1.0"
    pkg_dir = Path(invaria.__file__).resolve().parent
    marker = pkg_dir / "py.typed"
    assert marker.exists()
    assert marker.is_file()
    assert marker.read_bytes() == b""


def test_top_level_python_api_check_gates_demo_and_run(tmp_path: Path) -> None:
    all_specs = invaria.gates()
    assert len(all_specs) == 22
    precision_specs = invaria.gates(domain="precision")
    assert {g.name for g in precision_specs} == {
        "precision.float32_stagnation",
        "precision.krylov_defect",
        "precision.quantization_collapse",
        "precision.reduction_determinism",
    }

    # Enriched GateSpec properties expose plain-English catalog fields directly
    fp32_spec = next(g for g in precision_specs if g.name == "precision.float32_stagnation")
    assert "ULP" in fp32_spec.plain_why
    assert len(fp32_spec.key_params) >= 4
    assert fp32_spec.passing_example["base_offset"] == 0.0
    assert fp32_spec.failing_example["base_offset"] == 288.15

    # One-line invaria.check(...) passing and failing calls
    fail_rep = invaria.check("precision.float32_stagnation", base_offset=288.15)
    assert fail_rep.verdict == Verdict.FAIL
    pass_rep = invaria.check(
        "precision.float32_stagnation",
        base_dir=str(tmp_path),
        base_offset=0.0,
        updates=[1.0e-5, 2.0e-5, 3.0e-5],
    )
    assert pass_rep.verdict == Verdict.PASS

    # One-line invaria.demo(...)
    demo_pass = invaria.demo("passing")
    assert demo_pass.verdict == Verdict.PASS
    assert len(demo_pass.gates) == 22
    demo_fail = invaria.demo("showcase_failures")
    assert demo_fail.verdict == Verdict.FAIL
    demo_coupled = invaria.demo("coupled")
    assert demo_coupled.verdict == Verdict.PASS

    # invaria.run(...) accepts Path, str path, and SuiteManifest directly
    repo_root = Path(__file__).resolve().parents[1]
    toml_path = repo_root / "examples" / "invaria.toml"
    from_path = invaria.run(toml_path)
    assert from_path.verdict == Verdict.PASS
    from_str = invaria.run(str(toml_path))
    assert from_str.verdict == Verdict.PASS

    inline_manifest = SuiteManifest(
        suite_name="inline-python-suite",
        steps=(
            GateInvocationConfig(
                id="s1",
                gate="stats.paired_release_gate",
                params={"wins": 48, "losses": 12, "ties": 140},
            ),
        ),
    )
    ckpt = tmp_path / "inline.ckpt.jsonl"
    from_obj = invaria.run(inline_manifest, checkpoint_file=str(ckpt), resume=True)
    assert from_obj.verdict == Verdict.PASS
    assert from_obj.to_sarif()["runs"][0]["tool"]["driver"]["version"] == "1.1.0"


@pytest.mark.parametrize("gate_name", ALL_22_GATES)
def test_every_catalog_entry_executes_passing_failing_and_valid_toml(gate_name: str) -> None:
    entry = get_catalog_entry(gate_name)
    assert len(entry.plain_why) >= 40
    assert "\u2014" not in entry.plain_why
    assert "!" not in entry.plain_why
    assert len(entry.key_params) >= 1

    pass_report = run_single_gate(gate_name, entry.passing_example)
    assert pass_report.verdict == Verdict.PASS
    assert pass_report.findings == ()

    fail_report = run_single_gate(gate_name, entry.failing_example)
    assert fail_report.verdict.is_blocking
    assert len(fail_report.findings) >= 1

    spec = next(g for g in invaria.gates() if g.name == gate_name)
    from invaria.core.catalog import serialize_gate_catalog_item

    serialized = serialize_gate_catalog_item(spec)
    full_toml = f'[suite]\nname = "snippet-check"\n\n{serialized["toml_snippet"]}\n'
    parsed = tomllib.loads(full_toml)
    assert parsed["steps"][0]["gate"] == gate_name


def test_cli_zero_arguments_prints_friendly_quickstart(
    capsys: pytest.CaptureFixture[str],
) -> None:
    rc = main([])
    assert rc == 0
    out = capsys.readouterr().out
    assert "Invaria v1.1.0" in out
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
    repo_root = Path(__file__).resolve().parents[1]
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
    assert "invaria 1.1.0" in proc_ver.stdout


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
    # Diagnostic runs in < 250 ms
    assert float(doc["duration_ms"]) < 250.0


def test_api_single_gate_catalog_run_and_scientific_web_ui(tmp_path: Path) -> None:
    client = TestClient(create_app(ledger_path=tmp_path / "local_web_api.sqlite3"))

    home = client.get("/")
    assert home.status_code == 200
    html = home.text
    for expected_snippet in (
        "PASS",
        "HOLD",
        "INSUFFICIENT_POWER",
        "FAIL",
        "All domains",
        "Precision",
        "Physics &amp; Simulation",
        "Biomolecular Geometry",
        "Statistical Power",
        "Sandbox &amp; SQL Parity",
        "1. Test a single check in Python",
        "2. Why four outcomes instead of pass or fail",
        "What goes wrong",
        "Valid input",
        "Silent-bug input",
        "Run check in Python",
        "Dark theme",
        'localStorage.getItem("theme")',
        "escapeHtml",
        "overflow-x: auto",
    ):
        assert expected_snippet in html
    assert "\u2014" not in html
    assert "&mdash;" not in html
    for banned in ("Control Plane", "Mission Control", "Epistemic", "Live Browser Playground"):
        assert banned.lower() not in html.lower()
    # Zero exclamation marks anywhere outside <!DOCTYPE html>
    body_after_doctype = html.split("<!DOCTYPE html>", 1)[1]
    assert "!" not in body_after_doctype

    # GET /v1/gates/{gate_name}
    cat_res = client.get("/v1/gates/physics.thermal_conservation")
    assert cat_res.status_code == 200
    cat_doc = cat_res.json()
    assert cat_doc["name"] == "physics.thermal_conservation"
    assert "plain_why" in cat_doc
    assert "passing_example" in cat_doc
    assert "failing_example" in cat_doc

    missing_res = client.get("/v1/gates/physics.therml_conserv")
    assert missing_res.status_code == 404
    assert "Did you mean" in missing_res.json()["detail"]

    # POST /v1/gates/{gate_name}/run with { "params": ... } envelope
    run_pass = client.post(
        "/v1/gates/physics.thermal_conservation/run",
        json={"params": cat_doc["passing_example"]},
        headers={"X-Tenant-ID": "local_check_tenant"},
    )
    assert run_pass.status_code == 200
    assert run_pass.json()["verdict"] == "PASS"

    # POST /v1/gates/{gate_name}/run with direct params object
    run_fail = client.post(
        "/v1/gates/physics.thermal_conservation/run",
        json=cat_doc["failing_example"],
        headers={"X-Tenant-ID": "local_check_tenant"},
    )
    assert run_fail.status_code == 200
    assert run_fail.json()["verdict"] == "FAIL"

    # Unknown gate on /run returns 404; bad tenant returns 400
    assert client.post("/v1/gates/unknown.gate/run", json={}).status_code == 404
    assert (
        client.post(
            "/v1/gates/precision.float32_stagnation/run",
            json={},
            headers={"X-Tenant-ID": "invalid tenant"},
        ).status_code
        == 400
    )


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


def test_mcp_explain_gate_all_and_fuzzy_error() -> None:
    all_resp = handle_mcp_request(
        {
            "jsonrpc": "2.0",
            "id": "exp-all",
            "method": "tools/call",
            "params": {"name": "explain_gate", "arguments": {}},
        }
    )
    assert all_resp is not None
    assert all_resp["result"]["isError"] is False
    assert all_resp["result"]["structuredContent"]["count"] == 22

    typo_resp = handle_mcp_request(
        {
            "jsonrpc": "2.0",
            "id": "exp-typo",
            "method": "tools/call",
            "params": {"name": "explain_gate", "arguments": {"gate_name": "morozv"}},
        }
    )
    assert typo_resp is not None
    assert typo_resp["result"]["isError"] is True
    assert "bio.morozov_tomography" in typo_resp["result"]["structuredContent"]["error"]


def test_readme_copy_hygiene_zero_em_dashes_and_prose_exclamations() -> None:
    readme_path = Path(__file__).resolve().parents[1] / "README.md"
    raw_bytes = readme_path.read_bytes()
    assert b"\r\n" not in raw_bytes
    text = raw_bytes.decode("utf-8")
    assert "\u2014" not in text
    assert "\u2013" not in text
    lower_text = text.lower()
    for banned in (
        "opensearch",
        "llama.cpp",
        "shields.io",
        "control plane",
        "mission control",
        "epistemic",
        "live browser playground",
        "zero-install",
    ):
        assert banned not in lower_text
    assert "## Scope and limits" in text
    assert "!" not in text
