# Copyright 2026 Zuhal Karadavut
# SPDX-License-Identifier: Apache-2.0
"""FastAPI local web UI, W3C traceparent, Prometheus metrics, RLS, and fuzzing tests."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient

from invaria.api.app import create_app

_TRACEPARENT_PATTERN = re.compile(r"^00-[0-9a-f]{32}-[0-9a-f]{16}-[0-9a-f]{2}$")


def test_local_web_ui_health_traceparent_and_gates(tmp_path: Path) -> None:
    client = TestClient(create_app(ledger_path=tmp_path / "api.sqlite3"))

    home = client.get("/")
    assert home.status_code == 200
    assert "text/html" in home.headers["content-type"]
    assert "Twenty-Two Checks for Silent Failures When Aggregate Metrics Pass" in home.text
    assert "Run 22-check valid baseline" in home.text
    assert "Run 5 hidden-bug examples" in home.text
    assert "Download SARIF 2.1.0" in home.text
    assert "Copy Markdown" in home.text
    assert "Dark theme" in home.text
    assert "--bg: #faf8f5;" in home.text
    assert "--teal: #0f766e;" in home.text
    assert "box-shadow" not in home.text
    assert "Mission Control" not in home.text
    assert "Control Plane" not in home.text
    assert "Epistemic" not in home.text
    assert "<script src=" not in home.text

    health = client.get("/healthz")
    assert health.status_code == 200
    assert health.json() == {
        "status": "ok",
        "version": "1.2.0",
        "registered_gates": 22,
    }
    assert _TRACEPARENT_PATTERN.fullmatch(health.headers["X-Traceparent"]) is not None

    incoming_tp = "00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01"
    propagated = client.get("/healthz", headers={"traceparent": incoming_tp})
    assert propagated.headers["X-Traceparent"] == incoming_tp

    invalid_tp = client.get("/healthz", headers={"traceparent": "malformed-header"})
    assert invalid_tp.headers["X-Traceparent"] != "malformed-header"
    assert _TRACEPARENT_PATTERN.fullmatch(invalid_tp.headers["X-Traceparent"]) is not None

    gates_res = client.get("/v1/gates")
    assert gates_res.status_code == 200
    gates = gates_res.json()
    assert len(gates) == 22
    for item in gates:
        assert set(item.keys()) == {"name", "domain", "description", "source_repos"}


def test_demo_verify_metrics_sarif_and_cross_tenant_404_isolation(tmp_path: Path) -> None:
    client = TestClient(create_app(ledger_path=tmp_path / "isolation_api.sqlite3"))

    bad_tenant = client.get("/v1/runs", headers={"X-Tenant-ID": "bad tenant; DROP TABLE"})
    assert bad_tenant.status_code == 400

    pass_res = client.post("/v1/demo/passing", headers={"X-Tenant-ID": "tenant_alpha"})
    assert pass_res.status_code == 200
    pass_data = pass_res.json()
    assert pass_data["verdict"] == "PASS"
    assert pass_data["tenant_id"] == "tenant_alpha"
    alpha_run_id = pass_data["run_id"]

    fail_res = client.post("/v1/demo/showcase_failures", headers={"X-Tenant-ID": "tenant_beta"})
    assert fail_res.status_code == 200
    fail_data = fail_res.json()
    assert fail_data["verdict"] == "FAIL"
    assert fail_data["tenant_id"] == "tenant_beta"
    beta_run_id = fail_data["run_id"]

    verify_payload = {
        "suite_name": "custom-api-suite",
        "steps": [
            {
                "id": "fp32_ok",
                "gate": "precision.float32_stagnation",
                "params": {"base_offset": 0.0, "updates": [0.01, 0.02, 0.03]},
            }
        ],
    }
    verify_res = client.post(
        "/v1/verify",
        json=verify_payload,
        headers={"X-Tenant-ID": "tenant_alpha"},
    )
    assert verify_res.status_code == 200
    assert verify_res.json()["verdict"] == "PASS"

    alpha_list = client.get("/v1/runs", headers={"X-Tenant-ID": "tenant_alpha"})
    assert alpha_list.status_code == 200
    alpha_list_json = alpha_list.json()
    assert alpha_list_json["chain_valid"] is True
    assert alpha_list_json["count"] == 2
    assert all(r["tenant_id"] == "tenant_alpha" for r in alpha_list_json["runs"])

    beta_list = client.get("/v1/runs", headers={"X-Tenant-ID": "tenant_beta"})
    assert beta_list.status_code == 200
    beta_list_json = beta_list.json()
    assert beta_list_json["chain_valid"] is True
    assert beta_list_json["count"] == 1
    assert beta_list_json["runs"][0]["run_id"] == beta_run_id

    # Cross-tenant fetches return strict 404
    assert (
        client.get(
            f"/v1/runs/{beta_run_id}",
            headers={"X-Tenant-ID": "tenant_alpha"},
        ).status_code
        == 404
    )
    assert (
        client.get(
            f"/v1/runs/{beta_run_id}/sarif",
            headers={"X-Tenant-ID": "tenant_alpha"},
        ).status_code
        == 404
    )
    assert (
        client.get(
            f"/v1/runs/{alpha_run_id}",
            headers={"X-Tenant-ID": "tenant_beta"},
        ).status_code
        == 404
    )

    # Authorized tenant fetches report and SARIF 2.1.0 cleanly
    own_report = client.get(f"/v1/runs/{alpha_run_id}", headers={"X-Tenant-ID": "tenant_alpha"})
    assert own_report.status_code == 200
    assert own_report.json()["run_id"] == alpha_run_id

    sarif_res = client.get(
        f"/v1/runs/{beta_run_id}/sarif",
        headers={"X-Tenant-ID": "tenant_beta"},
    )
    assert sarif_res.status_code == 200
    sarif_doc = sarif_res.json()
    assert sarif_doc["version"] == "2.1.0"
    assert len(sarif_doc["runs"][0]["results"]) >= 5

    # Prometheus metrics reflect executed runs and gates
    metrics_res = client.get("/metrics")
    assert metrics_res.status_code == 200
    assert metrics_res.headers["content-type"].startswith("text/plain; version=0.0.4")
    assert 'invaria_runs_total{verdict="PASS"} 2' in metrics_res.text
    assert 'invaria_runs_total{verdict="FAIL"} 1' in metrics_res.text
    assert "invaria_gate_executions_total{" in metrics_res.text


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


def test_fastapi_malformed_parameters_never_return_500(tmp_path: Path) -> None:
    client = TestClient(
        create_app(ledger_path=tmp_path / "fuzz_api.sqlite3"),
        raise_server_exceptions=False,
    )
    fuzz_cases: list[tuple[str, dict[str, Any]]] = [
        ("precision.float32_stagnation", {"updates": "bare_string"}),
        ("precision.float32_stagnation", {"updates": [1.0e308, 1.0e308], "base_offset": 1.0e308}),
        ("precision.krylov_defect", {"matrix_diag": [[1, 2]], "rhs": [1]}),
        ("precision.quantization_collapse", {"fp32_outputs": "abc", "quant_outputs": "def"}),
        ("physics.thermal_conservation", {"temperatures": "abc"}),
        ("physics.jbeam_2000hz_stability", {"nodes": ["not_a_dict"], "beams": [123]}),
        ("physics.degradation_window_drift", {"cycle_indices": "abc"}),
        ("bio.structure_stereochemistry", {"residues": ["not_a_dict"], "polymer_length": -3}),
        ("bio.e3_equivariance", {"rotation_matrix": [[1.0, 2.0], [3.0]]}),
        ("bio.morozov_tomography", {"forward_matrix": [[1.0, 2.0], [3.0]], "tau": -1.0}),
        ("stats.paired_release_gate", {"alpha": 0.0, "target_power": 1.5}),
        ("stats.paired_release_gate", {"wins": True}),
        ("stats.judge_cluster_audit", {"clusters": "1110", "icc": 2.0}),
        ("stats.judge_cluster_audit", {"clusters": [[5, 5], [5, 5]]}),
        ("stats.sample_size_power", {"delta_p": 0.0, "observed_n": -10}),
        ("safety.python_sandbox_diff", {"cases": ["not_a_dict"]}),
        ("safety.pii_masking_roundtrip", {"masked_texts": "bare unmasked string"}),
        (
            "safety.rag_sql_integrity",
            {
                "schema_ddl": "INVALID SQL;;;",
                "fp16_sql_queries": ["SELECT 1"],
                "quant_sql_queries": ["SELECT 1"],
            },
        ),
    ]
    for gate_name, bad_params in fuzz_cases:
        res = client.post(f"/v1/gates/{gate_name}/run", json={"params": bad_params})
        assert res.status_code in (200, 400, 422), (
            f"Unexpected status {res.status_code} for {gate_name}: {res.text}"
        )
        # Ensure response is strictly RFC-8259 JSON without NaN or Infinity
        json.loads(
            res.text,
            parse_constant=lambda c: (_ for _ in ()).throw(
                ValueError(f"Invalid JSON constant {c}")
            ),
        )
