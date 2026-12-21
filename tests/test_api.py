"""FastAPI local web interface, W3C traceparent, Prometheus metrics, and RLS isolation tests."""

from __future__ import annotations

import re
from pathlib import Path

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
        "version": "1.1.1",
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
