# Copyright 2026 Zuhal Karadavut
# SPDX-License-Identifier: Apache-2.0
"""HTTP route handlers for the Invaria local verification server."""

from __future__ import annotations

from typing import Annotated, Any

from fastapi import Body, Depends, FastAPI, HTTPException, Response
from fastapi.responses import HTMLResponse, PlainTextResponse

from invaria import __version__
from invaria.api.dashboard_html import LOCAL_WEB_HTML
from invaria.api.schemas import (
    _extract_tenant_id,
    _lookup_gate_or_404,
    _MetricsRegistry,
)
from invaria.core.catalog import serialize_gate_catalog_item
from invaria.core.config import SuiteManifest
from invaria.core.models import GateReport, SuiteReport
from invaria.core.registry import list_gates
from invaria.core.runner import run_manifest, run_single_gate
from invaria.demo import run_demo_suite
from invaria.storage.ledger import AuditLedger


def register_routes(
    fastapi_app: FastAPI,
    *,
    ledger: AuditLedger,
    metrics: _MetricsRegistry,
) -> None:
    """Attach health, metrics, gate, suite, and tenant-scoped run routes."""

    @fastapi_app.get("/", response_class=HTMLResponse)
    def local_web_index() -> HTMLResponse:
        return HTMLResponse(content=LOCAL_WEB_HTML)

    @fastapi_app.get("/healthz")
    def healthz() -> dict[str, Any]:
        gates = list_gates()
        return {
            "status": "ok",
            "version": __version__,
            "registered_gates": len(gates),
        }

    @fastapi_app.get("/metrics", response_class=PlainTextResponse)
    def prometheus_metrics() -> Response:
        return Response(
            content=metrics.render_prometheus(),
            media_type="text/plain; version=0.0.4; charset=utf-8",
        )

    @fastapi_app.get("/v1/gates")
    def get_registered_gates() -> list[dict[str, Any]]:
        return [
            {
                "name": g.name,
                "domain": g.domain,
                "description": g.description,
                "source_repos": list(g.source_repos),
            }
            for g in list_gates()
        ]

    @fastapi_app.post("/v1/gates/{gate_name:path}/run", response_model=GateReport)
    def run_single_gate_endpoint(
        gate_name: str,
        tenant_id: Annotated[str, Depends(_extract_tenant_id)],
        payload: Annotated[dict[str, Any] | None, Body()] = None,
    ) -> GateReport:
        del tenant_id
        spec = _lookup_gate_or_404(gate_name)
        if payload is None:
            gate_params: dict[str, Any] = {}
        elif "params" in payload and len(payload) == 1:
            inner = payload["params"]
            if not isinstance(inner, dict):
                raise HTTPException(
                    status_code=400,
                    detail="Field 'params' must decode to a JSON object.",
                )
            gate_params = dict(inner)
        else:
            gate_params = dict(payload)

        try:
            report = run_single_gate(spec.name, gate_params)
        except (ValueError, TypeError, KeyError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        metrics.observe_gate(report)
        return report

    @fastapi_app.get("/v1/gates/{gate_name:path}")
    def get_single_gate_catalog(gate_name: str) -> dict[str, Any]:
        spec = _lookup_gate_or_404(gate_name)
        return serialize_gate_catalog_item(spec)

    @fastapi_app.post("/v1/verify", response_model=SuiteReport)
    def verify_suite(
        manifest: SuiteManifest,
        tenant_id: Annotated[str, Depends(_extract_tenant_id)],
    ) -> SuiteReport:
        scoped_manifest = manifest.model_copy(update={"tenant_id": tenant_id})
        try:
            report = run_manifest(scoped_manifest)
        except (KeyError, ValueError, TypeError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        metrics.observe_suite(report)
        ledger.append_run(report, tenant_id=tenant_id)
        return report

    @fastapi_app.post("/v1/demo/{mode}", response_model=SuiteReport)
    def run_demo_endpoint(
        mode: str,
        tenant_id: Annotated[str, Depends(_extract_tenant_id)],
    ) -> SuiteReport:
        try:
            report = run_demo_suite(mode, tenant_id=tenant_id)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        metrics.observe_suite(report)
        ledger.append_run(report, tenant_id=tenant_id)
        return report

    @fastapi_app.get("/v1/runs")
    def list_tenant_runs(
        tenant_id: Annotated[str, Depends(_extract_tenant_id)],
    ) -> dict[str, Any]:
        records = ledger.list_runs(tenant_id)
        chain_valid = ledger.verify_chain(tenant_id)
        return {
            "tenant_id": tenant_id,
            "chain_valid": chain_valid,
            "count": len(records),
            "runs": [r.to_summary_dict() for r in records],
        }

    @fastapi_app.get("/v1/runs/{run_id}", response_model=SuiteReport)
    def get_tenant_run(
        run_id: str,
        tenant_id: Annotated[str, Depends(_extract_tenant_id)],
    ) -> SuiteReport:
        record = ledger.get_run(tenant_id, run_id)
        if record is None:
            raise HTTPException(status_code=404, detail="Run not found.")
        return record.report

    @fastapi_app.get("/v1/runs/{run_id}/sarif")
    def get_tenant_run_sarif(
        run_id: str,
        tenant_id: Annotated[str, Depends(_extract_tenant_id)],
    ) -> dict[str, Any]:
        record = ledger.get_run(tenant_id, run_id)
        if record is None:
            raise HTTPException(status_code=404, detail="Run not found.")
        return record.report.to_sarif()

    @fastapi_app.get("/v1/runs/{run_id}/physdeck")
    def get_tenant_run_physdeck(
        run_id: str,
        tenant_id: Annotated[str, Depends(_extract_tenant_id)],
    ) -> dict[str, Any]:
        record = ledger.get_run(tenant_id, run_id)
        if record is None:
            raise HTTPException(status_code=404, detail="Run not found.")
        return record.report.to_physdeck_trace()
