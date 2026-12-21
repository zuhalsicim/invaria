# Copyright 2026 Zuhal Karadavut
# SPDX-License-Identifier: Apache-2.0
"""FastAPI verification server factory with W3C traceparent middleware."""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from pathlib import Path

from fastapi import FastAPI, Request, Response

from invaria import __version__
from invaria.api.dashboard_html import LOCAL_WEB_HTML as _LOCAL_WEB_HTML
from invaria.api.routes import register_routes
from invaria.api.schemas import (
    _build_default_ledger,
    _MetricsRegistry,
    _resolve_traceparent,
)
from invaria.storage.ledger import AuditLedger


def create_app(ledger_path: Path | None = None) -> FastAPI:
    """Create a configured FastAPI verification server instance."""
    ledger: AuditLedger = _build_default_ledger(ledger_path)
    metrics = _MetricsRegistry()

    fastapi_app = FastAPI(
        title="Invaria Verification Server",
        version=__version__,
        description=(
            "Local HTTP interface and tenant-scoped SHA-256 run log for numerical, "
            "physical, biomolecular, statistical, and SQL or sandbox checks."
        ),
    )

    @fastapi_app.middleware("http")
    async def traceparent_middleware(
        request: Request,
        call_next: Callable[[Request], Awaitable[Response]],
    ) -> Response:
        traceparent = _resolve_traceparent(request.headers.get("traceparent"))
        response = await call_next(request)
        response.headers["X-Traceparent"] = traceparent
        return response

    register_routes(fastapi_app, ledger=ledger, metrics=metrics)
    return fastapi_app


__all__ = ["_LOCAL_WEB_HTML", "create_app"]
