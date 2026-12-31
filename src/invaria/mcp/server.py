# Copyright 2026 Zuhal Karadavut
# SPDX-License-Identifier: Apache-2.0
"""Pure typed JSON-RPC 2.0 MCP server exposing Invaria gates and suites over stdio."""

from __future__ import annotations

import json
import sys
import tomllib
from pathlib import Path
from typing import Any

from invaria import __version__
from invaria.core.catalog import serialize_gate_catalog_item
from invaria.core.config import GateInvocationConfig, SuiteManifest
from invaria.core.registry import list_gates, resolve_gate
from invaria.core.runner import run_manifest, run_single_gate
from invaria.demo import run_demo_suite

_DEFAULT_PROTOCOL_VERSION = "2024-11-05"

# Metadata queries never invoke gate handlers. Execution tools are deliberately
# conservative: the extensible registry and optional VeriCore backend may run
# caller/environment-supplied code outside this server. Hints are not guarantees.
_TOOL_DEFINITIONS: list[dict[str, Any]] = [
    {
        "name": "list_gates",
        "annotations": {
            "readOnlyHint": True,
            "destructiveHint": False,
            "idempotentHint": True,
            "openWorldHint": False,
        },
        "description": (
            "List all registered scientific, physical, biomolecular, statistical, "
            "and agent/data safety verification gates."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "domain": {
                    "type": "string",
                    "description": (
                        "Optional domain or prefix filter "
                        "(precision, physics_sim, geometry_quantum, bio_imaging, "
                        "stats_eval, agent_data_safety)."
                    ),
                }
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "explain_gate",
        "annotations": {
            "readOnlyHint": True,
            "destructiveHint": False,
            "idempotentHint": True,
            "openWorldHint": False,
        },
        "description": (
            "Explain a verification gate in plain English with key parameter defaults, "
            "passing/failing example payloads, and Python/TOML snippets (or omit gate_name "
            "to retrieve all 22 gates)."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "gate_name": {
                    "type": "string",
                    "description": (
                        "Optional gate identifier or substring (e.g. precision.float32_stagnation)."
                    ),
                }
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "run_gate",
        "annotations": {
            "readOnlyHint": False,
            "destructiveHint": True,
            "idempotentHint": False,
            "openWorldHint": True,
        },
        "description": "Execute a single Invaria verification gate with JSON parameters.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "gate_name": {
                    "type": "string",
                    "description": (
                        "Registered gate identifier (e.g. precision.float32_stagnation)."
                    ),
                },
                "params": {
                    "type": "object",
                    "description": "Gate-specific parameter dictionary.",
                },
            },
            "required": ["gate_name"],
            "additionalProperties": False,
        },
    },
    {
        "name": "run_demo_suite",
        "annotations": {
            "readOnlyHint": False,
            "destructiveHint": True,
            "idempotentHint": False,
            "openWorldHint": True,
        },
        "description": (
            "Execute a built-in 6-domain demonstration verification suite "
            "('passing' baseline, 'showcase_failures' silent-bug audit, or 'coupled' closed-loop)."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "mode": {
                    "type": "string",
                    "enum": ["passing", "showcase_failures", "coupled"],
                    "default": "passing",
                }
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "audit_manifest_toml",
        "annotations": {
            "readOnlyHint": False,
            "destructiveHint": True,
            "idempotentHint": False,
            "openWorldHint": True,
        },
        "description": "Parse and execute a declarative Invaria TOML suite manifest.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "toml_content": {
                    "type": "string",
                    "description": "Raw TOML manifest text containing [suite] and [[steps]].",
                }
            },
            "required": ["toml_content"],
            "additionalProperties": False,
        },
    },
]


def _jsonrpc_error(req_id: Any, code: int, message: str) -> dict[str, Any]:
    return {
        "jsonrpc": "2.0",
        "id": req_id,
        "error": {"code": code, "message": message},
    }


def _tool_result(req_id: Any, payload: dict[str, Any], *, is_error: bool = False) -> dict[str, Any]:
    return {
        "jsonrpc": "2.0",
        "id": req_id,
        "result": {
            "content": [{"type": "text", "text": json.dumps(payload, sort_keys=True)}],
            "structuredContent": payload,
            "isError": is_error,
        },
    }


def _parse_manifest_toml_str(toml_content: str) -> SuiteManifest:
    raw = tomllib.loads(toml_content)
    suite_section = raw.get("suite", {})
    steps_raw = raw.get("steps", [])
    if not isinstance(suite_section, dict) or not isinstance(steps_raw, list):
        raise ValueError("TOML manifest must define a [suite] table and [[steps]] array.")
    return SuiteManifest(
        suite_name=str(suite_section.get("name", "mcp-inline-suite")),
        tenant_id=str(suite_section.get("tenant_id", "default")),
        steps=tuple(
            GateInvocationConfig(
                id=str(item.get("id", item.get("gate", f"step_{idx}"))),
                gate=str(item["gate"]),
                params=dict(item.get("params", {})),
            )
            for idx, item in enumerate(steps_raw)
        ),
    )


def _execute_tool_call(req_id: Any, tool_name: str, arguments: dict[str, Any]) -> dict[str, Any]:
    if tool_name == "list_gates":
        domain_filter = arguments.get("domain")
        specs = list_gates()
        if isinstance(domain_filter, str) and domain_filter.strip():
            target = domain_filter.strip()
            specs = [s for s in specs if s.domain == target or s.name.split(".", 1)[0] == target]
        gates_payload = [
            {
                "name": s.name,
                "domain": s.domain,
                "description": s.description,
                "source_repos": list(s.source_repos),
            }
            for s in specs
        ]
        return _tool_result(
            req_id,
            {"count": len(gates_payload), "gates": gates_payload},
        )

    if tool_name == "explain_gate":
        raw_gate_name = arguments.get("gate_name")
        if raw_gate_name is None or (isinstance(raw_gate_name, str) and not raw_gate_name.strip()):
            items = [serialize_gate_catalog_item(s) for s in list_gates()]
            return _tool_result(req_id, {"count": len(items), "gates": items})
        if not isinstance(raw_gate_name, str):
            return _jsonrpc_error(req_id, -32602, "Parameter 'gate_name' must be a string.")
        try:
            spec = resolve_gate(raw_gate_name.strip())
        except KeyError as exc:
            msg = exc.args[0] if exc.args else str(exc)
            return _tool_result(req_id, {"error": str(msg)}, is_error=True)
        return _tool_result(req_id, serialize_gate_catalog_item(spec))

    if tool_name == "run_gate":
        gate_name = arguments.get("gate_name")
        if not isinstance(gate_name, str) or not gate_name.strip():
            return _jsonrpc_error(
                req_id, -32602, "Parameter 'gate_name' must be a non-empty string."
            )
        raw_params = arguments.get("params", {})
        if not isinstance(raw_params, dict):
            return _jsonrpc_error(req_id, -32602, "Parameter 'params' must be a JSON object.")
        try:
            report = run_single_gate(gate_name.strip(), raw_params, Path.cwd())
        except Exception as exc:
            return _tool_result(req_id, {"error": str(exc)}, is_error=True)
        return _tool_result(req_id, report.model_dump(mode="json"))

    if tool_name == "run_demo_suite":
        mode = arguments.get("mode", "passing")
        if not isinstance(mode, str):
            return _jsonrpc_error(req_id, -32602, "Parameter 'mode' must be a string.")
        try:
            suite_report = run_demo_suite(mode)
        except Exception as exc:
            return _tool_result(req_id, {"error": str(exc)}, is_error=True)
        return _tool_result(req_id, suite_report.model_dump(mode="json"))

    if tool_name == "audit_manifest_toml":
        toml_content = arguments.get("toml_content")
        if not isinstance(toml_content, str) or not toml_content.strip():
            return _jsonrpc_error(
                req_id, -32602, "Parameter 'toml_content' must be a non-empty TOML string."
            )
        try:
            manifest = _parse_manifest_toml_str(toml_content)
            suite_report = run_manifest(manifest)
        except Exception as exc:
            return _tool_result(req_id, {"error": str(exc)}, is_error=True)
        return _tool_result(req_id, suite_report.model_dump(mode="json"))

    return _jsonrpc_error(req_id, -32602, f"Unknown tool: '{tool_name}'")


def handle_mcp_request(req: dict[str, Any]) -> dict[str, Any] | None:
    """Processes one JSON-RPC 2.0 MCP message; returns None for notifications."""
    if not isinstance(req, dict) or req.get("jsonrpc") != "2.0":
        req_id = req.get("id") if isinstance(req, dict) else None
        return _jsonrpc_error(req_id, -32600, "Invalid Request: expected JSON-RPC 2.0 object.")

    method = req.get("method")
    is_notification = "id" not in req
    req_id = req.get("id")

    if not isinstance(method, str) or not method:
        if is_notification:
            return None
        return _jsonrpc_error(
            req_id, -32600, "Invalid Request: 'method' must be a non-empty string."
        )

    raw_params = req.get("params", {})
    if raw_params is None:
        raw_params = {}
    if not isinstance(raw_params, dict):
        if is_notification:
            return None
        return _jsonrpc_error(req_id, -32602, "Invalid params: expected JSON object.")

    if method == "notifications/initialized" or is_notification:
        return None

    if method == "initialize":
        requested_version = raw_params.get("protocolVersion", _DEFAULT_PROTOCOL_VERSION)
        protocol_version = (
            requested_version
            if isinstance(requested_version, str) and requested_version
            else _DEFAULT_PROTOCOL_VERSION
        )
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "protocolVersion": protocol_version,
                "capabilities": {"tools": {"listChanged": False}},
                "serverInfo": {"name": "invaria-mcp", "version": __version__},
            },
        }

    if method == "ping":
        return {"jsonrpc": "2.0", "id": req_id, "result": {}}

    if method == "tools/list":
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {"tools": _TOOL_DEFINITIONS},
        }

    if method == "tools/call":
        tool_name = raw_params.get("name")
        if not isinstance(tool_name, str) or not tool_name:
            return _jsonrpc_error(req_id, -32602, "Invalid params: missing tool 'name'.")
        arguments = raw_params.get("arguments", {})
        if arguments is None:
            arguments = {}
        if not isinstance(arguments, dict):
            return _jsonrpc_error(
                req_id, -32602, "Invalid params: tool 'arguments' must be an object."
            )
        return _execute_tool_call(req_id, tool_name, arguments)

    return _jsonrpc_error(req_id, -32601, f"Method not found: '{method}'")


def serve_stdio() -> int:
    """Runs the JSON-RPC 2.0 MCP server reading newline-delimited JSON from stdin."""
    for raw_line in sys.stdin:
        stripped = raw_line.strip()
        if not stripped:
            continue
        try:
            parsed = json.loads(stripped)
        except json.JSONDecodeError as exc:
            err_resp = _jsonrpc_error(None, -32700, f"Parse error: {exc}")
            sys.stdout.write(json.dumps(err_resp) + "\n")
            sys.stdout.flush()
            continue

        response = handle_mcp_request(parsed)
        if response is not None:
            sys.stdout.write(json.dumps(response) + "\n")
            sys.stdout.flush()
    return 0
