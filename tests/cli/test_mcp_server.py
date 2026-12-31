# Copyright 2026 Zuhal Karadavut
# SPDX-License-Identifier: Apache-2.0
"""JSON-RPC 2.0 Model Context Protocol (MCP) stdio server tests."""

from __future__ import annotations

import io
import json
from pathlib import Path
from typing import Any

import pytest

from invaria.mcp.server import handle_mcp_request, serve_stdio


def test_mcp_initialize_notifications_ping_and_tools_list() -> None:
    init_resp = handle_mcp_request(
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {"protocolVersion": "2024-11-05"},
        }
    )
    assert init_resp is not None
    assert init_resp["id"] == 1
    assert init_resp["result"]["protocolVersion"] == "2024-11-05"
    assert init_resp["result"]["serverInfo"]["name"] == "invaria-mcp"

    notif_resp = handle_mcp_request({"jsonrpc": "2.0", "method": "notifications/initialized"})
    assert notif_resp is None

    ping_resp = handle_mcp_request({"jsonrpc": "2.0", "id": 2, "method": "ping"})
    assert ping_resp == {"jsonrpc": "2.0", "id": 2, "result": {}}

    list_resp = handle_mcp_request({"jsonrpc": "2.0", "id": 3, "method": "tools/list"})
    assert list_resp is not None
    tool_names = {t["name"] for t in list_resp["result"]["tools"]}
    assert tool_names == {
        "list_gates",
        "explain_gate",
        "run_gate",
        "run_demo_suite",
        "audit_manifest_toml",
    }


def test_mcp_tool_annotations_over_stdio(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        "sys.stdin",
        io.StringIO(
            json.dumps(
                {
                    "jsonrpc": "2.0",
                    "id": 1,
                    "method": "initialize",
                    "params": {"protocolVersion": "2025-03-26"},
                }
            )
            + "\n"
            + json.dumps({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
            + "\n"
        ),
    )
    stdout_buf = io.StringIO()
    monkeypatch.setattr("sys.stdout", stdout_buf)

    assert serve_stdio() == 0
    init_resp, list_resp = (json.loads(line) for line in stdout_buf.getvalue().splitlines())
    assert init_resp["result"]["protocolVersion"] == "2025-03-26"
    tools = {tool["name"]: tool["annotations"] for tool in list_resp["result"]["tools"]}

    assert set(tools) == {
        "list_gates",
        "explain_gate",
        "run_gate",
        "run_demo_suite",
        "audit_manifest_toml",
    }
    for name in ("list_gates", "explain_gate"):
        assert tools[name] == {
            "readOnlyHint": True,
            "destructiveHint": False,
            "idempotentHint": True,
            "openWorldHint": False,
        }
    for name in ("run_gate", "run_demo_suite", "audit_manifest_toml"):
        assert tools[name] == {
            "readOnlyHint": False,
            "destructiveHint": True,
            "idempotentHint": False,
            "openWorldHint": True,
        }
    assert all(type(value) is bool for hints in tools.values() for value in hints.values())


def test_mcp_tools_call_roundtrips() -> None:
    gates_resp = handle_mcp_request(
        {
            "jsonrpc": "2.0",
            "id": "g-1",
            "method": "tools/call",
            "params": {"name": "list_gates", "arguments": {}},
        }
    )
    assert gates_resp is not None
    assert gates_resp["result"]["isError"] is False
    gates_payload: dict[str, Any] = json.loads(gates_resp["result"]["content"][0]["text"])
    assert gates_payload["count"] == 22

    explain_resp = handle_mcp_request(
        {
            "jsonrpc": "2.0",
            "id": "g-explain",
            "method": "tools/call",
            "params": {
                "name": "explain_gate",
                "arguments": {"gate_name": "precision.float32_stagnation"},
            },
        }
    )
    assert explain_resp is not None
    assert explain_resp["result"]["isError"] is False
    explained = explain_resp["result"]["structuredContent"]
    assert explained["name"] == "precision.float32_stagnation"
    assert len(explained["plain_why"]) > 20
    assert "invaria.check" in explained["python_snippet"]

    gate_resp = handle_mcp_request(
        {
            "jsonrpc": "2.0",
            "id": "g-2",
            "method": "tools/call",
            "params": {
                "name": "run_gate",
                "arguments": {
                    "gate_name": "precision.float32_stagnation",
                    "params": {"base_offset": 0.0, "updates": [0.01, 0.02, 0.03]},
                },
            },
        }
    )
    assert gate_resp is not None
    assert gate_resp["result"]["isError"] is False
    assert gate_resp["result"]["structuredContent"]["verdict"] == "PASS"

    demo_pass = handle_mcp_request(
        {
            "jsonrpc": "2.0",
            "id": "g-3",
            "method": "tools/call",
            "params": {"name": "run_demo_suite", "arguments": {"mode": "passing"}},
        }
    )
    assert demo_pass is not None
    assert demo_pass["result"]["isError"] is False
    assert demo_pass["result"]["structuredContent"]["verdict"] == "PASS"

    demo_fail = handle_mcp_request(
        {
            "jsonrpc": "2.0",
            "id": "g-4",
            "method": "tools/call",
            "params": {
                "name": "run_demo_suite",
                "arguments": {"mode": "showcase_failures"},
            },
        }
    )
    assert demo_fail is not None
    assert demo_fail["result"]["isError"] is False
    assert demo_fail["result"]["structuredContent"]["verdict"] == "FAIL"

    example_toml = (Path(__file__).resolve().parents[2] / "examples" / "invaria.toml").read_text(
        encoding="utf-8"
    )
    toml_resp = handle_mcp_request(
        {
            "jsonrpc": "2.0",
            "id": "g-5",
            "method": "tools/call",
            "params": {
                "name": "audit_manifest_toml",
                "arguments": {"toml_content": example_toml},
            },
        }
    )
    assert toml_resp is not None
    assert toml_resp["result"]["isError"] is False
    assert toml_resp["result"]["structuredContent"]["verdict"] == "PASS"


def test_mcp_error_handling_and_stdio_loop(monkeypatch: pytest.MonkeyPatch) -> None:
    bad_ver = handle_mcp_request({"jsonrpc": "1.0", "id": 10, "method": "ping"})
    assert bad_ver is not None and bad_ver["error"]["code"] == -32600

    unknown_method = handle_mcp_request({"jsonrpc": "2.0", "id": 11, "method": "resources/unknown"})
    assert unknown_method is not None and unknown_method["error"]["code"] == -32601

    unknown_tool = handle_mcp_request(
        {
            "jsonrpc": "2.0",
            "id": 12,
            "method": "tools/call",
            "params": {"name": "nonexistent_tool", "arguments": {}},
        }
    )
    assert unknown_tool is not None and unknown_tool["error"]["code"] == -32602

    missing_gate_arg = handle_mcp_request(
        {
            "jsonrpc": "2.0",
            "id": 13,
            "method": "tools/call",
            "params": {"name": "run_gate", "arguments": {}},
        }
    )
    assert missing_gate_arg is not None and missing_gate_arg["error"]["code"] == -32602

    unknown_gate = handle_mcp_request(
        {
            "jsonrpc": "2.0",
            "id": 14,
            "method": "tools/call",
            "params": {
                "name": "run_gate",
                "arguments": {"gate_name": "unknown.nonexistent_gate"},
            },
        }
    )
    assert unknown_gate is not None
    assert unknown_gate["result"]["isError"] is True

    stdin_buf = io.StringIO(
        "\n".join(
            [
                "{not-json",
                json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized"}),
                json.dumps({"jsonrpc": "2.0", "id": 99, "method": "ping"}),
            ]
        )
        + "\n"
    )
    stdout_buf = io.StringIO()
    monkeypatch.setattr("sys.stdin", stdin_buf)
    monkeypatch.setattr("sys.stdout", stdout_buf)

    rc = serve_stdio()
    assert rc == 0
    out_lines = [json.loads(line) for line in stdout_buf.getvalue().splitlines() if line]
    assert len(out_lines) == 2
    assert out_lines[0]["error"]["code"] == -32700
    assert out_lines[1] == {"jsonrpc": "2.0", "id": 99, "result": {}}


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
