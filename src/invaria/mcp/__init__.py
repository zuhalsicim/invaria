# Copyright 2026 Zuhal Karadavut
# SPDX-License-Identifier: Apache-2.0
"""Standards-compliant JSON-RPC 2.0 Model Context Protocol (MCP) server for Invaria."""

from invaria.mcp.server import handle_mcp_request, serve_stdio

__all__ = ["handle_mcp_request", "serve_stdio"]
