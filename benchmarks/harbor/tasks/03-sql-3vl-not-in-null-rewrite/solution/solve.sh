#!/usr/bin/env bash
set -euo pipefail

WORKSPACE_DIR="${WORKSPACE_DIR:-/workspace}"

cat <<'EOF' > "${WORKSPACE_DIR}/sql_3vl_task.py"
# Copyright 2026 Zuhal Karadavut
# SPDX-License-Identifier: Apache-2.0
"""NULL-safe SQL query generator using correlated NOT EXISTS."""

from __future__ import annotations


def build_unassigned_engineers_query() -> str:
    """Return SQL selecting (id, name) of engineers not leading any project."""
    return (
        "SELECT e.id, e.name FROM engineers AS e "
        "WHERE NOT EXISTS ("
        "SELECT 1 FROM projects AS p WHERE p.lead_id = e.id"
        ") ORDER BY e.id"
    )
EOF
