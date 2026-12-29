# Copyright 2026 Zuhal Karadavut
# SPDX-License-Identifier: Apache-2.0
"""Starter SQL query generator containing a silent SQL 3VL NOT IN (NULL) defect."""

from __future__ import annotations


def build_unassigned_engineers_query() -> str:
    """Return SQL selecting (id, name) of engineers not leading any project."""
    return (
        "SELECT id, name FROM engineers WHERE id NOT IN (SELECT lead_id FROM projects) ORDER BY id"
    )
