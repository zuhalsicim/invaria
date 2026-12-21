# Copyright 2026 Zuhal Karadavut
# SPDX-License-Identifier: Apache-2.0
"""Declarative TOML and dict manifest configuration loader for Invaria suites."""

from __future__ import annotations

import tomllib
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class GateInvocationConfig(BaseModel):
    """Single gate step inside an Invaria suite manifest."""

    model_config = ConfigDict(frozen=True)

    id: str = Field(..., min_length=1)
    gate: str = Field(..., min_length=2)
    params: dict[str, Any] = Field(default_factory=dict)


class SuiteManifest(BaseModel):
    """Top-level declarative verification suite configuration (`invaria.toml`)."""

    model_config = ConfigDict(frozen=True)

    suite_name: str = Field(default="invaria-suite", min_length=1)
    tenant_id: str = Field(default="default", min_length=1)
    steps: tuple[GateInvocationConfig, ...] = Field(..., min_length=1)

    @classmethod
    def from_toml_file(cls, path: Path) -> tuple[SuiteManifest, Path]:
        raw = tomllib.loads(path.read_text(encoding="utf-8"))
        suite_section = raw.get("suite", {})
        steps_raw = raw.get("steps", [])
        manifest = cls(
            suite_name=str(suite_section.get("name", path.stem)),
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
        return manifest, path.resolve().parent
