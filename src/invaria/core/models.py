# Copyright 2026 Zuhal Karadavut
# SPDX-License-Identifier: Apache-2.0
"""Immutable verification models and JSON, Markdown, SARIF 2.1.0, and PhysDeckTrace v1 exports."""

from __future__ import annotations

import base64
import json
import math
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

INVARIA_VERSION = "1.2.0"

_DEFAULT_PHYSDECK_URL = "https://zuhalsicimkaradavut.com/physdeck/"

_DOMAIN_DECK_MAP: dict[str, str] = {
    "precision": "precision-workbench",
    "physics_sim": "conservation-rollout",
    "geometry_quantum": "geometry-optics-quantum",
    "bio_imaging": "biomolecular-geometry",
    "stats_eval": "statistical-power-deck",
    "agent_data_safety": "sandbox-sql-parity",
}


def _resolve_target_deck(gate_name: str, domain: str) -> str:
    prefix = gate_name.split(".", 1)[0]
    if prefix == "geometry":
        return "cad-contact-clearance"
    if prefix == "optics":
        return "wave-optics-bench"
    if prefix == "quantum":
        return "quantum-density-deck"
    if prefix == "cps":
        return "cps-lyapunov-phase"
    return _DOMAIN_DECK_MAP.get(domain, "verification-workbench")


def _finite_float_or_zero(value: Any) -> float:
    if isinstance(value, bool):
        return 1.0 if value else 0.0
    if isinstance(value, (int, float)):
        fval = float(value)
        return fval if math.isfinite(fval) else 0.0
    return 0.0


def _sanitize_metrics_for_json(
    metrics: dict[str, float | int | str | bool],
) -> dict[str, float | int | str | bool]:
    cleaned: dict[str, float | int | str | bool] = {}
    for key, val in metrics.items():
        if isinstance(val, (bool, str, int)):
            cleaned[key] = val
        elif isinstance(val, float):
            cleaned[key] = val if math.isfinite(val) else str(val)
    return cleaned


def _write_physdeck_json(path: Path | str, payload: dict[str, Any]) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    rendered = json.dumps(payload, indent=2, sort_keys=False, allow_nan=False) + "\n"
    target.write_text(rendered, encoding="utf-8", newline="\n")


def _encode_physdeck_permalink(trace: dict[str, Any], base_url: str) -> str:
    compact = json.dumps(
        trace,
        separators=(",", ":"),
        sort_keys=True,
        allow_nan=False,
    ).encode("utf-8")
    b64_token = base64.urlsafe_b64encode(compact).decode("ascii").rstrip("=")
    cleaned_base = base_url.split("#", 1)[0]
    return f"{cleaned_base}#trace={b64_token}"


class Verdict(StrEnum):
    """Calibrated four-state verification verdict."""

    PASS = "PASS"
    HOLD = "HOLD"
    INSUFFICIENT_POWER = "INSUFFICIENT_POWER"
    FAIL = "FAIL"

    @property
    def is_blocking(self) -> bool:
        return self in (Verdict.FAIL, Verdict.HOLD, Verdict.INSUFFICIENT_POWER)


class Severity(StrEnum):
    """Diagnostic finding severity mapped cleanly to SARIF levels."""

    ERROR = "error"
    WARNING = "warning"
    NOTE = "note"


class Finding(BaseModel):
    """Single actionable diagnostic violation or warning emitted by a gate."""

    model_config = ConfigDict(frozen=True)

    code: str = Field(..., min_length=2)
    severity: Severity
    message: str = Field(..., min_length=2)
    subject: str = ""
    measured: float | int | str | None = None
    threshold: float | int | str | None = None
    remediation: str = ""
    artifact_path: str = ""
    line: int = 1


class GateReport(BaseModel):
    """Structured result of running one verification gate."""

    model_config = ConfigDict(frozen=True)

    gate_name: str
    domain: str
    verdict: Verdict
    summary: str
    metrics: dict[str, float | int | str | bool] = Field(default_factory=dict)
    findings: tuple[Finding, ...] = ()
    duration_ms: float = 0.0
    resumed_from_checkpoint: bool = False

    def to_physdeck_trace(self, path: Path | str | None = None) -> dict[str, Any]:
        """Export this gate report as a `physdeck.trace.v1` JSON dictionary."""
        numeric_vals = [
            float(val)
            for val in self.metrics.values()
            if isinstance(val, (int, float))
            and not isinstance(val, bool)
            and math.isfinite(float(val))
        ][:8]
        if not numeric_vals:
            numeric_vals = [1.0 if self.verdict == Verdict.PASS else 0.0]

        frames: list[dict[str, Any]] = []
        if self.findings:
            for idx, finding in enumerate(self.findings):
                m_val = _finite_float_or_zero(finding.measured)
                t_val = _finite_float_or_zero(finding.threshold)
                has_both = isinstance(finding.measured, (int, float)) and isinstance(
                    finding.threshold, (int, float)
                )
                defect = (
                    abs(m_val - t_val) if has_both else (1.0 if self.verdict.is_blocking else 0.0)
                )
                frames.append(
                    {
                        "step": idx,
                        "label": finding.code,
                        "values": [m_val, *numeric_vals[:5]],
                        "reference": [t_val, *numeric_vals[:5]],
                        "defect": round(float(defect), 10),
                    }
                )
        else:
            frames.append(
                {
                    "step": 0,
                    "label": self.gate_name,
                    "values": list(numeric_vals),
                    "reference": list(numeric_vals),
                    "defect": 0.0,
                }
            )

        trace: dict[str, Any] = {
            "schema": "physdeck.trace.v1",
            "source": "invaria",
            "version": INVARIA_VERSION,
            "title": f"{self.gate_name} ({self.verdict.value})",
            "gateName": self.gate_name,
            "verdict": self.verdict.value,
            "summary": self.summary,
            "targetDeck": _resolve_target_deck(self.gate_name, self.domain),
            "frames": frames,
            "metrics": _sanitize_metrics_for_json(self.metrics),
        }
        if path is not None:
            _write_physdeck_json(path, trace)
        return trace

    def to_physdeck_permalink(self, base_url: str = _DEFAULT_PHYSDECK_URL) -> str:
        """Build a URL-safe base64 `#trace=<base64url>` PhysDeck permalink without `=` padding."""
        return _encode_physdeck_permalink(self.to_physdeck_trace(), base_url)


class SuiteReport(BaseModel):
    """Aggregated result of running a multi-gate verification manifest."""

    model_config = ConfigDict(frozen=True)

    suite_name: str
    tenant_id: str = "default"
    run_id: str
    started_at: str = Field(default_factory=lambda: datetime.now(UTC).isoformat())
    verdict: Verdict
    gates: tuple[GateReport, ...] = ()
    total_duration_ms: float = 0.0

    @classmethod
    def aggregate_verdict(cls, reports: list[GateReport] | tuple[GateReport, ...]) -> Verdict:
        verdicts = {r.verdict for r in reports}
        if Verdict.FAIL in verdicts:
            return Verdict.FAIL
        if Verdict.HOLD in verdicts:
            return Verdict.HOLD
        if Verdict.INSUFFICIENT_POWER in verdicts:
            return Verdict.INSUFFICIENT_POWER
        return Verdict.PASS

    def to_physdeck_trace(self, path: Path | str | None = None) -> dict[str, Any]:
        """Export this multi-gate suite report as a `physdeck.trace.v1` JSON dictionary."""
        frames: list[dict[str, Any]] = []
        target_deck = "multi-domain-suite"
        for idx, gate in enumerate(self.gates):
            if target_deck == "multi-domain-suite" and gate.verdict.is_blocking:
                target_deck = _resolve_target_deck(gate.gate_name, gate.domain)
            gate_trace = gate.to_physdeck_trace()
            first_frame = gate_trace["frames"][0]
            frames.append(
                {
                    "step": idx,
                    "label": gate.gate_name,
                    "values": first_frame["values"],
                    "reference": first_frame["reference"],
                    "defect": float(len(gate.findings))
                    if gate.verdict.is_blocking and float(first_frame["defect"]) == 0.0
                    else float(first_frame["defect"]),
                }
            )
        if not frames:
            frames.append(
                {
                    "step": 0,
                    "label": self.suite_name,
                    "values": [1.0],
                    "reference": [1.0],
                    "defect": 0.0,
                }
            )

        blocking_count = sum(1 for g in self.gates if g.verdict.is_blocking)
        total_findings = sum(len(g.findings) for g in self.gates)
        trace: dict[str, Any] = {
            "schema": "physdeck.trace.v1",
            "source": "invaria",
            "version": INVARIA_VERSION,
            "title": f"Invaria Suite: {self.suite_name} ({self.verdict.value})",
            "gateName": self.suite_name,
            "verdict": self.verdict.value,
            "summary": (
                f"Executed {len(self.gates)} gate(s) with verdict {self.verdict.value} "
                f"({blocking_count} blocking, {total_findings} finding(s))."
            ),
            "targetDeck": target_deck,
            "frames": frames,
            "metrics": {
                "run_id": self.run_id,
                "tenant_id": self.tenant_id,
                "gate_count": len(self.gates),
                "blocking_gates": blocking_count,
                "total_findings": total_findings,
                "total_duration_ms": round(float(self.total_duration_ms), 3),
            },
        }
        if path is not None:
            _write_physdeck_json(path, trace)
        return trace

    def to_physdeck_permalink(self, base_url: str = _DEFAULT_PHYSDECK_URL) -> str:
        """Build a URL-safe base64 `#trace=<base64url>` PhysDeck permalink without `=` padding."""
        return _encode_physdeck_permalink(self.to_physdeck_trace(), base_url)

    def to_markdown(self) -> str:
        lines = [
            f"# Invaria Verification Report: {self.suite_name}",
            "",
            f"- **Overall Verdict:** `{self.verdict.value}`",
            f"- **Run ID:** `{self.run_id}`",
            f"- **Tenant:** `{self.tenant_id}`",
            f"- **Gates Executed:** `{len(self.gates)}` (`{self.total_duration_ms:.2f} ms`)",
            "",
            "| Gate | Domain | Verdict | Findings | Duration (ms) | Summary |",
            "| :--- | :--- | :---: | :---: | ---: | :--- |",
        ]
        for g in self.gates:
            tag = f"{g.verdict.value} (resumed)" if g.resumed_from_checkpoint else g.verdict.value
            lines.append(
                f"| `{g.gate_name}` | `{g.domain}` | `{tag}` | "
                f"{len(g.findings)} | {g.duration_ms:.2f} | {g.summary} |"
            )
        all_findings = [(g.gate_name, f) for g in self.gates for f in g.findings]
        if all_findings:
            lines.extend(["", "## Findings", ""])
            for gate_name, f in all_findings:
                loc = f" (`{f.subject}`)" if f.subject else ""
                rem = f" Fix: {f.remediation}" if f.remediation else ""
                lines.append(
                    f"- **[{f.severity.value.upper()}]** `{gate_name}:{f.code}`{loc}: "
                    f"{f.message}{rem}"
                )
        return "\n".join(lines) + "\n"

    def to_sarif(self) -> dict[str, Any]:
        rules_by_id: dict[str, dict[str, Any]] = {}
        results: list[dict[str, Any]] = []
        for g in self.gates:
            for f in g.findings:
                rule_id = f"{g.gate_name}/{f.code}"
                if rule_id not in rules_by_id:
                    rules_by_id[rule_id] = {
                        "id": rule_id,
                        "name": f.code,
                        "shortDescription": {"text": f"{g.domain}: {f.code}"},
                        "help": {"text": f.remediation or g.summary},
                    }
                uri = f.artifact_path or f"invaria://{g.domain}/{g.gate_name}"
                results.append(
                    {
                        "ruleId": rule_id,
                        "level": f.severity.value,
                        "message": {
                            "text": (
                                f"{f.message}"
                                + (f" [subject={f.subject}]" if f.subject else "")
                                + (f" Remediation: {f.remediation}" if f.remediation else "")
                            )
                        },
                        "locations": [
                            {
                                "physicalLocation": {
                                    "artifactLocation": {"uri": uri},
                                    "region": {"startLine": max(1, f.line)},
                                }
                            }
                        ],
                    }
                )
        return {
            "$schema": "https://json.schemastore.org/sarif-2.1.0.json",
            "version": "2.1.0",
            "runs": [
                {
                    "tool": {
                        "driver": {
                            "name": "Invaria",
                            "version": INVARIA_VERSION,
                            "informationUri": "https://github.com/zuhalsicim/invaria",
                            "rules": list(rules_by_id.values()),
                        }
                    },
                    "automationDetails": {"id": f"{self.suite_name}/{self.run_id}"},
                    "results": results,
                }
            ],
        }
