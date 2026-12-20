"""Immutable verification models and JSON, Markdown, and SARIF 2.1.0 renderers."""

from __future__ import annotations

from datetime import UTC, datetime
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

INVARIA_VERSION = "1.0.3"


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
