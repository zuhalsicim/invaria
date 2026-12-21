# Copyright 2026 Zuhal Karadavut
# SPDX-License-Identifier: Apache-2.0
"""PII entity leak scanner and placeholder roundtrip retention gate."""

from __future__ import annotations

import math
import re
from collections import Counter
from pathlib import Path
from typing import Any

from invaria.core.models import Finding, GateReport, Severity, Verdict
from invaria.core.registry import register_gate
from invaria.packs.agent_data_safety._sandbox_guards import (
    _DOMAIN,
    _ensure_sequence_not_scalar_container,
)

_PLACEHOLDER_RE = re.compile(r"\[PII(?:_[A-Za-z0-9_:-]+)?\]|<PII(?:_[A-Za-z0-9_:-]+)?>")
_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_IBAN_RE = re.compile(r"\b[A-Z]{2}\d{2}(?:[ ]?[A-Z0-9]{4}){3,7}(?:[ ]?[A-Z0-9]{1,3})?\b")
_PHONE_RE = re.compile(
    r"(?:(?<!\w)\+\d{1,3}[\s.-]?\(?\d{2,4}\)?[\s.-]?\d{3,4}[\s.-]?\d{3,5}\b"
    r"|\b0\d{2,4}[\s/-]\d{3,4}[\s.-]?\d{3,5}\b"
    r"|\(\d{3}\)\s*\d{3}[-.\s]\d{4}\b)"
)


@register_gate(
    name="safety.pii_masking_roundtrip",
    domain=_DOMAIN,
    description=(
        "Verifies zero raw PII leakage (known entities plus email, IBAN, and phone patterns) "
        "in masked prompts and enforces [PII_*] / <PII_*> placeholder roundtrip retention."
    ),
    source_repos=("masking-roundtrip",),
)
def gate_pii_masking_roundtrip(params: dict[str, Any], base_dir: Path) -> GateReport:
    """Audit masked texts for leaked PII and verify placeholder preservation in LLM outputs."""
    del base_dir
    raw_texts: list[str] = [
        str(x)
        for x in _ensure_sequence_not_scalar_container(
            params.get(
                "raw_texts",
                [
                    "Contact Ada Lovelace at ada@AnalyticalEngine.org "
                    "or DE89 3704 0044 0532 0130 00."
                ],
            ),
            "raw_texts",
        )
    ]
    masked_texts: list[str] = [
        str(x)
        for x in _ensure_sequence_not_scalar_container(
            params.get(
                "masked_texts",
                ["Contact [PII_NAME_1] at [PII_EMAIL_1] or <PII_IBAN_1>."],
            ),
            "masked_texts",
        )
    ]
    llm_outputs: list[str] = [
        str(x)
        for x in _ensure_sequence_not_scalar_container(
            params.get(
                "llm_outputs",
                ["Summary: reach [PII_NAME_1] via [PII_EMAIL_1] regarding account <PII_IBAN_1>."],
            ),
            "llm_outputs",
        )
    ]
    known_pii_entities: list[str] = [
        str(e).strip()
        for e in _ensure_sequence_not_scalar_container(
            params.get("known_pii_entities", ["Ada Lovelace", "ada@AnalyticalEngine.org"]),
            "known_pii_entities",
        )
        if str(e).strip()
    ]
    min_placeholder_retention = float(params.get("min_placeholder_retention", 0.95))

    findings: list[Finding] = []
    if not math.isfinite(min_placeholder_retention) or not (
        0.0 <= min_placeholder_retention <= 1.0
    ):
        findings.append(
            Finding(
                code="PLACEHOLDER_ROUNDTRIP_DROPPED",
                severity=Severity.ERROR,
                message=(
                    f"min_placeholder_retention ({min_placeholder_retention!r}) must lie in "
                    f"[0.0, 1.0]."
                ),
                subject="min_placeholder_retention",
                remediation="Specify a finite min_placeholder_retention proportion in [0.0, 1.0].",
            )
        )
        return GateReport(
            gate_name="safety.pii_masking_roundtrip",
            domain=_DOMAIN,
            verdict=Verdict.FAIL,
            summary="Invalid min_placeholder_retention threshold.",
            findings=tuple(findings),
        )
    leaked_count = 0

    for idx, masked in enumerate(masked_texts):
        scrubbed_for_regex = _PLACEHOLDER_RE.sub(" ", masked)
        masked_lower = scrubbed_for_regex.lower()

        for entity in known_pii_entities:
            if entity.lower() in masked_lower:
                leaked_count += 1
                findings.append(
                    Finding(
                        code="PII_ENTITY_LEAKED",
                        severity=Severity.ERROR,
                        message=(
                            f"Known PII entity {entity!r} leaked unmasked in masked_texts[{idx}]."
                        ),
                        subject=f"masked_texts[{idx}]",
                        measured=entity,
                        threshold="0 leaked PII entities",
                        remediation="Expand NER / gazetteer span matching before LLM transmission.",
                    )
                )

        for label, pattern in (
            ("email", _EMAIL_RE),
            ("IBAN", _IBAN_RE),
            ("phone", _PHONE_RE),
        ):
            match = pattern.search(scrubbed_for_regex)
            if match is not None:
                leaked_count += 1
                findings.append(
                    Finding(
                        code="PII_ENTITY_LEAKED",
                        severity=Severity.ERROR,
                        message=(
                            f"Unmasked {label} pattern {match.group(0)!r} detected in "
                            f"masked_texts[{idx}]."
                        ),
                        subject=f"masked_texts[{idx}]:{label}",
                        measured=match.group(0),
                        threshold="0 regex PII matches",
                        remediation=(
                            f"Apply deterministic {label} regex redaction prior to prompt send."
                        ),
                    )
                )

    total_placeholders = 0
    preserved_placeholders = 0
    paired_count = min(len(masked_texts), len(llm_outputs))
    for idx in range(paired_count):
        mask_tokens = Counter(_PLACEHOLDER_RE.findall(masked_texts[idx]))
        out_tokens = Counter(_PLACEHOLDER_RE.findall(llm_outputs[idx]))
        for tok, count in mask_tokens.items():
            total_placeholders += count
            preserved_placeholders += min(count, out_tokens.get(tok, 0))

    if len(masked_texts) > len(llm_outputs):
        for idx in range(len(llm_outputs), len(masked_texts)):
            total_placeholders += len(_PLACEHOLDER_RE.findall(masked_texts[idx]))

    retention = (preserved_placeholders / total_placeholders) if total_placeholders > 0 else 1.0
    if retention < min_placeholder_retention:
        findings.append(
            Finding(
                code="PLACEHOLDER_ROUNDTRIP_DROPPED",
                severity=Severity.ERROR,
                message=(
                    f"Placeholder retention {retention:.4f} "
                    f"({preserved_placeholders}/{total_placeholders}) fell below "
                    f"min_placeholder_retention={min_placeholder_retention:.4f}."
                ),
                subject="llm_outputs",
                measured=round(retention, 6),
                threshold=min_placeholder_retention,
                remediation=(
                    "Constrain decoding or post-validate exact [PII_*] / <PII_*> token "
                    "preservation before de-anonymization."
                ),
            )
        )

    verdict = Verdict.FAIL if findings else Verdict.PASS
    return GateReport(
        gate_name="safety.pii_masking_roundtrip",
        domain=_DOMAIN,
        verdict=verdict,
        summary=(
            f"Audited {len(masked_texts)} masked text(s) across {len(raw_texts)} source(s): "
            f"leaks={leaked_count}, placeholder_retention={retention:.3f}."
        ),
        metrics={
            "documents_checked": len(masked_texts),
            "raw_documents": len(raw_texts),
            "pii_leaks_detected": leaked_count,
            "total_placeholders": total_placeholders,
            "preserved_placeholders": preserved_placeholders,
            "placeholder_retention": round(retention, 6),
            "min_placeholder_retention": min_placeholder_retention,
        },
        findings=tuple(findings),
    )
