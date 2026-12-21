# Copyright 2026 Zuhal Karadavut
# SPDX-License-Identifier: Apache-2.0
"""PhysDeckTrace v1 schema export, `#trace=` permalink decoding, and coupled CLI tests."""

from __future__ import annotations

import base64
import json
from pathlib import Path
from typing import Any

import pytest

import invaria
from invaria.cli import main
from invaria.core.models import Verdict


def _decode_permalink_trace(permalink: str) -> dict[str, Any]:
    assert "#trace=" in permalink
    token = permalink.split("#trace=", 1)[1]
    assert "=" not in token
    padded = token + ("=" * ((4 - len(token) % 4) % 4))
    raw = base64.urlsafe_b64decode(padded.encode("ascii"))
    parsed: dict[str, Any] = json.loads(raw.decode("utf-8"))
    return parsed


def test_physdeck_trace_and_permalink_on_gate_report_suite_report_and_coupled_cli(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    gate_rep = invaria.check("precision.float32_stagnation", base_offset=288.15)
    gate_trace_file = tmp_path / "gate_trace.json"
    gate_trace = gate_rep.to_physdeck_trace(gate_trace_file)
    assert gate_trace_file.is_file()
    assert b"\r\n" not in gate_trace_file.read_bytes()
    assert gate_trace["schema"] == "physdeck.trace.v1"
    assert gate_trace["source"] == "invaria"
    assert gate_trace["version"] == "1.2.0"
    assert gate_trace["verdict"] == "FAIL"
    assert len(gate_trace["frames"]) >= 1
    assert set(gate_trace["frames"][0].keys()) >= {"step", "label", "values", "reference", "defect"}

    gate_link = gate_rep.to_physdeck_permalink()
    assert gate_link.startswith("https://zuhalsicimkaradavut.com/physdeck/#trace=")
    assert _decode_permalink_trace(gate_link)["gateName"] == "precision.float32_stagnation"

    coupled_suite = invaria.demo("coupled")
    assert coupled_suite.verdict == Verdict.PASS
    suite_trace_file = tmp_path / "coupled_suite_trace.json"
    suite_trace = coupled_suite.to_physdeck_trace(suite_trace_file)
    assert suite_trace["schema"] == "physdeck.trace.v1"
    assert suite_trace["version"] == "1.2.0"
    assert len(suite_trace["frames"]) == len(coupled_suite.gates)
    suite_link = coupled_suite.to_physdeck_permalink()
    assert _decode_permalink_trace(suite_link)["verdict"] == "PASS"

    # Both `invaria demo --mode coupled` and positional `invaria demo coupled` work cleanly
    rc_flag = main(["demo", "--mode", "coupled", "--format", "json"])
    assert rc_flag == 0
    flag_doc = json.loads(capsys.readouterr().out)
    assert flag_doc["verdict"] == "PASS"
    assert any(g["gate_name"] == "vericore.exact_rational_sos_frechet" for g in flag_doc["gates"])

    rc_pos = main(["demo", "coupled", "--format", "physdeck"])
    assert rc_pos == 0
    pos_doc = json.loads(capsys.readouterr().out)
    assert pos_doc["schema"] == "physdeck.trace.v1"
