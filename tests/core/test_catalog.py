# Copyright 2026 Zuhal Karadavut
# SPDX-License-Identifier: Apache-2.0
"""Catalog integrity, top-level Python API, backwards-compatible imports, and repo hygiene."""

from __future__ import annotations

import re
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest

import invaria
from invaria.core.catalog import GATE_CATALOG, get_catalog_entry
from invaria.core.config import GateInvocationConfig, SuiteManifest
from invaria.core.models import Verdict
from invaria.core.runner import run_single_gate

REPO_ROOT = Path(__file__).resolve().parents[2]
ALL_22_GATES: tuple[str, ...] = tuple(sorted(GATE_CATALOG.keys()))


def test_version_1_2_0_and_pep561_py_typed_marker() -> None:
    assert invaria.__version__ == "1.3.0"
    pkg_dir = Path(invaria.__file__).resolve().parent
    marker = pkg_dir / "py.typed"
    assert marker.exists()
    assert marker.is_file()
    assert marker.read_bytes() == b""


def test_top_level_python_api_check_gates_demo_and_run(tmp_path: Path) -> None:
    all_specs = invaria.gates()
    assert len(all_specs) == 22
    precision_specs = invaria.gates(domain="precision")
    assert {g.name for g in precision_specs} == {
        "precision.float32_stagnation",
        "precision.krylov_defect",
        "precision.quantization_collapse",
        "precision.reduction_determinism",
    }

    # Enriched GateSpec properties expose plain-English catalog fields directly
    fp32_spec = next(g for g in precision_specs if g.name == "precision.float32_stagnation")
    assert "ULP" in fp32_spec.plain_why
    assert len(fp32_spec.key_params) >= 4
    assert fp32_spec.passing_example["base_offset"] == 0.0
    assert fp32_spec.failing_example["base_offset"] == 288.15

    # One-line invaria.check(...) passing and failing calls
    fail_rep = invaria.check("precision.float32_stagnation", base_offset=288.15)
    assert fail_rep.verdict == Verdict.FAIL
    pass_rep = invaria.check(
        "precision.float32_stagnation",
        base_dir=str(tmp_path),
        base_offset=0.0,
        updates=[1.0e-5, 2.0e-5, 3.0e-5],
    )
    assert pass_rep.verdict == Verdict.PASS

    # One-line invaria.demo(...)
    demo_pass = invaria.demo("passing")
    assert demo_pass.verdict == Verdict.PASS
    assert len(demo_pass.gates) == 22
    demo_fail = invaria.demo("showcase_failures")
    assert demo_fail.verdict == Verdict.FAIL
    demo_coupled = invaria.demo("coupled")
    assert demo_coupled.verdict == Verdict.PASS

    # invaria.run(...) accepts Path, str path, and SuiteManifest directly
    repo_root = Path(__file__).resolve().parents[2]
    toml_path = repo_root / "examples" / "invaria.toml"
    from_path = invaria.run(toml_path)
    assert from_path.verdict == Verdict.PASS
    from_str = invaria.run(str(toml_path))
    assert from_str.verdict == Verdict.PASS

    inline_manifest = SuiteManifest(
        suite_name="inline-python-suite",
        steps=(
            GateInvocationConfig(
                id="s1",
                gate="stats.paired_release_gate",
                params={"wins": 48, "losses": 12, "ties": 140},
            ),
        ),
    )
    ckpt = tmp_path / "inline.ckpt.jsonl"
    from_obj = invaria.run(inline_manifest, checkpoint_file=str(ckpt), resume=True)
    assert from_obj.verdict == Verdict.PASS
    assert from_obj.to_sarif()["runs"][0]["tool"]["driver"]["version"] == "1.3.0"


@pytest.mark.parametrize("gate_name", ALL_22_GATES)
def test_every_catalog_entry_executes_passing_failing_and_valid_toml(gate_name: str) -> None:
    entry = get_catalog_entry(gate_name)
    assert len(entry.plain_why) >= 40
    assert "\u2014" not in entry.plain_why
    assert "!" not in entry.plain_why
    assert len(entry.key_params) >= 1

    pass_report = run_single_gate(gate_name, entry.passing_example)
    assert pass_report.verdict == Verdict.PASS
    assert pass_report.findings == ()

    fail_report = run_single_gate(gate_name, entry.failing_example)
    assert fail_report.verdict.is_blocking
    assert len(fail_report.findings) >= 1

    spec = next(g for g in invaria.gates() if g.name == gate_name)
    from invaria.core.catalog import serialize_gate_catalog_item

    serialized = serialize_gate_catalog_item(spec)
    full_toml = f'[suite]\nname = "snippet-check"\n\n{serialized["toml_snippet"]}\n'
    parsed = tomllib.loads(full_toml)
    assert parsed["steps"][0]["gate"] == gate_name


def test_readme_copy_hygiene_zero_em_dashes_and_prose_exclamations() -> None:
    readme_path = Path(__file__).resolve().parents[2] / "README.md"
    raw_bytes = readme_path.read_bytes()
    assert b"\r\n" not in raw_bytes
    text = raw_bytes.decode("utf-8")
    assert "\u2014" not in text
    assert "\u2013" not in text
    lower_text = text.lower()
    for banned in (
        "opensearch",
        "llama.cpp",
        "control plane",
        "mission control",
        "epistemic",
        "live browser playground",
        "zero-install",
    ):
        assert banned not in lower_text
    assert "## Scope and limits" in text
    # The Markdown image opener is syntax, not a prose exclamation.
    prose = re.sub(r"(?<!\\)!(?=\[[^\]\n]*\]\([^)\n]+\))", "", text)
    assert "!" not in prose


def test_repo_wide_lf_zero_em_dash_and_zero_forbidden_repo_links() -> None:
    forbidden_links = (
        "lean4-sql-rewrite-guard",
        "dist-sciml-lab",
        "geo-med-vision",
        "spinfood",
    )
    checked_exts = {".py", ".md", ".toml", ".yml", ".yaml", ".html", ".js", ".css"}
    skip_dirs = {
        ".git",
        ".venv",
        "__pycache__",
        ".pytest_cache",
        ".mypy_cache",
        ".ruff_cache",
        "build",
        "dist",
    }

    for path in REPO_ROOT.rglob("*"):
        if not path.is_file() or path.suffix not in checked_exts:
            continue
        if any(part in skip_dirs or part.endswith(".egg-info") for part in path.parts):
            continue
        raw = path.read_bytes()
        rel = path.relative_to(REPO_ROOT).as_posix()
        assert b"\r\n" not in raw, f"CRLF line ending detected in {rel}"
        text = raw.decode("utf-8")
        assert "\u2014" not in text, f"Em-dash detected in {rel}"
        if rel != "tests/core/test_catalog.py":
            low = text.lower()
            for banned in forbidden_links:
                assert banned not in low, f"Forbidden link/repo '{banned}' found in {rel}"


def test_subpackage_backwards_compatible_reexports_and_apache2_spdx() -> None:
    from invaria.api import create_app
    from invaria.core.catalog import (
        DOMAIN_ORDER,
        GateCatalogEntry,
        build_init_manifest_toml,
    )
    from invaria.packs.agent_data_safety import (
        gate_pii_masking_roundtrip,
        gate_python_sandbox_diff,
        gate_rag_sql_integrity,
    )
    from invaria.packs.bio_imaging import (
        gate_e3_equivariance,
        gate_morozov_tomography,
        gate_structure_stereochemistry,
        kabsch_aligned_rmsd,
    )
    from invaria.packs.geometry_optics_quantum import check_manifold_watertight
    from invaria.packs.geometry_quantum import (
        check_cptp_trace_positivity,
        check_nyquist_propagation,
        check_oriented_aabb_clearance,
    )
    from invaria.packs.physics_sim import (
        certified_thermal_predict,
        check_degradation_window_drift,
        check_jbeam_2000hz_stability,
        check_symplectic_energy,
        check_thermal_conservation,
    )
    from invaria.packs.precision import (
        check_float32_stagnation,
        check_krylov_defect,
        check_quantization_collapse,
        check_reduction_determinism,
    )
    from invaria.packs.stats_eval import (
        clopper_pearson_ci,
        compute_required_questions,
        gate_judge_cluster_audit,
        gate_paired_release,
        gate_sample_size_power,
        gate_split_leakage,
    )

    assert len(DOMAIN_ORDER) == 6
    assert GateCatalogEntry is not None
    assert all(
        callable(fn)
        for fn in (
            create_app,
            build_init_manifest_toml,
            gate_pii_masking_roundtrip,
            gate_python_sandbox_diff,
            gate_rag_sql_integrity,
            gate_e3_equivariance,
            gate_morozov_tomography,
            gate_structure_stereochemistry,
            kabsch_aligned_rmsd,
            check_manifold_watertight,
            check_cptp_trace_positivity,
            check_nyquist_propagation,
            check_oriented_aabb_clearance,
            certified_thermal_predict,
            check_degradation_window_drift,
            check_jbeam_2000hz_stability,
            check_symplectic_energy,
            check_thermal_conservation,
            check_float32_stagnation,
            check_krylov_defect,
            check_quantization_collapse,
            check_reduction_determinism,
            clopper_pearson_ci,
            compute_required_questions,
            gate_judge_cluster_audit,
            gate_paired_release,
            gate_sample_size_power,
            gate_split_leakage,
        )
    )
    license_txt = (REPO_ROOT / "LICENSE").read_text(encoding="utf-8")
    assert "Apache License" in license_txt and "Version 2.0" in license_txt
    notice_txt = (REPO_ROOT / "NOTICE").read_text(encoding="utf-8")
    assert "0009-0008-0228-3282" in notice_txt
    spdx_proc = subprocess.run(
        [sys.executable, str(REPO_ROOT / "scripts" / "check_spdx.py")],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert spdx_proc.returncode == 0, spdx_proc.stderr
