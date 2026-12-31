# Copyright 2026 Zuhal Karadavut
# SPDX-License-Identifier: Apache-2.0
"""Static Pyodide WASM bundle, Python bridge, service worker, and Emscripten tests."""

from __future__ import annotations

import errno
import importlib.util
import json
import re
import sqlite3
import subprocess
import tomllib
import zipfile
from pathlib import Path
from typing import Any

import pytest

import invaria
from invaria.core.catalog import GATE_CATALOG, get_catalog_entry
from invaria.core.config import GateInvocationConfig, SuiteManifest
from invaria.core.models import INVARIA_VERSION, Verdict
from invaria.core.runner import run_manifest, run_single_gate

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_public_page_identifies_invaria_and_its_author() -> None:
    html = (REPO_ROOT / "web" / "index.html").read_text(encoding="utf-8")
    url = "https://zuhalsicimkaradavut.com/invaria/"
    assert html.count('rel="canonical"') == 1
    assert f'rel="canonical" href="{url}"' in html
    assert f'property="og:url" content="{url}"' in html
    assert 'href="https://zuhalsicimkaradavut.com/cv/"' in html
    assert html.count("<h1>") == 1
    schema = html.split('<script type="application/ld+json">', 1)[1].split("</script>", 1)[0]
    page = json.loads(schema)
    assert page["url"] == url
    assert page["author"]["name"] == "Zuhal Karadavut"


def test_landing_page_has_keyboard_access_to_examples() -> None:
    html = (REPO_ROOT / "web" / "index.html").read_text(encoding="utf-8")
    assert "<noscript>" in html
    assert 'role="tablist"' not in html
    assert html.count('aria-pressed="true"') == 2
    assert '<pre class="code-pre" tabindex="0">' in html
    assert '<div class="table-wrap" tabindex="0">' in html


def _load_build_web_module() -> Any:
    script_path = REPO_ROOT / "scripts" / "build_web.py"
    spec = importlib.util.spec_from_file_location("invaria_build_web", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_pyproject_dependabot_devcontainer_and_workflows_v1_hygiene() -> None:
    pyproject_raw = (REPO_ROOT / "pyproject.toml").read_bytes()
    assert b"\r\n" not in pyproject_raw
    pyproject = tomllib.loads(pyproject_raw.decode("utf-8"))

    proj = pyproject["project"]
    assert proj["version"] == "1.3.0"
    assert "control plane" not in proj["description"].lower()
    assert proj["urls"]["Homepage"] == "https://zuhalsicimkaradavut.com/invaria/"

    def _pkg_names(reqs: list[str]) -> set[str]:
        return {
            r.split(">=")[0].split("==")[0].split("<")[0].split("[")[0].strip().lower()
            for r in reqs
        }

    assert {"numpy", "pydantic", "pyyaml"} <= _pkg_names(proj["dependencies"])

    opt = proj["optional-dependencies"]
    assert {"fastapi", "uvicorn"} <= _pkg_names(opt["api"])
    assert "psycopg" in _pkg_names(opt["postgres"])
    expected_dev = {
        "build",
        "fastapi",
        "httpx",
        "mypy",
        "pytest",
        "ruff",
        "setuptools",
        "types-pyyaml",
        "uvicorn",
        "wheel",
    }
    assert expected_dev <= _pkg_names(opt["dev"])

    dependabot_text = (REPO_ROOT / ".github" / "dependabot.yml").read_text(encoding="utf-8")
    assert "increase-if-necessary" not in dependabot_text

    for rel_path in (
        ".devcontainer/devcontainer.json",
        ".github/dependabot.yml",
        ".github/workflows/ci.yml",
        ".github/workflows/release.yml",
    ):
        file_path = REPO_ROOT / rel_path
        assert file_path.is_file(), f"Missing {rel_path}"
        raw = file_path.read_bytes()
        assert b"\r\n" not in raw, f"CRLF detected in {rel_path}"
        txt = raw.decode("utf-8")
        assert "\u2014" not in txt, f"Em-dash detected in {rel_path}"

    devcontainer = json.loads(
        (REPO_ROOT / ".devcontainer" / "devcontainer.json").read_text(encoding="utf-8")
    )
    assert "build_web.py" in devcontainer["postCreateCommand"]

    ci_yml = (REPO_ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    assert "actions/upload-pages-artifact@" in ci_yml
    assert "actions/deploy-pages@" in ci_yml
    assert "pages: write" in ci_yml
    assert "id-token: write" in ci_yml

    rel_yml = (REPO_ROOT / ".github" / "workflows" / "release.yml").read_text(encoding="utf-8")
    assert "contents: write" in rel_yml
    assert "invaria-baseline.sarif" in rel_yml


def test_build_web_bundle_generates_wheel_catalog_and_clean_assets(tmp_path: Path) -> None:
    build_web = _load_build_web_module()
    dist_dir = build_web.build_web_bundle(repo_root=REPO_ROOT, out_dir=tmp_path / "web_dist")

    wheel_file = dist_dir / "wheels" / "invaria-1.3.0-py3-none-any.whl"
    assert wheel_file.is_file()
    assert (dist_dir / "manifest.webmanifest").is_file()
    assert (dist_dir / "sw.js").is_file()
    assert (dist_dir / "icon-192.png").is_file()
    assert (dist_dir / "apple-touch-icon.png").is_file()
    with zipfile.ZipFile(wheel_file) as zf:
        names = set(zf.namelist())
        assert "invaria/__init__.py" in names
        assert "invaria/py.typed" in names
        assert zf.read("invaria/py.typed") == b""

    manifest = json.loads((dist_dir / "wheel-manifest.json").read_text(encoding="utf-8"))
    assert manifest == {
        "wheel": "wheels/invaria-1.3.0-py3-none-any.whl",
        "version": "1.3.0",
    }

    catalog = json.loads((dist_dir / "catalog.json").read_text(encoding="utf-8"))
    assert catalog["version"] == "1.3.0"
    assert catalog["gate_count"] == 22
    assert len(catalog["gates"]) == 22

    required_gate_fields = {
        "name",
        "domain",
        "summary",
        "plain_why",
        "key_params",
        "passing_example",
        "failing_example",
        "python_snippet",
        "toml_snippet",
        "passing_json",
        "failing_json",
        "precomputed_passing_report",
        "precomputed_failing_report",
    }
    for gate_item in catalog["gates"]:
        assert required_gate_fields <= set(gate_item.keys())

    assert catalog["precomputed_suites"]["passing"]["report"]["verdict"] == "PASS"
    assert len(catalog["precomputed_suites"]["passing"]["report"]["gates"]) == 22
    assert catalog["precomputed_suites"]["coupled"]["report"]["verdict"] == "PASS"
    assert catalog["precomputed_suites"]["coupled"]["physdeck"]["schema"] == "physdeck.trace.v1"
    assert catalog["precomputed_suites"]["showcase_failures"]["report"]["verdict"] == "FAIL"
    assert catalog["precomputed_suites"]["showcase_failures"]["sarif"]["version"] == "2.1.0"
    assert catalog["initial_ledger"]["chain_valid"] is True
    assert len(catalog["initial_ledger"]["runs"]) == 2
    assert "[suite]" in catalog["starter_toml"]
    assert "[[steps]]" in catalog["starter_toml"]

    assert (dist_dir / ".nojekyll").is_file()
    for asset_name in ("index.html", "styles.css", "app.js", "catalog.json", "wheel-manifest.json"):
        raw = (dist_dir / asset_name).read_bytes()
        assert b"\r\n" not in raw, f"CRLF in {asset_name}"
        text = raw.decode("utf-8")
        assert "\u2014" not in text, f"Em-dash in {asset_name}"
        assert "&mdash;" not in text, f"HTML em-dash entity in {asset_name}"

    html_text = (dist_dir / "index.html").read_text(encoding="utf-8")
    body_after_doctype = html_text.split("<!DOCTYPE html>", 1)[1]
    assert "!" not in body_after_doctype
    for banned in ("Control Plane", "Mission Control", "Epistemic", "Live Browser Playground"):
        assert banned.lower() not in html_text.lower()
    for required_ui in (
        "Twenty-Two Checks for Silent Failures When Aggregate Metrics Pass",
        "Python in browser: loading CPython 3.12 + NumPy...",
        "Dark theme",
        'localStorage.getItem("theme")',
        "https://huggingface.co/spaces/ZuhalSicim/invaria",
        "https://doi.org/10.5281/zenodo.24952062",
        'target="_blank"',
        'rel="noopener noreferrer"',
        "1. Test a single check in Python",
        "2. Why four outcomes instead of pass or fail",
        "3. Run a multi-check TOML suite and inspect the hash-chained log",
        "4. Use from Python, CLI, or CI",
        "PASS",
        "HOLD",
        "INSUFFICIENT_POWER",
        "FAIL",
        "What goes wrong",
        "Valid input",
        "Silent-bug input",
        "Run check in Python",
        "Run 22-check valid baseline",
        "Run 5 hidden-bug examples",
        "Run coupled PhysDeck loop",
        "Run TOML manifest in Python",
        "All domains",
        "Precision",
        "Physics &amp; Simulation",
        "Geometry, Optics &amp; Quantum",
        "Biomolecular Geometry",
        "Statistical Power",
        "Sandbox &amp; SQL Parity",
        "Download SARIF 2.1.0",
        "Copy Markdown",
    ):
        assert required_ui in html_text

    css_text = (dist_dir / "styles.css").read_text(encoding="utf-8")
    for required_css in (
        "--bg: #faf8f5;",
        "--card: #ffffff;",
        "--subtle: #f3f1ec;",
        "--ink: #18181b;",
        "--muted: #52525b;",
        "--border: #e4e4e7;",
        "--teal: #0f766e;",
        "--red: #c83e2b;",
        "--amber: #b45309;",
        "--blue: #1d4ed8;",
        '[data-theme="dark"]',
        "max-width: 980px;",
        "overflow-x: hidden",
        "min-width: 0",
    ):
        assert required_css in css_text
    assert "box-shadow" not in css_text
    assert "gradient(" not in css_text
    assert "!" not in css_text

    js_text = (dist_dir / "app.js").read_text(encoding="utf-8")
    assert "Python in browser: CPython 3.12 + NumPy ready" in js_text
    # Ensure zero prose exclamation marks (only !== in JS comparison operators)
    assert "!" not in js_text.replace("!==", "")


def test_embedded_pyodide_python_bridge_executes_gates_negative_zero_and_toml(
    tmp_path: Path,
) -> None:
    app_js = (REPO_ROOT / "web" / "app.js").read_text(encoding="utf-8")
    match = re.search(r"const PYTHON_BRIDGE_INIT = `([\s\S]*?)`;", app_js)
    assert match is not None
    bridge_code = match.group(1).replace(
        "/tmp/invaria_browser_ledger.sqlite3",
        (tmp_path / "wasm_bridge.sqlite3").as_posix(),
    )

    ns: dict[str, Any] = {}
    exec(compile(bridge_code, "<web-app-pyodide-bridge>", "exec"), ns)

    # Verify -0.0 preservation through raw JSON string in safety.python_sandbox_diff
    sandbox_entry = get_catalog_entry("safety.python_sandbox_diff")
    raw_passing_json = json.dumps(sandbox_entry.passing_example, indent=2)
    assert "-0.0" in raw_passing_json
    single_res = json.loads(
        ns["wasm_run_single_gate"]("safety.python_sandbox_diff", raw_passing_json)
    )
    assert single_res["report"]["verdict"] == "PASS"
    assert "-0.0" in single_res["python_snippet"]

    demo_res = json.loads(ns["wasm_run_demo_suite"]("showcase_failures"))
    assert demo_res["report"]["verdict"] == "FAIL"
    assert demo_res["sarif"]["version"] == "2.1.0"
    assert demo_res["ledger"]["chain_valid"] is True

    example_toml = (REPO_ROOT / "examples" / "invaria.toml").read_text(encoding="utf-8")
    toml_res = json.loads(ns["wasm_run_toml_manifest"](example_toml))
    assert toml_res["report"]["verdict"] == "PASS"
    assert len(toml_res["report"]["gates"]) == 22
    assert toml_res["ledger"]["chain_valid"] is True
    assert len(toml_res["ledger"]["runs"]) == 2


def test_emscripten_wasm_compatibility_all_15_gates_fsync_and_sqlite_authorizer(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("sys.platform", "emscripten")

    def _forbid_subprocess(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("Gates must never spawn subprocesses in Emscripten/Pyodide")

    monkeypatch.setattr(subprocess, "run", _forbid_subprocess)

    for gate_name in sorted(GATE_CATALOG):
        entry = get_catalog_entry(gate_name)
        pass_rep = run_single_gate(gate_name, entry.passing_example)
        assert pass_rep.verdict == Verdict.PASS
        fail_rep = run_single_gate(gate_name, entry.failing_example)
        assert fail_rep.verdict.is_blocking

    # Verify checkpointing succeeds on Emscripten MEMFS when os.fsync raises EINVAL
    def _memfs_fsync(_fd: int) -> None:
        raise OSError(errno.EINVAL, "fsync unsupported on Emscripten MEMFS")

    monkeypatch.setattr("os.fsync", _memfs_fsync)
    ckpt_path = tmp_path / "emscripten.ckpt.jsonl"
    manifest = SuiteManifest(
        suite_name="emscripten-ckpt-suite",
        steps=(
            GateInvocationConfig(
                id="s1",
                gate="precision.float32_stagnation",
                params={"base_offset": 0.0, "updates": [1.0e-5, 2.0e-5]},
            ),
        ),
    )
    suite_rep = run_manifest(manifest, checkpoint_file=ckpt_path)
    assert suite_rep.verdict == Verdict.PASS
    resumed_rep = run_manifest(manifest, checkpoint_file=ckpt_path, resume=True)
    assert resumed_rep.gates[0].resumed_from_checkpoint is True

    # Verify safety.rag_sql_integrity handles WASM SQLite builds lacking set_authorizer
    real_connect = sqlite3.connect

    class _NoAuthorizerConnProxy:
        def __init__(self, inner: sqlite3.Connection) -> None:
            self._inner = inner

        def set_authorizer(self, *_args: Any) -> None:
            raise sqlite3.NotSupportedError("set_authorizer omitted in WASM build")

        def __getattr__(self, attr: str) -> Any:
            return getattr(self._inner, attr)

    monkeypatch.setattr(
        sqlite3,
        "connect",
        lambda *a, **kw: _NoAuthorizerConnProxy(real_connect(*a, **kw)),
    )
    sql_entry = get_catalog_entry("safety.rag_sql_integrity")
    assert (
        run_single_gate("safety.rag_sql_integrity", sql_entry.passing_example).verdict
        == Verdict.PASS
    )
    assert (
        run_single_gate("safety.rag_sql_integrity", sql_entry.failing_example).verdict
        == Verdict.FAIL
    )


def test_version_parity_and_service_worker_ignore_search_and_offline_503(tmp_path: Path) -> None:
    pyproject = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    expected_ver = pyproject["project"]["version"]
    assert invaria.__version__ == expected_ver == INVARIA_VERSION

    for rel in ("web/index.html", "web/app.js", "README.md"):
        content = (REPO_ROOT / rel).read_text(encoding="utf-8")
        assert "1.0.1" not in content, f"Stale version 1.0.1 found in {rel}"
        assert "1.0.2" not in content, f"Stale version 1.0.2 found in {rel}"
        assert "1.0.3" not in content, f"Stale version 1.0.3 found in {rel}"
        assert "1.1.0" not in content, f"Stale version 1.1.0 found in {rel}"
        assert "1.1.1" not in content, f"Stale version 1.1.1 found in {rel}"
        assert expected_ver in content

    script_path = REPO_ROOT / "scripts" / "build_web.py"
    spec = importlib.util.spec_from_file_location("invaria_build_web_sw_check", script_path)
    assert spec is not None and spec.loader is not None
    build_web = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(build_web)

    dist_dir = build_web.build_web_bundle(repo_root=REPO_ROOT, out_dir=tmp_path / "dist_sw")
    sw_text = (dist_dir / "sw.js").read_text(encoding="utf-8")
    assert "caches.match(req, { ignoreSearch: true })" in sw_text
    assert 'caches.match("./index.html", { ignoreSearch: true })' in sw_text
    assert 'new Response("Offline"' in sw_text
    assert "status: 503" in sw_text
    assert 'statusText: "Offline"' in sw_text

    # Ensure every catalog entry's passing and failing example produces finite JSON reports.
    for gate_name in sorted(GATE_CATALOG):
        entry = get_catalog_entry(gate_name)
        for sample in (entry.passing_example, entry.failing_example):
            rep = run_single_gate(gate_name, sample)
            dumped = json.dumps(rep.model_dump(mode="json"), allow_nan=False)
            assert len(dumped) > 10
