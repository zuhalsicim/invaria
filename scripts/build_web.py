"""Build the static Invaria v1.0.0 Pyodide WebAssembly browser playground into web/dist/."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from invaria import __version__  # noqa: E402
from invaria.core.catalog import (  # noqa: E402
    DOMAIN_ORDER,
    build_init_manifest_toml,
    get_catalog_entry,
    serialize_gate_catalog_item,
)
from invaria.core.registry import list_gates  # noqa: E402
from invaria.core.runner import run_manifest, run_single_gate  # noqa: E402
from invaria.demo import build_demo_manifest  # noqa: E402
from invaria.storage.ledger import SqliteAuditLedger  # noqa: E402

PLAYGROUND_DOMAIN_PILLS: tuple[tuple[str, str], ...] = (
    ("all", "All Domains"),
    ("precision", "Precision"),
    ("physics_sim", "Physics & Sim"),
    ("bio_imaging", "Biomolecular"),
    ("stats_eval", "Statistical Power"),
    ("agent_data_safety", "Agent & Data Safety"),
)

STATIC_WEB_ASSETS: tuple[str, ...] = (
    "index.html",
    "styles.css",
    "app.js",
)


def _write_lf_text(path: Path, content: str) -> None:
    normalized = content.replace("\r\n", "\n").replace("\r", "\n")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(normalized, encoding="utf-8", newline="\n")


def _write_lf_json(path: Path, payload: Any) -> None:
    rendered = json.dumps(payload, indent=2, sort_keys=False) + "\n"
    _write_lf_text(path, rendered)


def _build_pure_python_wheel(repo_root: Path, wheels_dir: Path) -> Path:
    wheels_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable,
        "-m",
        "build",
        "--wheel",
        "--no-isolation",
        "--outdir",
        str(wheels_dir),
    ]
    proc = subprocess.run(
        cmd,
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        detail = (proc.stderr or proc.stdout or "").strip()
        raise RuntimeError(f"Wheel build failed (exit {proc.returncode}): {detail}")

    expected = wheels_dir / f"invaria-{__version__}-py3-none-any.whl"
    if expected.is_file():
        return expected

    built_wheels = sorted(wheels_dir.glob("invaria-*.whl"))
    if not built_wheels:
        raise FileNotFoundError(f"No invaria wheel found in {wheels_dir}")
    return built_wheels[0]


def _build_catalog_payload(repo_root: Path) -> dict[str, Any]:
    specs_by_name = {spec.name: spec for spec in list_gates()}
    ordered_gates: list[dict[str, Any]] = []

    for domain_id in DOMAIN_ORDER:
        domain_specs = [s for s in specs_by_name.values() if s.domain == domain_id]
        domain_specs.sort(key=lambda s: s.name)
        for spec in domain_specs:
            entry = get_catalog_entry(spec.name)
            serialized = serialize_gate_catalog_item(spec)
            pass_rep = run_single_gate(spec.name, entry.passing_example)
            fail_rep = run_single_gate(spec.name, entry.failing_example)

            serialized["summary"] = spec.description
            serialized["passing_json"] = json.dumps(entry.passing_example, indent=2)
            serialized["failing_json"] = json.dumps(entry.failing_example, indent=2)
            serialized["precomputed_passing_report"] = pass_rep.model_dump(mode="json")
            serialized["precomputed_failing_report"] = fail_rep.model_dump(mode="json")
            ordered_gates.append(serialized)

    passing_suite = run_manifest(
        build_demo_manifest("passing"),
        run_id="run_baseline_15g",
    )
    failures_suite = run_manifest(
        build_demo_manifest("showcase_failures"),
        run_id="run_silent_bugs_5g",
    )

    with tempfile.TemporaryDirectory(prefix="invaria_web_ledger_") as tmp_str:
        ledger = SqliteAuditLedger(Path(tmp_str) / "seed_ledger.sqlite3")
        ledger.append_run(passing_suite, tenant_id="default")
        ledger.append_run(failures_suite, tenant_id="default")
        chain_valid = ledger.verify_chain("default")
        ledger_rows = [rec.to_summary_dict() for rec in ledger.list_runs("default")]

    starter_toml_path = repo_root / "examples" / "invaria.toml"
    starter_toml = starter_toml_path.read_text(encoding="utf-8").replace("\r\n", "\n")
    minimal_toml = build_init_manifest_toml("minimal")

    return {
        "version": __version__,
        "gate_count": len(ordered_gates),
        "domains": [
            {"id": dom_id, "label": dom_label} for dom_id, dom_label in PLAYGROUND_DOMAIN_PILLS
        ],
        "gates": ordered_gates,
        "precomputed_suites": {
            "passing": {
                "report": passing_suite.model_dump(mode="json"),
                "sarif": passing_suite.to_sarif(),
                "markdown": passing_suite.to_markdown(),
            },
            "showcase_failures": {
                "report": failures_suite.model_dump(mode="json"),
                "sarif": failures_suite.to_sarif(),
                "markdown": failures_suite.to_markdown(),
            },
        },
        "initial_ledger": {
            "tenant_id": "default",
            "chain_valid": chain_valid,
            "runs": ledger_rows,
        },
        "starter_toml": starter_toml,
        "minimal_toml": minimal_toml,
    }


def build_web_bundle(
    repo_root: Path | None = None,
    out_dir: Path | None = None,
) -> Path:
    """Build wheel, catalog.json, wheel-manifest.json, and static web assets into out_dir."""
    resolved_root = (repo_root or REPO_ROOT).resolve()
    web_src_dir = resolved_root / "web"
    target_dir = (out_dir or (web_src_dir / "dist")).resolve()

    if target_dir.exists():
        shutil.rmtree(target_dir)
    target_dir.mkdir(parents=True, exist_ok=True)

    wheels_dir = target_dir / "wheels"
    wheel_path = _build_pure_python_wheel(resolved_root, wheels_dir)
    wheel_rel = f"wheels/{wheel_path.name}"

    _write_lf_json(
        target_dir / "wheel-manifest.json",
        {
            "wheel": wheel_rel,
            "version": __version__,
        },
    )

    catalog_payload = _build_catalog_payload(resolved_root)
    _write_lf_json(target_dir / "catalog.json", catalog_payload)

    for asset_name in STATIC_WEB_ASSETS:
        src_asset = web_src_dir / asset_name
        if not src_asset.is_file():
            raise FileNotFoundError(f"Missing required web source asset: {src_asset}")
        content = src_asset.read_text(encoding="utf-8")
        _write_lf_text(target_dir / asset_name, content)

    _write_lf_text(target_dir / ".nojekyll", "")
    return target_dir


def main() -> int:
    dist_dir = build_web_bundle()
    manifest_path = dist_dir / "wheel-manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    sys.stdout.write(
        f"Built Invaria v{manifest['version']} browser playground in {dist_dir} "
        f"({manifest['wheel']}).\n"
    )
    sys.stdout.flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
