# Copyright 2026 Zuhal Karadavut
# SPDX-License-Identifier: Apache-2.0
"""Verify Invaria's Harbor benchmark pack locally or inside isolated Daytona sandboxes."""

from __future__ import annotations

import argparse
import importlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import tomllib
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_TASKS_DIR = REPO_ROOT / "benchmarks" / "harbor" / "tasks"

_HEREDOC_PATTERN = re.compile(
    r"cat <<'EOF' > \"\$\{WORKSPACE_DIR\}/([^\"]+)\"\n(.*?)\nEOF",
    flags=re.DOTALL,
)


@dataclass(frozen=True)
class HarborTaskResult:
    """Outcome for a single Harbor verification task."""

    task_id: str
    invaria_gate: str
    backend: str
    nop_reward: float | None
    oracle_reward: float | None
    passed_contract: bool
    nop_verdict: str = ""
    oracle_verdict: str = ""


def discover_harbor_tasks(tasks_dir: Path = DEFAULT_TASKS_DIR) -> list[Path]:
    """Return sorted Harbor task directories containing ``task.toml``."""
    if not tasks_dir.is_dir():
        raise FileNotFoundError(f"Harbor tasks directory not found: {tasks_dir}")
    return sorted(
        path for path in tasks_dir.iterdir() if path.is_dir() and (path / "task.toml").is_file()
    )


def _find_verifier_script(task_dir: Path) -> Path:
    verifiers = sorted((task_dir / "tests").glob("verify_*.py"))
    if len(verifiers) != 1:
        raise RuntimeError(f"Expected exactly one tests/verify_*.py in {task_dir}")
    return verifiers[0]


def _apply_solution_locally(solve_script: Path, workspace_dir: Path) -> None:
    """Apply ``solution/solve.sh`` via bash on POSIX or deterministic heredoc on Windows."""
    if os.name != "nt":
        bash_bin = shutil.which("bash")
        if bash_bin is not None:
            env = dict(os.environ)
            env["WORKSPACE_DIR"] = str(workspace_dir)
            subprocess.run(
                [bash_bin, str(solve_script)],
                check=True,
                env=env,
                capture_output=True,
                text=True,
            )
            return

    content = solve_script.read_text(encoding="utf-8").replace("\r\n", "\n")
    matches = list(_HEREDOC_PATTERN.finditer(content))
    if not matches:
        raise RuntimeError(f"Could not parse portable heredoc patch from {solve_script}")
    for match in matches:
        rel_name = match.group(1)
        body = match.group(2) + "\n"
        dest = workspace_dir / rel_name
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(body, encoding="utf-8", newline="\n")


def _run_verifier_subprocess(verifier_script: Path, workspace_dir: Path) -> tuple[float, str]:
    with tempfile.TemporaryDirectory(prefix="invaria-harbor-log-") as log_dir:
        reward_file = Path(log_dir) / "reward.txt"
        env = dict(os.environ)
        env["WORKSPACE_DIR"] = str(workspace_dir)
        env["HARBOR_REWARD_PATH"] = str(reward_file)
        existing_pp = env.get("PYTHONPATH", "")
        src_path = str(REPO_ROOT / "src")
        env["PYTHONPATH"] = f"{src_path}{os.pathsep}{existing_pp}" if existing_pp else src_path

        proc = subprocess.run(
            [sys.executable, str(verifier_script)],
            check=True,
            env=env,
            capture_output=True,
            text=True,
        )
        reward = float(reward_file.read_text(encoding="utf-8").strip())
        verdict = ""
        try:
            payload = json.loads(proc.stdout)
            if isinstance(payload, dict):
                verdict = str(payload.get("verdict", ""))
        except json.JSONDecodeError:
            verdict = ""
        return reward, verdict


def verify_task_local(
    task_dir: Path,
    *,
    run_nop: bool = True,
    run_oracle: bool = True,
) -> HarborTaskResult:
    """Verify a Harbor task locally in an isolated temporary directory."""
    meta = tomllib.loads((task_dir / "task.toml").read_text(encoding="utf-8"))
    gate_name = str(meta.get("metadata", {}).get("invaria_gate", "unknown"))
    verifier_script = _find_verifier_script(task_dir)
    starter_dir = task_dir / "environment" / "workspace"
    solve_script = task_dir / "solution" / "solve.sh"

    nop_reward: float | None = None
    oracle_reward: float | None = None
    nop_verdict = ""
    oracle_verdict = ""

    with tempfile.TemporaryDirectory(prefix=f"invaria-{task_dir.name}-") as tmp:
        work = Path(tmp) / "workspace"
        shutil.copytree(starter_dir, work)

        if run_nop:
            nop_reward, nop_verdict = _run_verifier_subprocess(verifier_script, work)

        if run_oracle:
            _apply_solution_locally(solve_script, work)
            oracle_reward, oracle_verdict = _run_verifier_subprocess(verifier_script, work)

    nop_ok = (nop_reward == 0.0) if run_nop else True
    oracle_ok = (oracle_reward == 1.0) if run_oracle else True
    return HarborTaskResult(
        task_id=task_dir.name,
        invaria_gate=gate_name,
        backend="local",
        nop_reward=nop_reward,
        oracle_reward=oracle_reward,
        passed_contract=nop_ok and oracle_ok,
        nop_verdict=nop_verdict,
        oracle_verdict=oracle_verdict,
    )


def _open_daytona_sandbox(client: Any) -> tuple[Any, Any]:
    """Open a Daytona sandbox supporting SDK 2.x (`v0` / `v2`) and legacy 0.x clients."""
    preferred = os.environ.get("DAYTONA_PLATFORM", "auto").strip().lower()
    if preferred == "v2" and hasattr(client, "v2"):
        return client.v2, client.v2.create()
    if preferred == "v0" and hasattr(client, "v0"):
        return client.v0, client.v0.create()

    if hasattr(client, "v0"):
        try:
            api = client.v0
            return api, api.create()
        except ImportError:
            pass
    if hasattr(client, "v2"):
        return client.v2, client.v2.create()
    return client, client.create()


def _daytona_exec(sandbox: Any, command: str) -> str:
    """Execute a shell command on either Daytona SDK 2.x (`sandbox.exec`) or `v0`/`0.x`."""
    if hasattr(sandbox, "exec"):
        res = sandbox.exec(command)
        return str(getattr(res, "stdout", getattr(res, "output", "")))
    res = sandbox.process.exec(command)
    return str(getattr(res, "result", getattr(res, "stdout", "")))


def _daytona_write_bytes(sandbox: Any, remote_path: str, payload: bytes) -> None:
    """Upload raw bytes to either Daytona SDK 2.x (`fs.write_bytes`) or `v0` (`fs.upload_file`)."""
    if hasattr(sandbox.fs, "write_bytes"):
        sandbox.fs.write_bytes(remote_path, payload)
        return
    sandbox.fs.upload_file(payload, remote_path)


def _daytona_read_text(sandbox: Any, remote_path: str) -> str:
    """Read UTF-8 text from either Daytona SDK 2.x (`fs.read_text`) or `v0`/`0.x`."""
    if hasattr(sandbox.fs, "read_text"):
        return str(sandbox.fs.read_text(remote_path))
    return _daytona_exec(sandbox, f"cat {remote_path}")


def verify_task_daytona(
    task_dir: Path,
    *,
    run_nop: bool = True,
    run_oracle: bool = True,
) -> HarborTaskResult:
    """Verify a Harbor task inside a fresh remote Daytona sandbox (`DAYTONA_API_KEY`)."""
    api_key = os.environ.get("DAYTONA_API_KEY", "").strip()
    if not api_key or api_key in {"PASTE_REAL_KEY_HERE", "YOUR_DAYTONA_KEY", "dtn_..."}:
        raise RuntimeError(
            "Set DAYTONA_API_KEY to a real API key from https://app.daytona.io/dashboard/keys "
            "before using --backend daytona."
        )
    try:
        daytona_mod: Any = importlib.import_module("daytona")
    except ImportError as exc:
        raise RuntimeError(
            'Daytona SDK is not installed. Run `pip install "daytona[v0-sdk]"` '
            "to use --backend daytona."
        ) from exc

    meta = tomllib.loads((task_dir / "task.toml").read_text(encoding="utf-8"))
    gate_name = str(meta.get("metadata", {}).get("invaria_gate", "unknown"))
    verifier_script = _find_verifier_script(task_dir)
    starter_dir = task_dir / "environment" / "workspace"
    solve_script = task_dir / "solution" / "solve.sh"

    config = daytona_mod.DaytonaConfig(api_key=api_key)
    client = daytona_mod.Daytona(config)
    api, sandbox = _open_daytona_sandbox(client)
    root = "/tmp/invaria-harbor"
    workspace = f"{root}/workspace"
    reward_path = f"{root}/logs/reward.txt"
    try:
        _daytona_exec(sandbox, f"mkdir -p {workspace} {root}/tests {root}/solution {root}/logs")
        _daytona_exec(
            sandbox,
            "python3 -m pip install --quiet --no-cache-dir numpy pydantic PyYAML "
            "https://github.com/zuhalsicim/invaria/releases/download/v1.3.0/"
            "invaria-1.3.0-py3-none-any.whl",
        )
        for src_file in sorted(starter_dir.rglob("*")):
            if src_file.is_file():
                rel = src_file.relative_to(starter_dir).as_posix()
                _daytona_write_bytes(sandbox, f"{workspace}/{rel}", src_file.read_bytes())
        _daytona_write_bytes(
            sandbox,
            f"{root}/tests/{verifier_script.name}",
            verifier_script.read_bytes(),
        )
        _daytona_write_bytes(sandbox, f"{root}/solution/solve.sh", solve_script.read_bytes())

        nop_reward: float | None = None
        oracle_reward: float | None = None
        nop_verdict = ""
        oracle_verdict = ""
        env_prefix = f"WORKSPACE_DIR={workspace} HARBOR_REWARD_PATH={reward_path}"

        if run_nop:
            stdout_nop = _daytona_exec(
                sandbox, f"{env_prefix} python3 {root}/tests/{verifier_script.name}"
            )
            nop_reward = float(_daytona_read_text(sandbox, reward_path).strip())
            try:
                nop_verdict = str(json.loads(stdout_nop).get("verdict", ""))
            except json.JSONDecodeError:
                nop_verdict = ""

        if run_oracle:
            _daytona_exec(sandbox, f"WORKSPACE_DIR={workspace} bash {root}/solution/solve.sh")
            stdout_ora = _daytona_exec(
                sandbox, f"{env_prefix} python3 {root}/tests/{verifier_script.name}"
            )
            oracle_reward = float(_daytona_read_text(sandbox, reward_path).strip())
            try:
                oracle_verdict = str(json.loads(stdout_ora).get("verdict", ""))
            except json.JSONDecodeError:
                oracle_verdict = ""
    finally:
        if hasattr(sandbox, "delete"):
            sandbox.delete()
        else:
            api.delete(sandbox)

    nop_ok = (nop_reward == 0.0) if run_nop else True
    oracle_ok = (oracle_reward == 1.0) if run_oracle else True
    return HarborTaskResult(
        task_id=task_dir.name,
        invaria_gate=gate_name,
        backend="daytona",
        nop_reward=nop_reward,
        oracle_reward=oracle_reward,
        passed_contract=nop_ok and oracle_ok,
        nop_verdict=nop_verdict,
        oracle_verdict=oracle_verdict,
    )


def run_harbor_suite(
    tasks_dir: Path = DEFAULT_TASKS_DIR,
    *,
    backend: str = "local",
    run_nop: bool = True,
    run_oracle: bool = True,
) -> list[HarborTaskResult]:
    """Execute all discovered Harbor tasks on the requested backend."""
    tasks = discover_harbor_tasks(tasks_dir)
    results: list[HarborTaskResult] = []
    for task_dir in tasks:
        if backend == "local":
            results.append(verify_task_local(task_dir, run_nop=run_nop, run_oracle=run_oracle))
        elif backend == "daytona":
            results.append(verify_task_daytona(task_dir, run_nop=run_nop, run_oracle=run_oracle))
        else:
            raise ValueError(f"Unsupported backend: {backend!r}")
    return results


def _format_markdown(results: list[HarborTaskResult]) -> str:
    lines = [
        "| Task ID | Invaria Gate | Backend | No-Op Reward | Oracle Reward | Contract |",
        "| :--- | :--- | :---: | :---: | :---: | :---: |",
    ]
    for res in results:
        nop_s = f"{res.nop_reward:.1f}" if res.nop_reward is not None else "-"
        ora_s = f"{res.oracle_reward:.1f}" if res.oracle_reward is not None else "-"
        status = "PASS" if res.passed_contract else "FAIL"
        lines.append(
            f"| `{res.task_id}` | `{res.invaria_gate}` | `{res.backend}` | "
            f"`{nop_s}` | `{ora_s}` | `{status}` |"
        )
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Verify Invaria Harbor tasks (no-op = 0.0, reference = 1.0)."
    )
    parser.add_argument(
        "--tasks-dir",
        type=Path,
        default=DEFAULT_TASKS_DIR,
        help="Path to the Harbor tasks directory.",
    )
    parser.add_argument(
        "--backend",
        choices=("local", "daytona"),
        default="local",
        help="Execution backend ('local' temp dirs or remote 'daytona' sandboxes).",
    )
    parser.add_argument(
        "--mode",
        choices=("both", "nop", "oracle"),
        default="both",
        help="Which agent baselines to verify.",
    )
    parser.add_argument(
        "--format",
        choices=("json", "markdown"),
        default="json",
        help="Output report format.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional output path for the report.",
    )
    args = parser.parse_args(argv)

    results = run_harbor_suite(
        args.tasks_dir,
        backend=str(args.backend),
        run_nop=args.mode in ("both", "nop"),
        run_oracle=args.mode in ("both", "oracle"),
    )
    all_ok = all(item.passed_contract for item in results)

    if args.format == "markdown":
        rendered = _format_markdown(results)
    else:
        payload: dict[str, Any] = {
            "suite": "invaria-harbor-v1",
            "backend": str(args.backend),
            "all_passed": all_ok,
            "tasks": [asdict(item) for item in results],
        }
        rendered = json.dumps(payload, indent=2) + "\n"

    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered, encoding="utf-8", newline="\n")

    sys.stdout.write(rendered)
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
