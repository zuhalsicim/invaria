# Copyright 2026 Zuhal Karadavut
# SPDX-License-Identifier: Apache-2.0
"""Verify that every Harbor benchmark task obeys the 0.0 (no-op) -> 1.0 (oracle) contract."""

from __future__ import annotations

import importlib.util
import sys
import tomllib
from pathlib import Path
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
HARBOR_TASKS_DIR = REPO_ROOT / "benchmarks" / "harbor" / "tasks"


def _load_runner_module() -> Any:
    script = REPO_ROOT / "scripts" / "run_harbor_verify.py"
    spec = importlib.util.spec_from_file_location("invaria_run_harbor_verify", script)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["invaria_run_harbor_verify"] = module
    spec.loader.exec_module(module)
    return module


def test_harbor_pack_layout_and_metadata() -> None:
    runner = _load_runner_module()
    tasks = runner.discover_harbor_tasks(HARBOR_TASKS_DIR)
    assert len(tasks) == 4

    for task_dir in tasks:
        assert (task_dir / "task.toml").is_file()
        assert (task_dir / "instruction.md").is_file()
        assert (task_dir / "environment" / "Dockerfile").is_file()
        assert (task_dir / "solution" / "solve.sh").is_file()
        assert (task_dir / "tests" / "test.sh").is_file()
        verifiers = list((task_dir / "tests").glob("verify_*.py"))
        assert len(verifiers) == 1

        meta = tomllib.loads((task_dir / "task.toml").read_text(encoding="utf-8"))
        assert meta["version"] == "1.0"
        assert "invaria_gate" in meta["metadata"]


def test_harbor_pack_nop_zero_and_oracle_one() -> None:
    runner = _load_runner_module()
    results = runner.run_harbor_suite(HARBOR_TASKS_DIR, backend="local")
    assert len(results) == 4
    for result in results:
        assert result.nop_reward == 0.0, f"{result.task_id} starter unexpectedly passed"
        assert result.oracle_reward == 1.0, f"{result.task_id} oracle unexpectedly failed"
        assert result.passed_contract is True


def test_daytona_backend_requires_api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    runner = _load_runner_module()
    monkeypatch.delenv("DAYTONA_API_KEY", raising=False)
    tasks = runner.discover_harbor_tasks(HARBOR_TASKS_DIR)
    with pytest.raises(RuntimeError, match="DAYTONA_API_KEY"):
        runner.verify_task_daytona(tasks[0])

    monkeypatch.setenv("DAYTONA_API_KEY", "PASTE_REAL_KEY_HERE")
    with pytest.raises(RuntimeError, match="DAYTONA_API_KEY"):
        runner.verify_task_daytona(tasks[0])


def test_daytona_v2_sdk_protocol(monkeypatch: pytest.MonkeyPatch) -> None:
    runner = _load_runner_module()
    tasks = runner.discover_harbor_tasks(HARBOR_TASKS_DIR)

    class _FakeProcResult:
        def __init__(self, stdout: str) -> None:
            self.stdout = stdout

    class _FakeFS:
        def __init__(self) -> None:
            self.files: dict[str, bytes] = {}

        def write_bytes(self, path: str, content: bytes) -> None:
            self.files[path] = content

        def read_text(self, path: str) -> str:
            return self.files[path].decode("utf-8")

    class _FakeSandbox:
        def __init__(self) -> None:
            self.fs = _FakeFS()
            self.solved = False
            self.deleted = False

        def exec(self, command: str) -> _FakeProcResult:
            if "solve.sh" in command:
                self.solved = True
                return _FakeProcResult("")
            if "verify_" in command:
                reward = "1.0\n" if self.solved else "0.0\n"
                verdict = "PASS" if self.solved else "FAIL"
                self.fs.files["/tmp/invaria-harbor/logs/reward.txt"] = reward.encode("utf-8")
                return _FakeProcResult(f'{{"verdict": "{verdict}"}}')
            return _FakeProcResult("")

        def delete(self) -> None:
            self.deleted = True

    sandbox = _FakeSandbox()

    class _FakeV2:
        def create(self) -> _FakeSandbox:
            return sandbox

    class _FakeDaytona:
        def __init__(self, _config: Any) -> None:
            self.v2 = _FakeV2()

    class _FakeModule:
        Daytona = _FakeDaytona

        @staticmethod
        def DaytonaConfig(api_key: str) -> dict[str, str]:
            return {"api_key": api_key}

    monkeypatch.setenv("DAYTONA_API_KEY", "dtn_test_real_shape")
    monkeypatch.setattr(runner.importlib, "import_module", lambda _name: _FakeModule)
    res = runner.verify_task_daytona(tasks[0])
    assert res.backend == "daytona"
    assert res.nop_reward == 0.0
    assert res.oracle_reward == 1.0
    assert res.passed_contract is True
    assert sandbox.deleted is True
