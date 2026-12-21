# Copyright 2026 Zuhal Karadavut
# SPDX-License-Identifier: Apache-2.0
"""Enforce 2-line Apache-2.0 SPDX headers and LF line endings across source files."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

HEADERS_BY_EXT: dict[str, tuple[str, str]] = {
    ".py": (
        "# Copyright 2026 Zuhal Karadavut",
        "# SPDX-License-Identifier: Apache-2.0",
    ),
    ".sql": (
        "-- Copyright 2026 Zuhal Karadavut",
        "-- SPDX-License-Identifier: Apache-2.0",
    ),
    ".js": (
        "// Copyright 2026 Zuhal Karadavut",
        "// SPDX-License-Identifier: Apache-2.0",
    ),
    ".css": (
        "/* Copyright 2026 Zuhal Karadavut */",
        "/* SPDX-License-Identifier: Apache-2.0 */",
    ),
}

SKIP_DIR_NAMES: frozenset[str] = frozenset(
    {
        ".git",
        ".venv",
        "build",
        "dist",
        "__pycache__",
        ".pytest_cache",
        ".mypy_cache",
        ".ruff_cache",
    }
)


def _iter_source_files(repo_root: Path) -> list[Path]:
    matched: list[Path] = []
    for path in sorted(repo_root.rglob("*")):
        if not path.is_file() or path.suffix not in HEADERS_BY_EXT:
            continue
        rel_parts = path.relative_to(repo_root).parts
        if any(part in SKIP_DIR_NAMES or part.endswith(".egg-info") for part in rel_parts):
            continue
        if len(rel_parts) >= 2 and rel_parts[0] == "web" and rel_parts[1] == "dist":
            continue
        matched.append(path)
    return matched


def check_or_fix_spdx(repo_root: Path, *, fix: bool = False) -> tuple[int, list[str]]:
    checked_count = 0
    errors: list[str] = []
    for path in _iter_source_files(repo_root):
        checked_count += 1
        line1, line2 = HEADERS_BY_EXT[path.suffix]
        raw = path.read_bytes()
        text = raw.decode("utf-8").replace("\r\n", "\n").replace("\r", "\n")
        lines = text.splitlines()
        has_header = len(lines) >= 2 and lines[0] == line1 and lines[1] == line2
        has_crlf = b"\r\n" in raw

        if has_header and not has_crlf:
            continue

        rel = path.relative_to(repo_root).as_posix()
        if fix:
            body = text.lstrip("\n")
            if has_header:
                updated = text
            else:
                updated = f"{line1}\n{line2}\n{body}" if body else f"{line1}\n{line2}\n"
            if not updated.endswith("\n"):
                updated += "\n"
            path.write_text(updated, encoding="utf-8", newline="\n")
        else:
            if not has_header:
                errors.append(f"{rel}: missing 2-line Apache-2.0 SPDX header")
            if has_crlf:
                errors.append(f"{rel}: CRLF line endings detected")

    return checked_count, errors


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Verify 2-line Apache-2.0 SPDX headers.")
    parser.add_argument(
        "--fix",
        action="store_true",
        help="Insert missing 2-line SPDX headers and normalize LF line endings.",
    )
    args = parser.parse_args(argv)
    count, errors = check_or_fix_spdx(REPO_ROOT, fix=bool(args.fix))
    if errors:
        for err in errors:
            sys.stderr.write(f"spdx error: {err}\n")
        sys.stderr.flush()
        return 1
    sys.stdout.write(f"Verified 2-line Apache-2.0 SPDX headers across {count} files.\n")
    sys.stdout.flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
