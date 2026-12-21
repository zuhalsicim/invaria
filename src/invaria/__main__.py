# Copyright 2026 Zuhal Karadavut
# SPDX-License-Identifier: Apache-2.0
"""Enable `python -m invaria` command-line execution."""

from __future__ import annotations

from invaria.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
