"""Extensible gate registry allowing built-in packs and user plugins to register cleanly."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from invaria.core.models import GateReport

GateHandler = Callable[[dict[str, Any], Path], GateReport]


@dataclass(frozen=True)
class GateSpec:
    """Metadata and callable handler for a registered verification gate."""

    name: str
    domain: str
    description: str
    source_repos: tuple[str, ...]
    handler: GateHandler


_REGISTRY: dict[str, GateSpec] = {}
_PACKS_LOADED: bool = False


def register_gate(
    *,
    name: str,
    domain: str,
    description: str,
    source_repos: tuple[str, ...],
) -> Callable[[GateHandler], GateHandler]:
    """Decorator registering a gate implementation by unique `name`."""

    def _decorator(fn: GateHandler) -> GateHandler:
        _REGISTRY[name] = GateSpec(
            name=name,
            domain=domain,
            description=description,
            source_repos=source_repos,
            handler=fn,
        )
        return fn

    return _decorator


def ensure_builtin_packs_loaded() -> None:
    """Lazy-loads all built-in verification packs once."""
    global _PACKS_LOADED
    if not _PACKS_LOADED:
        import invaria.packs  # noqa: F401

        _PACKS_LOADED = True


def get_gate(name: str) -> GateSpec:
    ensure_builtin_packs_loaded()
    if name not in _REGISTRY:
        available = ", ".join(sorted(_REGISTRY))
        raise KeyError(f"Unknown gate '{name}'. Available gates: {available}")
    return _REGISTRY[name]


def list_gates() -> list[GateSpec]:
    ensure_builtin_packs_loaded()
    return [_REGISTRY[k] for k in sorted(_REGISTRY)]
