# Copyright 2026 Zuhal Karadavut
# SPDX-License-Identifier: Apache-2.0
"""Plain-English verification gate catalog, parameter guide, and snippet generators."""

from __future__ import annotations

import copy
import difflib
import json
import math
from typing import TYPE_CHECKING, Any

from invaria.core.catalog.bio_specs import BIO_CATALOG
from invaria.core.catalog.geometry_specs import GEOMETRY_CATALOG
from invaria.core.catalog.physics_specs import PHYSICS_CATALOG
from invaria.core.catalog.precision_specs import PRECISION_CATALOG
from invaria.core.catalog.safety_specs import SAFETY_CATALOG
from invaria.core.catalog.stats_specs import STATS_CATALOG
from invaria.core.catalog.types import (
    DOMAIN_LABELS,
    DOMAIN_ORDER,
    MINIMAL_PRESET_GATES,
    GateCatalogEntry,
)

if TYPE_CHECKING:
    from invaria.core.registry import GateSpec

GATE_CATALOG: dict[str, GateCatalogEntry] = {
    **PRECISION_CATALOG,
    **PHYSICS_CATALOG,
    **GEOMETRY_CATALOG,
    **BIO_CATALOG,
    **STATS_CATALOG,
    **SAFETY_CATALOG,
}


def find_catalog_entry(gate_name: str) -> GateCatalogEntry | None:
    """Returns catalog metadata for `gate_name` when registered, or None for custom plugins."""
    return GATE_CATALOG.get(gate_name)


def get_catalog_entry(gate_name: str) -> GateCatalogEntry:
    """Returns catalog metadata for `gate_name` or raises KeyError if unknown."""
    entry = GATE_CATALOG.get(gate_name)
    if entry is None:
        available = ", ".join(sorted(GATE_CATALOG))
        raise KeyError(f"No catalog entry for gate '{gate_name}'. Available: {available}")
    return copy.deepcopy(entry)


def suggest_gate_names(query: str, available_names: list[str], *, limit: int = 4) -> list[str]:
    """Computes ranked gate-name suggestions for a partial or misspelled query."""
    cleaned = query.strip().lower()
    if not cleaned:
        return []

    ranked: list[str] = []
    # 1. Case-insensitive prefix or substring matches
    for name in sorted(available_names):
        low = name.lower()
        short = low.split(".", 1)[-1]
        if low.startswith(cleaned) or short.startswith(cleaned) or cleaned in low:
            ranked.append(name)

    # 2. Fuzzy Levenshtein/SequenceMatcher matches on full names and short suffixes
    short_to_full: dict[str, str] = {n.split(".", 1)[-1].lower(): n for n in available_names}
    lower_to_full: dict[str, str] = {n.lower(): n for n in available_names}

    for cand in difflib.get_close_matches(
        cleaned, list(lower_to_full.keys()), n=limit, cutoff=0.45
    ):
        full = lower_to_full[cand]
        if full not in ranked:
            ranked.append(full)

    short_query = cleaned.split(".", 1)[-1]
    for cand in difflib.get_close_matches(
        short_query, list(short_to_full.keys()), n=limit, cutoff=0.45
    ):
        full = short_to_full[cand]
        if full not in ranked:
            ranked.append(full)

    return ranked[:limit]


def resolve_gate_name(query: str, available_names: list[str]) -> str:
    """Resolves an exact or unique prefix/substring gate query, or raises KeyError with hints."""
    cleaned = query.strip()
    if not cleaned:
        raise KeyError("Gate name query must not be empty.")

    if cleaned in available_names:
        return cleaned

    low_query = cleaned.lower()
    for name in available_names:
        if name.lower() == low_query or name.split(".", 1)[-1].lower() == low_query:
            return name

    substring_matches = [n for n in sorted(available_names) if low_query in n.lower()]
    if len(substring_matches) == 1:
        return substring_matches[0]
    if len(substring_matches) > 1:
        joined = ", ".join(substring_matches)
        raise KeyError(f"Ambiguous gate query '{cleaned}'. Did you mean one of: {joined}?")

    suggestions = suggest_gate_names(cleaned, available_names)
    if suggestions:
        joined = ", ".join(suggestions)
        raise KeyError(f"Unknown gate '{cleaned}'. Did you mean: {joined}?")
    available = ", ".join(sorted(available_names))
    raise KeyError(f"Unknown gate '{cleaned}'. Available gates: {available}")


def _format_python_expr(value: Any) -> str:
    if isinstance(value, float):
        if value == 0.0 and math.copysign(1.0, value) < 0.0:
            return "-0.0"
        return repr(value)
    if isinstance(value, str):
        return repr(value)
    if isinstance(value, bool) or value is None or isinstance(value, int):
        return repr(value)
    if isinstance(value, list):
        return "[" + ", ".join(_format_python_expr(item) for item in value) + "]"
    if isinstance(value, dict):
        pairs = ", ".join(f"{k!r}: {_format_python_expr(v)}" for k, v in value.items())
        return "{" + pairs + "}"
    return repr(value)


def render_python_snippet(gate_name: str, params: dict[str, Any]) -> str:
    """Renders a copy-pasteable `invaria.check(...)` Python snippet."""
    lines = [
        "import invaria",
        "",
        "report = invaria.check(",
        f'    "{gate_name}",',
    ]
    for key, val in params.items():
        lines.append(f"    {key}={_format_python_expr(val)},")
    lines.extend(
        [
            ")",
            "print(report.verdict.value, report.summary)",
        ]
    )
    return "\n".join(lines)


def _format_toml_key(key: str) -> str:
    if key.isascii() and all(ch.isalnum() or ch in ("_", "-") for ch in key) and key:
        return key
    return json.dumps(key)


def render_toml_value(value: Any) -> str:
    """Serializes a JSON-compatible Python value as a valid TOML literal or inline table."""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        if value == 0.0 and math.copysign(1.0, value) < 0.0:
            return "-0.0"
        text = repr(value)
        if "." not in text and "e" not in text and "E" not in text:
            return f"{text}.0"
        return text
    if isinstance(value, str):
        return json.dumps(value)
    if isinstance(value, list):
        return "[" + ", ".join(render_toml_value(item) for item in value) + "]"
    if isinstance(value, dict):
        inner = ", ".join(
            f"{_format_toml_key(str(k))} = {render_toml_value(v)}" for k, v in value.items()
        )
        return "{ " + inner + " }" if inner else "{}"
    raise TypeError(f"Unsupported TOML value type: {type(value).__name__}")


def render_toml_step_snippet(
    gate_name: str,
    params: dict[str, Any],
    *,
    step_id: str | None = None,
    comment: str | None = None,
) -> str:
    """Renders a valid `[[steps]]` + `[steps.params]` TOML snippet for `invaria.toml`."""
    resolved_id = step_id or gate_name.replace(".", "_")
    lines: list[str] = []
    if comment:
        lines.append(f"# {comment}")
    lines.extend(
        [
            "[[steps]]",
            f'id = "{resolved_id}"',
            f'gate = "{gate_name}"',
        ]
    )
    if params:
        lines.extend(["", "[steps.params]"])
        for key, val in params.items():
            lines.append(f"{_format_toml_key(key)} = {render_toml_value(val)}")
    return "\n".join(lines)


def build_init_manifest_toml(preset: str = "minimal") -> str:
    """Builds a well-commented, ready-to-run `invaria.toml` suite manifest."""
    normalized = preset.strip().lower()
    if normalized not in ("minimal", "full"):
        raise ValueError(f"Unsupported preset '{preset}'. Expected 'minimal' or 'full'.")

    suite_name = (
        "invaria-minimal-6-domain-suite"
        if normalized == "minimal"
        else "invaria-full-22-gate-suite"
    )
    selected_names: list[str] = (
        list(MINIMAL_PRESET_GATES)
        if normalized == "minimal"
        else [
            gate_name
            for dom in DOMAIN_ORDER
            for gate_name, entry in GATE_CATALOG.items()
            if entry.domain == dom
        ]
    )

    lines = [
        f"# Invaria Verification Suite Manifest ({normalized} preset)",
        "# Execute locally: invaria run invaria.toml",
        "# Emit SARIF 2.1.0: invaria run invaria.toml --format sarif --output invaria.sarif",
        "",
        "[suite]",
        f'name = "{suite_name}"',
        'tenant_id = "default"',
    ]

    last_domain = ""
    for gate_name in selected_names:
        entry = GATE_CATALOG[gate_name]
        if entry.domain != last_domain:
            lines.extend(
                [
                    "",
                    "# ---------------------------------------------------------------------------",
                    f"# Domain Pack: {entry.domain_label} ({entry.domain})",
                    "# ---------------------------------------------------------------------------",
                ]
            )
            last_domain = entry.domain
        lines.append("")
        lines.append(
            render_toml_step_snippet(
                gate_name,
                entry.passing_example,
                step_id=gate_name.replace(".", "_"),
                comment=f"{entry.plain_title}: {entry.plain_why}",
            )
        )

    return "\n".join(lines) + "\n"


def serialize_gate_catalog_item(spec: GateSpec) -> dict[str, Any]:
    """Serializes a `GateSpec` and its plain-English catalog entry into a JSON-ready dict."""
    entry = find_catalog_entry(spec.name)
    domain_label = (
        entry.domain_label if entry is not None else DOMAIN_LABELS.get(spec.domain, spec.domain)
    )
    plain_title = entry.plain_title if entry is not None else spec.name
    plain_why = entry.plain_why if entry is not None else spec.description
    key_params = entry.key_params if entry is not None else ()
    passing_ex = copy.deepcopy(entry.passing_example) if entry is not None else {}
    failing_ex = copy.deepcopy(entry.failing_example) if entry is not None else {}

    return {
        "name": spec.name,
        "domain": spec.domain,
        "domain_label": domain_label,
        "plain_title": plain_title,
        "description": spec.description,
        "plain_why": plain_why,
        "source_repos": list(spec.source_repos),
        "key_params": [
            {
                "name": p_name,
                "type_and_default": p_type,
                "description": p_desc,
            }
            for p_name, p_type, p_desc in key_params
        ],
        "passing_example": passing_ex,
        "failing_example": failing_ex,
        "python_snippet": render_python_snippet(spec.name, passing_ex),
        "toml_snippet": render_toml_step_snippet(spec.name, passing_ex),
    }


__all__ = [
    "BIO_CATALOG",
    "DOMAIN_LABELS",
    "DOMAIN_ORDER",
    "GATE_CATALOG",
    "GEOMETRY_CATALOG",
    "GateCatalogEntry",
    "MINIMAL_PRESET_GATES",
    "PHYSICS_CATALOG",
    "PRECISION_CATALOG",
    "SAFETY_CATALOG",
    "STATS_CATALOG",
    "build_init_manifest_toml",
    "find_catalog_entry",
    "get_catalog_entry",
    "render_python_snippet",
    "render_toml_step_snippet",
    "render_toml_value",
    "resolve_gate_name",
    "serialize_gate_catalog_item",
    "suggest_gate_names",
]
