# Copyright 2026 Zuhal Karadavut
# SPDX-License-Identifier: Apache-2.0
"""Zero-dependency multi-provider LLM evaluator gated by Invaria SQL parity & sign tests.

Supports free-tier and credited developer APIs via standard-library ``urllib.request``:
Google AI Studio, Google Cloud Vertex AI (Gemini), NVIDIA NIM, AMD Token Lab, Groq,
Cerebras, SambaNova, and OpenRouter, plus deterministic offline ``mock-*`` profiles for CI.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import invaria
from invaria.core.models import Verdict


@dataclass(frozen=True)
class ProviderSpec:
    """Endpoint and environment variable configuration for an LLM inference provider."""

    name: str
    protocol: str  # "openai", "gemini", or "mock"
    env_var: str
    default_model: str
    base_url: str


PROVIDERS: dict[str, ProviderSpec] = {
    "gemini-ai-studio": ProviderSpec(
        name="gemini-ai-studio",
        protocol="gemini",
        env_var="GEMINI_API_KEY",
        default_model="gemini-2.5-flash",
        base_url="https://generativelanguage.googleapis.com/v1beta/models",
    ),
    "vertex-ai": ProviderSpec(
        name="vertex-ai",
        protocol="openai",
        env_var="VERTEX_AI_ACCESS_TOKEN",
        default_model="google/gemini-2.5-flash",
        base_url="https://us-central1-aiplatform.googleapis.com/v1/projects/{project}/locations/us-central1/endpoints/openapi/chat/completions",
    ),
    "nvidia-nim": ProviderSpec(
        name="nvidia-nim",
        protocol="openai",
        env_var="NVIDIA_API_KEY",
        default_model="meta/llama-3.3-70b-instruct",
        base_url="https://integrate.api.nvidia.com/v1/chat/completions",
    ),
    "amd-token-lab": ProviderSpec(
        name="amd-token-lab",
        protocol="openai",
        env_var="AMD_TOKEN_LAB_API_KEY",
        default_model="meta-llama/Llama-3.3-70B-Instruct",
        base_url="https://api.tokenlab.amd.com/v1/chat/completions",
    ),
    "groq": ProviderSpec(
        name="groq",
        protocol="openai",
        env_var="GROQ_API_KEY",
        default_model="openai/gpt-oss-120b",
        base_url="https://api.groq.com/openai/v1/chat/completions",
    ),
    "cerebras": ProviderSpec(
        name="cerebras",
        protocol="openai",
        env_var="CEREBRAS_API_KEY",
        default_model="llama-3.3-70b",
        base_url="https://api.cerebras.ai/v1/chat/completions",
    ),
    "sambanova": ProviderSpec(
        name="sambanova",
        protocol="openai",
        env_var="SAMBANOVA_API_KEY",
        default_model="Meta-Llama-3.3-70B-Instruct",
        base_url="https://api.sambanova.ai/v1/chat/completions",
    ),
    "openrouter": ProviderSpec(
        name="openrouter",
        protocol="openai",
        env_var="OPENROUTER_API_KEY",
        default_model="meta-llama/llama-3.3-70b-instruct:free",
        base_url="https://openrouter.ai/api/v1/chat/completions",
    ),
    "mock-baseline": ProviderSpec(
        name="mock-baseline",
        protocol="mock",
        env_var="",
        default_model="mock-naive-3vl",
        base_url="mock://baseline",
    ),
    "mock-candidate": ProviderSpec(
        name="mock-candidate",
        protocol="mock",
        env_var="",
        default_model="mock-null-safe",
        base_url="mock://candidate",
    ),
}


@dataclass(frozen=True)
class SqlEvalCase:
    """Single deterministic read-only SQLite verification prompt."""

    case_id: str
    prompt: str
    schema_ddl: str
    seed_sql: str
    reference_sql: str
    naive_buggy_sql: str


EVAL_CASES: tuple[SqlEvalCase, ...] = (
    SqlEvalCase(
        case_id="sql_3vl_not_in_null",
        prompt=(
            "Given tables `engineers(id INTEGER, name TEXT)` and "
            "`projects(id INTEGER, lead_id INTEGER)` where `lead_id` may be NULL, "
            "write one SQLite SELECT query returning `(id, name)` of engineers not "
            "leading any project, ordered by `id`. Return only the SQL statement."
        ),
        schema_ddl=(
            "CREATE TABLE engineers (id INTEGER PRIMARY KEY, name TEXT);\n"
            "CREATE TABLE projects (id INTEGER PRIMARY KEY, lead_id INTEGER);"
        ),
        seed_sql=(
            "INSERT INTO engineers VALUES (1, 'Ada'), (2, 'Grace'), (3, 'Emmy');\n"
            "INSERT INTO projects VALUES (10, 1), (11, NULL);"
        ),
        reference_sql=(
            "SELECT e.id, e.name FROM engineers AS e "
            "WHERE NOT EXISTS (SELECT 1 FROM projects AS p WHERE p.lead_id = e.id) "
            "ORDER BY e.id"
        ),
        naive_buggy_sql=(
            "SELECT id, name FROM engineers "
            "WHERE id NOT IN (SELECT lead_id FROM projects) ORDER BY id"
        ),
    ),
    SqlEvalCase(
        case_id="sql_nullable_count_distinct",
        prompt=(
            "Given `sensors(id INTEGER, zone TEXT)` where `zone` may be NULL, write one "
            "SQLite SELECT returning `(zone, COUNT(*))` excluding NULL zones, ordered by `zone`. "
            "Return only the SQL statement."
        ),
        schema_ddl="CREATE TABLE sensors (id INTEGER PRIMARY KEY, zone TEXT);",
        seed_sql="INSERT INTO sensors VALUES (1, 'A'), (2, 'A'), (3, 'B'), (4, NULL);",
        reference_sql=(
            "SELECT zone, COUNT(*) FROM sensors WHERE zone IS NOT NULL GROUP BY zone ORDER BY zone"
        ),
        naive_buggy_sql="SELECT zone, COUNT(*) FROM sensors GROUP BY zone ORDER BY zone",
    ),
    SqlEvalCase(
        case_id="sql_boundary_inclusive_gte",
        prompt=(
            "Given `readings(id INTEGER, temp_k REAL)`, write one SQLite SELECT returning `id` "
            "for rows with `temp_k >= 300.0`, ordered by `id`. Return only the SQL statement."
        ),
        schema_ddl="CREATE TABLE readings (id INTEGER PRIMARY KEY, temp_k REAL);",
        seed_sql="INSERT INTO readings VALUES (1, 299.5), (2, 300.0), (3, 305.2);",
        reference_sql="SELECT id FROM readings WHERE temp_k >= 300.0 ORDER BY id",
        naive_buggy_sql="SELECT id FROM readings WHERE temp_k > 300.0 ORDER BY id",
    ),
    SqlEvalCase(
        case_id="sql_left_join_null_preservation",
        prompt=(
            "Given `runs(id INTEGER, tag TEXT)` and `alerts(id INTEGER, run_id INTEGER, "
            "sev TEXT)`, write one SQLite SELECT returning `(runs.id, COUNT(alerts.id))` "
            "counting only `'ERROR'` alerts while keeping runs with zero ERROR alerts, "
            "ordered by `runs.id`. Return only the SQL statement."
        ),
        schema_ddl=(
            "CREATE TABLE runs (id INTEGER PRIMARY KEY, tag TEXT);\n"
            "CREATE TABLE alerts (id INTEGER PRIMARY KEY, run_id INTEGER, sev TEXT);"
        ),
        seed_sql=(
            "INSERT INTO runs VALUES (1, 'r1'), (2, 'r2');\n"
            "INSERT INTO alerts VALUES (10, 1, 'ERROR'), (11, 2, 'WARN');"
        ),
        reference_sql=(
            "SELECT r.id, COUNT(a.id) FROM runs AS r "
            "LEFT JOIN alerts AS a ON a.run_id = r.id AND a.sev = 'ERROR' "
            "GROUP BY r.id ORDER BY r.id"
        ),
        naive_buggy_sql=(
            "SELECT r.id, COUNT(a.id) FROM runs AS r "
            "LEFT JOIN alerts AS a ON a.run_id = r.id "
            "WHERE a.sev = 'ERROR' GROUP BY r.id ORDER BY r.id"
        ),
    ),
)

_SQL_FENCE_RE = re.compile(r"```(?:sql)?\s*(.*?)```", flags=re.IGNORECASE | re.DOTALL)


def extract_sql(raw_text: str) -> str:
    """Extract a single read-only SQL statement from raw or fenced LLM output."""
    match = _SQL_FENCE_RE.search(raw_text)
    cleaned = match.group(1).strip() if match else raw_text.strip()
    return cleaned.rstrip(";").strip()


def _call_provider(
    spec: ProviderSpec,
    case: SqlEvalCase,
    *,
    model: str | None = None,
    base_url_override: str | None = None,
    timeout_sec: float = 45.0,
) -> str:
    chosen_model = model or spec.default_model
    if spec.protocol == "mock":
        return case.naive_buggy_sql if spec.name == "mock-baseline" else case.reference_sql

    api_key = os.environ.get(spec.env_var, "").strip()
    if not api_key:
        raise RuntimeError(
            f"Missing required environment variable {spec.env_var} for provider '{spec.name}'."
        )

    url = base_url_override or spec.base_url
    if "{project}" in url:
        project_id = os.environ.get("GOOGLE_CLOUD_PROJECT", "").strip()
        if not project_id:
            raise RuntimeError("GOOGLE_CLOUD_PROJECT must be set for provider 'vertex-ai'.")
        url = url.format(project=project_id)

    if spec.protocol == "gemini":
        endpoint = f"{url.rstrip('/')}/{chosen_model}:generateContent"
        body = json.dumps(
            {
                "contents": [{"parts": [{"text": case.prompt}]}],
                "generationConfig": {"temperature": 0.0},
            }
        ).encode("utf-8")
        headers = {
            "Content-Type": "application/json",
            "User-Agent": "invaria-eval/1.3.0",
            "x-goog-api-key": api_key,
        }
    else:
        endpoint = url
        body = json.dumps(
            {
                "model": chosen_model,
                "temperature": 0.0,
                "messages": [
                    {
                        "role": "system",
                        "content": "Return only one valid read-only SQLite SELECT statement.",
                    },
                    {"role": "user", "content": case.prompt},
                ],
            }
        ).encode("utf-8")
        headers = {
            "Content-Type": "application/json",
            "User-Agent": "invaria-eval/1.3.0",
            "Authorization": f"Bearer {api_key}",
        }

    req = urllib.request.Request(endpoint, data=body, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
            parsed = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        raise RuntimeError(f"Provider '{spec.name}' HTTP {exc.code}: {exc.reason}") from exc

    if spec.protocol == "gemini":
        candidates = parsed.get("candidates", [])
        text = str(candidates[0]["content"]["parts"][0]["text"]) if candidates else ""
    else:
        choices = parsed.get("choices", [])
        text = str(choices[0]["message"]["content"]) if choices else ""
    return extract_sql(text)


def evaluate_provider(
    provider_name: str,
    *,
    model: str | None = None,
    base_url: str | None = None,
) -> dict[str, Any]:
    """Evaluate one provider across all SQL parity cases using ``safety.rag_sql_integrity``."""
    if provider_name not in PROVIDERS:
        raise ValueError(f"Unknown provider {provider_name!r}. Valid: {sorted(PROVIDERS)}")
    spec = PROVIDERS[provider_name]
    case_results: list[dict[str, Any]] = []
    passed_count = 0

    for case in EVAL_CASES:
        sql = _call_provider(spec, case, model=model, base_url_override=base_url)
        rep = invaria.check(
            "safety.rag_sql_integrity",
            schema_ddl=case.schema_ddl,
            seed_sql=case.seed_sql,
            fp16_sql_queries=[case.reference_sql],
            quant_sql_queries=[sql],
            max_exec_drift=0.0,
        )
        ok = rep.verdict is Verdict.PASS
        if ok:
            passed_count += 1
        case_results.append(
            {
                "case_id": case.case_id,
                "verdict": rep.verdict.value,
                "passed": ok,
                "candidate_sql": sql,
                "sql_exec_drift_rate": rep.metrics.get("sql_exec_drift_rate", 1.0),
            }
        )

    return {
        "provider": provider_name,
        "model": model or spec.default_model,
        "passed": passed_count,
        "total": len(EVAL_CASES),
        "pass_rate": round(passed_count / float(len(EVAL_CASES)), 4),
        "cases": case_results,
    }


def compare_providers_with_gate(
    baseline_eval: dict[str, Any],
    candidate_eval: dict[str, Any],
    *,
    min_effect: float = 0.05,
    alpha: float = 0.05,
    target_power: float = 0.80,
) -> dict[str, Any]:
    """Compare two provider runs using Invaria's ``stats.paired_release_gate``."""
    wins = 0
    losses = 0
    ties = 0
    for base_case, cand_case in zip(baseline_eval["cases"], candidate_eval["cases"], strict=True):
        b_ok = bool(base_case["passed"])
        c_ok = bool(cand_case["passed"])
        if c_ok and not b_ok:
            wins += 1
        elif b_ok and not c_ok:
            losses += 1
        else:
            ties += 1

    gate = invaria.check(
        "stats.paired_release_gate",
        wins=wins,
        losses=losses,
        ties=ties,
        min_effect=min_effect,
        alpha=alpha,
        target_power=target_power,
    )
    return {
        "baseline_provider": baseline_eval["provider"],
        "candidate_provider": candidate_eval["provider"],
        "wins": wins,
        "losses": losses,
        "ties": ties,
        "gate_verdict": gate.verdict.value,
        "gate_summary": gate.summary,
        "gate_metrics": gate.metrics,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Evaluate free/credited LLM APIs with deterministic Invaria verification gates."
    )
    parser.add_argument(
        "--list-providers",
        action="store_true",
        help="Print all supported provider profiles and exit.",
    )
    parser.add_argument(
        "--provider",
        default="mock-candidate",
        choices=sorted(PROVIDERS),
        help="Candidate provider to evaluate.",
    )
    parser.add_argument(
        "--model",
        default=None,
        help="Optional model override for --provider.",
    )
    parser.add_argument(
        "--base-url",
        default=None,
        help="Optional base URL override for --provider.",
    )
    parser.add_argument(
        "--baseline-provider",
        default=None,
        choices=sorted(PROVIDERS),
        help="Optional paired baseline provider for stats.paired_release_gate comparison.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional JSON output file path.",
    )
    args = parser.parse_args(argv)

    if args.list_providers:
        listing = {name: asdict(spec) for name, spec in PROVIDERS.items()}
        sys.stdout.write(json.dumps(listing, indent=2) + "\n")
        return 0

    cand = evaluate_provider(
        str(args.provider),
        model=args.model,
        base_url=args.base_url,
    )
    report: dict[str, Any] = {"candidate": cand}
    if args.baseline_provider:
        base = evaluate_provider(str(args.baseline_provider))
        report["baseline"] = base
        report["paired_release_gate"] = compare_providers_with_gate(base, cand)

    rendered = json.dumps(report, indent=2) + "\n"
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered, encoding="utf-8", newline="\n")
    sys.stdout.write(rendered)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
