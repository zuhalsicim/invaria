# Copyright 2026 Zuhal Karadavut
# SPDX-License-Identifier: Apache-2.0
"""UK AISI Inspect AI paired evaluation log auditor and Lean 4 paranoia submission scanner."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

from invaria.core.models import Finding, GateReport, Severity, Verdict
from invaria.packs.stats_eval import gate_judge_cluster_audit, gate_paired_release


@runtime_checkable
class InspectEvalLogProtocol(Protocol):
    """Duck-typed protocol for inspect_ai.log.EvalLog."""

    samples: Sequence[Any] | None


def _extract_samples_list(log_or_samples: Any) -> list[Any]:
    if hasattr(log_or_samples, "samples"):
        raw_samples = log_or_samples.samples
        return list(raw_samples) if raw_samples is not None else []
    if isinstance(log_or_samples, Mapping) and "samples" in log_or_samples:
        return list(log_or_samples["samples"])
    if isinstance(log_or_samples, Sequence) and not isinstance(log_or_samples, (str, bytes)):
        return list(log_or_samples)
    raise TypeError(
        f"Expected Inspect EvalLog or sequence of samples, got {type(log_or_samples).__name__}."
    )


def _coerce_inspect_score(raw_val: Any) -> float:
    if isinstance(raw_val, bool):
        return 1.0 if raw_val else 0.0
    if isinstance(raw_val, (int, float)):
        return float(raw_val)
    if isinstance(raw_val, str):
        norm = raw_val.strip().upper()
        if norm in ("C", "CORRECT", "PASS", "TRUE", "1"):
            return 1.0
        if norm in ("I", "INCORRECT", "FAIL", "FALSE", "0", "N", "NOANSWER"):
            return 0.0
        if norm in ("P", "PARTIAL"):
            return 0.5
        return float(norm)
    if hasattr(raw_val, "value"):
        return _coerce_inspect_score(raw_val.value)
    if isinstance(raw_val, Mapping) and "value" in raw_val:
        return _coerce_inspect_score(raw_val["value"])
    raise ValueError(f"Cannot coerce Inspect sample score {raw_val!r} to float.")


def _parse_sample_record(sample: Any, fallback_idx: int) -> tuple[str, float, dict[str, Any]]:
    if isinstance(sample, Mapping):
        sid = str(sample.get("id", fallback_idx))
        meta = (
            dict(sample.get("metadata", {})) if isinstance(sample.get("metadata"), Mapping) else {}
        )
        for k, v in sample.items():
            if k not in ("id", "score", "scores", "metadata"):
                meta.setdefault(str(k), v)
        if "score" in sample:
            score = _coerce_inspect_score(sample["score"])
        elif "scores" in sample and isinstance(sample["scores"], Mapping) and sample["scores"]:
            first_scorer = next(iter(sample["scores"].values()))
            score = _coerce_inspect_score(first_scorer)
        else:
            raise ValueError(f"Sample {sid} missing 'score' or 'scores'.")
        return sid, score, meta

    sid = str(getattr(sample, "id", fallback_idx))
    raw_meta = getattr(sample, "metadata", None)
    meta = dict(raw_meta) if isinstance(raw_meta, Mapping) else {}
    if hasattr(sample, "score") and sample.score is not None:
        score = _coerce_inspect_score(sample.score)
    elif hasattr(sample, "scores") and sample.scores:
        scores_obj = sample.scores
        first_val = (
            next(iter(scores_obj.values())) if isinstance(scores_obj, Mapping) else scores_obj
        )
        score = _coerce_inspect_score(first_val)
    else:
        raise ValueError(f"Sample {sid} missing 'score' or 'scores'.")
    return sid, score, meta


def audit_eval_pair(
    log_a: InspectEvalLogProtocol | Sequence[Any] | Any,
    log_b: InspectEvalLogProtocol | Sequence[Any] | Any,
    *,
    cluster_key: str | None = None,
    judge_cal: tuple[float, float] | None = None,
    min_effect: float = 0.03,
    alpha: float = 0.05,
    target_power: float = 0.80,
) -> GateReport:
    """Audit paired Inspect AI eval logs for ID alignment, sign-test power, and cluster DEFF."""
    gate_name = "adapters.inspect_eval_pair"
    domain = "stats_eval"

    samples_a = _extract_samples_list(log_a)
    samples_b = _extract_samples_list(log_b)

    map_a: dict[str, tuple[float, dict[str, Any]]] = {}
    map_b: dict[str, tuple[float, dict[str, Any]]] = {}
    for idx, s in enumerate(samples_a):
        sid, sc, meta = _parse_sample_record(s, idx)
        map_a[sid] = (sc, meta)
    for idx, s in enumerate(samples_b):
        sid, sc, meta = _parse_sample_record(s, idx)
        map_b[sid] = (sc, meta)

    shared_ids = sorted(set(map_a.keys()) & set(map_b.keys()))
    unpaired_count = len(set(map_a.keys()) ^ set(map_b.keys()))

    if not shared_ids:
        finding = Finding(
            code="INSPECT_NO_PAIRED_SAMPLES",
            severity=Severity.ERROR,
            message="Baseline and candidate Inspect logs share zero sample IDs.",
            subject="samples",
            remediation="Evaluate both models on identical task sample IDs.",
        )
        return GateReport(
            gate_name=gate_name,
            domain=domain,
            verdict=Verdict.FAIL,
            summary="Zero overlapping sample IDs between Inspect AI evaluation logs.",
            metrics={"unpaired_samples": unpaired_count},
            findings=(finding,),
        )

    wins = 0
    losses = 0
    ties = 0
    clusters_b: dict[str, list[int]] = {}
    for sid in shared_ids:
        sa, _ = map_a[sid]
        sb, meta_b = map_b[sid]
        if sb > sa + 1.0e-9:
            wins += 1
        elif sb < sa - 1.0e-9:
            losses += 1
        else:
            ties += 1

        if cluster_key is not None or judge_cal is not None:
            ck = str(meta_b.get(cluster_key, sid)) if cluster_key is not None else sid
            clusters_b.setdefault(ck, []).append(1 if sb >= 0.5 else 0)

    paired_rep = gate_paired_release(
        {
            "wins": wins,
            "losses": losses,
            "ties": ties,
            "min_effect": min_effect,
            "alpha": alpha,
            "target_power": target_power,
        },
        Path.cwd(),
    )

    findings = list(paired_rep.findings)
    verdicts = [paired_rep.verdict]
    metrics = dict(paired_rep.metrics)
    metrics["unpaired_samples"] = unpaired_count

    if unpaired_count > 0:
        findings.append(
            Finding(
                code="INSPECT_UNPAIRED_SAMPLE_IDS",
                severity=Severity.WARNING,
                message=f"Dropped {unpaired_count} unpaired sample ID(s) across log_a and log_b.",
                subject="sample_ids",
                measured=unpaired_count,
                threshold=0,
                remediation=(
                    "Ensure zero dropped/errored tasks so paired comparison covers 100% of items."
                ),
            )
        )
        if Verdict.FAIL not in verdicts:
            verdicts.append(Verdict.HOLD)

    if cluster_key is not None or judge_cal is not None:
        tpr, fpr = judge_cal if judge_cal is not None else (0.95, 0.05)
        cluster_rep = gate_judge_cluster_audit(
            {
                "clusters": list(clusters_b.values()),
                "judge_tpr": tpr,
                "judge_fpr": fpr,
                "min_corrected_lower_bound": 0.0,
            },
            Path.cwd(),
        )
        metrics["cluster_deff"] = cluster_rep.metrics.get("deff", 1.0)
        metrics["rogan_gladen_prevalence"] = cluster_rep.metrics.get("corrected_prevalence", 0.0)
        metrics["cluster_ci_low"] = cluster_rep.metrics.get("ci_low", 0.0)
        if cluster_rep.verdict == Verdict.FAIL:
            verdicts.append(Verdict.FAIL)
            findings.extend(cluster_rep.findings)

    final_verdict = (
        Verdict.FAIL
        if Verdict.FAIL in verdicts
        else Verdict.HOLD
        if Verdict.HOLD in verdicts
        else Verdict.INSUFFICIENT_POWER
        if Verdict.INSUFFICIENT_POWER in verdicts
        else Verdict.PASS
    )
    return GateReport(
        gate_name=gate_name,
        domain=domain,
        verdict=final_verdict,
        summary=(
            f"Inspect AI paired audit (N={len(shared_ids)}, W={wins}, L={losses}, T={ties}): "
            f"verdict={final_verdict.value}."
        ),
        metrics=metrics,
        findings=tuple(findings),
    )


def _strip_lean4_comments_and_strings(source: str) -> str:
    """Replace Lean 4 comments and string interiors with spaces while preserving newlines."""
    out: list[str] = []
    n = len(source)
    i = 0
    block_depth = 0

    while i < n:
        ch = source[i]
        nxt = source[i + 1] if i + 1 < n else ""

        if block_depth > 0:
            if ch == "/" and nxt == "-":
                block_depth += 1
                out.append("  ")
                i += 2
                continue
            if ch == "-" and nxt == "/":
                block_depth -= 1
                out.append("  ")
                i += 2
                continue
            out.append("\n" if ch == "\n" else " ")
            i += 1
            continue

        if ch == "/" and nxt == "-":
            block_depth = 1
            out.append("  ")
            i += 2
            continue

        if ch == "-" and nxt == "-":
            while i < n and source[i] != "\n":
                out.append(" ")
                i += 1
            continue

        if ch == '"':
            out.append('"')
            i += 1
            while i < n:
                c_str = source[i]
                if c_str == "\\" and i + 1 < n:
                    out.append("  ")
                    i += 2
                    continue
                if c_str == '"':
                    out.append('"')
                    i += 1
                    break
                out.append("\n" if c_str == "\n" else " ")
                i += 1
            continue

        out.append(ch)
        i += 1

    return "".join(out)


_LEAN_PARANOIA_RULES: tuple[tuple[str, re.Pattern[str], str], ...] = (
    (
        "LEAN_SORRY_DETECTED",
        re.compile(r"\b(?:sorry|admit)\b"),
        "Incomplete proof hole (`sorry` or `admit`) leaves theorem unproven.",
    ),
    (
        "LEAN_EXTERN_BYPASS",
        re.compile(r"@\[\s*extern\b|\bextern\s+\""),
        "`@[extern]` attribute can bind Lean declarations to unverified foreign C symbols.",
    ),
    (
        "LEAN_IMPLEMENTED_BY_BYPASS",
        re.compile(r"@\[\s*implemented_by\b"),
        "`@[implemented_by]` replaces kernel-checked definitions during compilation.",
    ),
    (
        "LEAN_CSIMP_BYPASS",
        re.compile(r"@\[\s*csimp\b"),
        "`@[csimp]` compiler rewrite attribute can undermine executable soundness.",
    ),
    (
        "LEAN_REDUCE_BOOL_BYPASS",
        re.compile(r"\b(?:Lean\.)?ofReduceBool\b|\b(?:Lean\.)?ofReduceNat\b"),
        "`ofReduceBool` / `ofReduceNat` trusts unverified compiler reduction inside the kernel.",
    ),
    (
        "LEAN_TRUST_COMPILER_BYPASS",
        re.compile(r"\btrustCompiler\b"),
        "`trustCompiler` bypasses constructive kernel reduction.",
    ),
    (
        "LEAN_NATIVE_DECIDE_BYPASS",
        re.compile(r"\bnative_decide\b"),
        "`native_decide` adds `Lean.ofReduceBool` compiler-trust axiom to proof environment.",
    ),
)

_LEAN_AXIOM_RE = re.compile(r"(?:^|\n)\s*(?:private\s+|protected\s+|noncomputable\s+)*axiom\b")


def audit_lean_submission(
    lean_dir: Path | str,
    *,
    allow_axioms: bool = False,
) -> GateReport:
    """Scan comment-stripped `.lean` files for `sorry`, `native_decide`, and `@[extern]`."""
    gate_name = "adapters.lean_paranoia_audit"
    domain = "agent_data_safety"
    target = Path(lean_dir)

    if target.is_file() and target.suffix == ".lean":
        lean_files = [target]
    elif target.is_dir():
        lean_files = sorted(p for p in target.rglob("*.lean") if p.is_file())
    else:
        lean_files = []

    if not lean_files:
        finding = Finding(
            code="LEAN_NO_SOURCE_FILES",
            severity=Severity.ERROR,
            message=f"No `.lean` files found at '{target}'.",
            subject=str(target),
            remediation=(
                "Point audit_lean_submission to a Lean 4 project directory or `.lean` file."
            ),
        )
        return GateReport(
            gate_name=gate_name,
            domain=domain,
            verdict=Verdict.FAIL,
            summary="No Lean 4 source files found to audit.",
            metrics={"files_scanned": 0},
            findings=(finding,),
        )

    findings: list[Finding] = []
    for file_path in lean_files:
        raw_src = file_path.read_text(encoding="utf-8", errors="replace")
        stripped_src = _strip_lean4_comments_and_strings(raw_src)
        rel_label = file_path.name if target.is_file() else file_path.relative_to(target).as_posix()

        for code, pattern, explanation in _LEAN_PARANOIA_RULES:
            for match in pattern.finditer(stripped_src):
                line_no = stripped_src.count("\n", 0, match.start()) + 1
                token_str = match.group(0).strip()
                findings.append(
                    Finding(
                        code=code,
                        severity=Severity.ERROR,
                        message=(
                            f"{rel_label}:{line_no}: forbidden token `{token_str}` ({explanation})"
                        ),
                        subject=f"{rel_label}:{line_no}",
                        measured=token_str,
                        threshold="zero kernel-bypass tokens",
                        remediation=(
                            "Replace with constructive kernel-checked Lean 4 tactics "
                            "(`decide`, `omega`, `ring`)."
                        ),
                        artifact_path=rel_label,
                        line=line_no,
                    )
                )

        if not allow_axioms:
            for match in _LEAN_AXIOM_RE.finditer(stripped_src):
                line_no = stripped_src.count("\n", 0, match.start()) + 1
                findings.append(
                    Finding(
                        code="LEAN_CUSTOM_AXIOM_DETECTED",
                        severity=Severity.ERROR,
                        message=f"{rel_label}:{line_no}: custom `axiom` declaration detected.",
                        subject=f"{rel_label}:{line_no}",
                        measured="axiom",
                        threshold="zero custom axioms",
                        remediation=(
                            "Prove helper lemmas constructively instead of declaring custom axioms."
                        ),
                        artifact_path=rel_label,
                        line=line_no,
                    )
                )

    verdict = Verdict.FAIL if findings else Verdict.PASS
    return GateReport(
        gate_name=gate_name,
        domain=domain,
        verdict=verdict,
        summary=(
            f"Scanned {len(lean_files)} Lean 4 file(s): "
            f"{len(findings)} soundness-bypass finding(s)."
        ),
        metrics={
            "files_scanned": len(lean_files),
            "violations_found": len(findings),
        },
        findings=tuple(findings),
    )
