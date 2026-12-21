# Copyright 2026 Zuhal Karadavut
# SPDX-License-Identifier: Apache-2.0
"""Pasteur Labs Tesseract differentiable pipeline audit (eps-free adjoints & fault localization)."""

from __future__ import annotations

import inspect
import math
from collections.abc import Callable, Sequence
from typing import Any, Protocol, runtime_checkable

import numpy as np
from numpy.typing import NDArray

from invaria.core.array_io import as_f64_array
from invaria.core.models import Finding, GateReport, Severity, Verdict


@runtime_checkable
class TesseractStageProtocol(Protocol):
    """Duck-typed protocol for Tesseract modules or differentiable simulation stages."""

    def apply(self, inputs: Any) -> Any: ...


def _flatten_structured(value: Any) -> tuple[NDArray[np.float64], Any]:
    """Flatten an array or dict-of-arrays into a 1D float64 vector and structure spec."""
    if isinstance(value, dict):
        keys = sorted(str(k) for k in value)
        parts: list[NDArray[np.float64]] = []
        shapes: dict[str, tuple[int, ...]] = {}
        for k in keys:
            arr = as_f64_array(value[k])
            shapes[k] = arr.shape
            parts.append(arr.ravel())
        flat = np.concatenate(parts) if parts else np.empty(0, dtype=np.float64)
        return flat, ("dict", keys, shapes)

    arr = as_f64_array(value)
    return arr.ravel(), ("array", arr.shape)


def _unflatten_structured(flat: NDArray[np.float64], spec: Any) -> Any:
    kind = spec[0]
    if kind == "dict":
        _, keys, shapes = spec
        out: dict[str, NDArray[np.float64]] = {}
        offset = 0
        for k in keys:
            shape = shapes[k]
            size = int(np.prod(shape)) if shape else 1
            out[k] = flat[offset : offset + size].reshape(shape)
            offset += size
        return out
    _, shape = spec
    return flat.reshape(shape)


def _uses_four_arg_tesseract_signature(fn: Callable[..., Any]) -> bool:
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return False
    pos_params = [
        p
        for p in sig.parameters.values()
        if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
    ]
    required_pos = [p for p in pos_params if p.default is inspect.Parameter.empty]
    return len(required_pos) >= 4


def _call_stage_jvp(stage: Any, x_in: Any, y_out: Any, tangent_in: Any) -> Any:
    fn = getattr(stage, "jacobian_vector_product", None) or getattr(stage, "jvp", None)
    if not callable(fn):
        raise AttributeError(f"Stage {stage!r} must implement 'jacobian_vector_product' or 'jvp'.")
    if (
        isinstance(x_in, dict)
        and isinstance(y_out, dict)
        and _uses_four_arg_tesseract_signature(fn)
    ):
        return fn(x_in, sorted(x_in.keys()), sorted(y_out.keys()), tangent_in)
    return fn(x_in, tangent_in)


def _call_stage_vjp(stage: Any, x_in: Any, y_out: Any, cotangent_out: Any) -> Any:
    fn = getattr(stage, "vector_jacobian_product", None) or getattr(stage, "vjp", None)
    if not callable(fn):
        raise AttributeError(f"Stage {stage!r} must implement 'vector_jacobian_product' or 'vjp'.")
    if (
        isinstance(x_in, dict)
        and isinstance(y_out, dict)
        and _uses_four_arg_tesseract_signature(fn)
    ):
        return fn(x_in, sorted(x_in.keys()), sorted(y_out.keys()), cotangent_out)
    return fn(x_in, cotangent_out)


def audit_tesseract_pipeline(
    stages: TesseractStageProtocol | Sequence[TesseractStageProtocol],
    inputs: Any,
    *,
    conservation_fn: Callable[[Any, Any], float] | None = None,
    seed: int = 0,
    adj_rtol: float = 1.0e-4,
    fd_rtol: float = 1.0e-2,
    conservation_atol: float = 1.0e-5,
) -> GateReport:
    """Audit differentiable Tesseract stages via eps-free JVP/VJP duality and Richardson FD."""
    gate_name = "adapters.tesseract_pipeline"
    domain = "physics_sim"

    raw_stages: Any = stages
    if hasattr(raw_stages, "apply") and callable(getattr(raw_stages, "apply", None)):
        stage_list: list[Any] = [raw_stages]
    elif isinstance(raw_stages, Sequence) and not isinstance(raw_stages, (str, bytes)):
        stage_list = list(raw_stages)
    else:
        raise TypeError("stages must be a TesseractStageProtocol object or a sequence of stages.")

    if not stage_list:
        finding = Finding(
            code="TESSERACT_EMPTY_PIPELINE",
            severity=Severity.ERROR,
            message="Tesseract pipeline contains zero stages.",
            subject="stages",
            remediation="Pass at least one differentiable stage exposing apply, jvp, and vjp.",
        )
        return GateReport(
            gate_name=gate_name,
            domain=domain,
            verdict=Verdict.FAIL,
            summary="Empty Tesseract pipeline.",
            findings=(finding,),
        )

    rng = np.random.default_rng(seed)
    findings: list[Finding] = []
    curr_x = inputs

    worst_adj_rel_err = 0.0
    worst_fd_rel_err = 0.0
    worst_cons_defect = 0.0
    faulty_stage_index = -1
    faulty_stage_name = ""
    has_hard_failure = False
    has_hold_warning = False

    for idx, stage in enumerate(stage_list):
        stage_name = str(getattr(stage, "name", None) or f"stage_{idx}")
        apply_fn = getattr(stage, "apply", None)
        if not callable(apply_fn):
            has_hard_failure = True
            if faulty_stage_index < 0:
                faulty_stage_index = idx
                faulty_stage_name = stage_name
            findings.append(
                Finding(
                    code="TESSERACT_MISSING_METHODS",
                    severity=Severity.ERROR,
                    message=f"Stage '{stage_name}' does not implement callable 'apply'.",
                    subject=stage_name,
                    remediation=(
                        "Implement apply, jvp/jacobian_vector_product, and "
                        "vjp/vector_jacobian_product."
                    ),
                )
            )
            break

        x_flat, x_spec = _flatten_structured(curr_x)
        y_out = apply_fn(curr_x)
        y_flat, y_spec = _flatten_structured(y_out)

        if (
            x_flat.size == 0
            or y_flat.size == 0
            or not np.all(np.isfinite(x_flat))
            or not np.all(np.isfinite(y_flat))
        ):
            has_hard_failure = True
            if faulty_stage_index < 0:
                faulty_stage_index = idx
                faulty_stage_name = stage_name
            findings.append(
                Finding(
                    code="TESSERACT_NONFINITE_PRIMAL",
                    severity=Severity.ERROR,
                    message=f"Stage '{stage_name}' emitted empty or non-finite primal output.",
                    subject=stage_name,
                    remediation="Guard solver denominators and check forward pass for NaN/Inf.",
                )
            )
            break

        v_raw = np.asarray(rng.standard_normal((int(x_flat.shape[0]),)), dtype=np.float64)
        u_raw = np.asarray(rng.standard_normal((int(y_flat.shape[0]),)), dtype=np.float64)
        v_flat = v_raw / max(float(np.linalg.norm(v_raw)), 1.0e-12)
        u_flat = u_raw / max(float(np.linalg.norm(u_raw)), 1.0e-12)

        v_struct = _unflatten_structured(v_flat, x_spec)
        u_struct = _unflatten_structured(u_flat, y_spec)

        try:
            jvp_out = _call_stage_jvp(stage, curr_x, y_out, v_struct)
            vjp_out = _call_stage_vjp(stage, curr_x, y_out, u_struct)
        except AttributeError as exc:
            has_hard_failure = True
            if faulty_stage_index < 0:
                faulty_stage_index = idx
                faulty_stage_name = stage_name
            findings.append(
                Finding(
                    code="TESSERACT_MISSING_METHODS",
                    severity=Severity.ERROR,
                    message=str(exc),
                    subject=stage_name,
                    remediation=(
                        "Expose jacobian_vector_product (or jvp) and "
                        "vector_jacobian_product (or vjp)."
                    ),
                )
            )
            break

        jvp_flat, _ = _flatten_structured(jvp_out)
        vjp_flat, _ = _flatten_structured(vjp_out)

        if (
            jvp_flat.shape != y_flat.shape
            or vjp_flat.shape != x_flat.shape
            or not np.all(np.isfinite(jvp_flat))
            or not np.all(np.isfinite(vjp_flat))
        ):
            has_hard_failure = True
            if faulty_stage_index < 0:
                faulty_stage_index = idx
                faulty_stage_name = stage_name
            findings.append(
                Finding(
                    code="TESSERACT_NONFINITE_ADJOINT",
                    severity=Severity.ERROR,
                    message=(
                        f"Stage '{stage_name}' returned non-finite or shape-mismatched JVP/VJP."
                    ),
                    subject=stage_name,
                    remediation=(
                        "Ensure JVP matches output shape and VJP matches input shape without NaN."
                    ),
                )
            )
            break

        # 1. Eps-free bilinear adjoint identity: <JVP(v), u> == <v, VJP(u)>
        jvp_dot_u = float(np.dot(jvp_flat, u_flat))
        v_dot_vjp = float(np.dot(v_flat, vjp_flat))
        adj_denom = max(abs(jvp_dot_u), abs(v_dot_vjp), 1.0e-12)
        adj_rel_err = abs(jvp_dot_u - v_dot_vjp) / adj_denom
        worst_adj_rel_err = max(worst_adj_rel_err, adj_rel_err)

        # 2. Two-step Richardson central differences + C0 kink + float32 stagnation probes
        x_scale = max(1.0, float(np.max(np.abs(x_flat))))
        h1 = 1.0e-3 * x_scale
        h2 = 0.5 * h1
        h_tiny = 1.0e-7 * x_scale

        y_p1, _ = _flatten_structured(apply_fn(_unflatten_structured(x_flat + h1 * v_flat, x_spec)))
        y_m1, _ = _flatten_structured(apply_fn(_unflatten_structured(x_flat - h1 * v_flat, x_spec)))
        y_p2, _ = _flatten_structured(apply_fn(_unflatten_structured(x_flat + h2 * v_flat, x_spec)))
        y_m2, _ = _flatten_structured(apply_fn(_unflatten_structured(x_flat - h2 * v_flat, x_spec)))
        y_pt, _ = _flatten_structured(
            apply_fn(_unflatten_structured(x_flat + h_tiny * v_flat, x_spec))
        )
        y_mt, _ = _flatten_structured(
            apply_fn(_unflatten_structured(x_flat - h_tiny * v_flat, x_spec))
        )

        c1 = float(np.dot(y_p1 - y_m1, u_flat) / (2.0 * h1))
        c2 = float(np.dot(y_p2 - y_m2, u_flat) / (2.0 * h2))
        c_rich = (4.0 * c2 - c1) / 3.0

        fwd_h2 = float(np.dot(y_p2 - y_flat, u_flat) / h2)
        bwd_h2 = float(np.dot(y_flat - y_m2, u_flat) / h2)
        one_sided_gap = abs(fwd_h2 - bwd_h2)
        one_sided_scale = max(abs(fwd_h2), abs(bwd_h2), 1.0e-8)
        is_c0_kink = (one_sided_gap / one_sided_scale) > max(0.15, 5.0 * fd_rtol) and abs(
            c2 - c1
        ) <= 0.05 * one_sided_gap

        tiny_diff_norm = float(np.linalg.norm(y_pt - y_mt))
        is_fp32_stagnated = tiny_diff_norm == 0.0 and abs(jvp_dot_u) > 1.0e-6

        fd_denom = max(abs(jvp_dot_u), abs(c_rich), 1.0e-10)
        jvp_vs_fd_rel = abs(jvp_dot_u - c_rich) / fd_denom
        vjp_vs_fd_rel = abs(v_dot_vjp - c_rich) / max(abs(v_dot_vjp), abs(c_rich), 1.0e-10)
        worst_fd_rel_err = max(worst_fd_rel_err, jvp_vs_fd_rel, vjp_vs_fd_rel)

        if adj_rel_err > adj_rtol:
            has_hard_failure = True
            if faulty_stage_index < 0:
                faulty_stage_index = idx
                faulty_stage_name = stage_name
            broken_side = (
                "custom VJP disagrees with JVP and Richardson FD"
                if (jvp_vs_fd_rel <= fd_rtol < vjp_vs_fd_rel)
                else "custom JVP disagrees with VJP and Richardson FD"
                if (vjp_vs_fd_rel <= fd_rtol < jvp_vs_fd_rel)
                else "JVP and VJP bilinear inner products diverge"
            )
            findings.append(
                Finding(
                    code="TESSERACT_CUSTOM_ADJOINT_MISMATCH",
                    severity=Severity.ERROR,
                    message=(
                        f"Stage '{stage_name}' failed eps-free bilinear adjoint duality: "
                        f"<JVP(v), u>={jvp_dot_u:.6e} vs <v, VJP(u)>={v_dot_vjp:.6e} "
                        f"(rel_err={adj_rel_err:.3e} > {adj_rtol:.3e}; {broken_side})."
                    ),
                    subject=stage_name,
                    measured=round(adj_rel_err, 10),
                    threshold=adj_rtol,
                    remediation=(
                        f"Fix transpose/sign bug in '{stage_name}' custom adjoint rule so "
                        f"<J v, u> == <v, J^T u> to machine precision."
                    ),
                )
            )
        elif is_c0_kink:
            has_hold_warning = True
            if faulty_stage_index < 0:
                faulty_stage_index = idx
                faulty_stage_name = stage_name
            findings.append(
                Finding(
                    code="TESSERACT_C0_KINK_DETECTED",
                    severity=Severity.WARNING,
                    message=(
                        f"Stage '{stage_name}' satisfies <JVP(v), u> == <v, VJP(u)> "
                        f"(rel_err={adj_rel_err:.2e}), while one-sided directional slopes jump "
                        f"across a C0 kink (d+={fwd_h2:.4e}, d-={bwd_h2:.4e})."
                    ),
                    subject=stage_name,
                    measured=round(one_sided_gap / one_sided_scale, 8),
                    threshold=fd_rtol,
                    remediation=(
                        "Finite-difference discrepancy comes from a non-smooth C0 kink (such as "
                        "ReLU, abs, or flux limiter) rather than a transpose bug."
                    ),
                )
            )
        elif is_fp32_stagnated:
            has_hold_warning = True
            if faulty_stage_index < 0:
                faulty_stage_index = idx
                faulty_stage_name = stage_name
            findings.append(
                Finding(
                    code="TESSERACT_FLOAT32_FD_STAGNATION",
                    severity=Severity.WARNING,
                    message=(
                        f"Stage '{stage_name}' satisfies exact JVP/VJP duality "
                        f"(rel_err={adj_rel_err:.2e}), while micro-step h={h_tiny:.2e} rounded "
                        f"to zero change in float32 primal arithmetic."
                    ),
                    subject=stage_name,
                    measured=0.0,
                    threshold=h_tiny,
                    remediation=(
                        "Prefer eps-free bilinear <JVP(v), u> == <v, VJP(u)> tests over tiny-eps "
                        "finite differences on float32 solvers."
                    ),
                )
            )
        elif jvp_vs_fd_rel > fd_rtol:
            has_hard_failure = True
            if faulty_stage_index < 0:
                faulty_stage_index = idx
                faulty_stage_name = stage_name
            findings.append(
                Finding(
                    code="TESSERACT_ANALYTIC_DERIVATIVE_MISMATCH",
                    severity=Severity.ERROR,
                    message=(
                        f"Stage '{stage_name}' JVP and VJP are mutually transpose-consistent "
                        f"yet diverge from smooth Richardson central differences "
                        f"({jvp_dot_u:.6e} vs {c_rich:.6e}, "
                        f"rel_err={jvp_vs_fd_rel:.3e} > {fd_rtol:.3e})."
                    ),
                    subject=stage_name,
                    measured=round(jvp_vs_fd_rel, 8),
                    threshold=fd_rtol,
                    remediation=(
                        f"Include missing implicit/state dependence terms in '{stage_name}' "
                        f"linearization."
                    ),
                )
            )

        if conservation_fn is not None:
            cons_val = float(conservation_fn(curr_x, y_out))
            cons_defect = abs(cons_val) if math.isfinite(cons_val) else math.inf
            if math.isfinite(cons_defect):
                worst_cons_defect = max(worst_cons_defect, cons_defect)
            if not math.isfinite(cons_defect) or cons_defect > conservation_atol:
                has_hard_failure = True
                if faulty_stage_index < 0:
                    faulty_stage_index = idx
                    faulty_stage_name = stage_name
                findings.append(
                    Finding(
                        code="TESSERACT_CONSERVATION_BREACH",
                        severity=Severity.ERROR,
                        message=(
                            f"Stage '{stage_name}' violated conservation invariant: "
                            f"|defect|={cons_defect:.4e} > {conservation_atol:.4e}."
                        ),
                        subject=stage_name,
                        measured=round(cons_defect, 10)
                        if math.isfinite(cons_defect)
                        else "non-finite",
                        threshold=conservation_atol,
                        remediation=f"Enforce conservation projection on stage '{stage_name}'.",
                    )
                )

        curr_x = y_out

    if has_hard_failure:
        verdict = Verdict.FAIL
    elif has_hold_warning:
        verdict = Verdict.HOLD
    else:
        verdict = Verdict.PASS

    loc_note = f", localized='{faulty_stage_name}'" if faulty_stage_name else ""
    return GateReport(
        gate_name=gate_name,
        domain=domain,
        verdict=verdict,
        summary=(
            f"Audited {len(stage_list)} Tesseract stage(s): max_adjoint_rel_err="
            f"{worst_adj_rel_err:.2e}, max_fd_rel_err={worst_fd_rel_err:.2e}{loc_note}."
        ),
        metrics={
            "stages_audited": len(stage_list),
            "max_adjoint_rel_error": round(worst_adj_rel_err, 10),
            "max_richardson_fd_rel_error": round(worst_fd_rel_err, 10),
            "max_conservation_defect": round(worst_cons_defect, 10),
            "faulty_stage_index": faulty_stage_index,
            "faulty_stage_name": faulty_stage_name,
        },
        findings=tuple(findings),
    )
