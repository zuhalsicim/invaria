# Copyright 2026 Zuhal Karadavut
# SPDX-License-Identifier: Apache-2.0
"""Quantum density-matrix Hermiticity, unit trace, positivity, and purity gate."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np

from invaria.core.array_io import as_complex128_array, as_f64_array
from invaria.core.models import Finding, GateReport, Severity, Verdict
from invaria.core.registry import register_gate
from invaria.packs.geometry_quantum.manifold import DOMAIN


@register_gate(
    name="quantum.cptp_trace_positivity",
    domain=DOMAIN,
    description=(
        "Verifies quantum density matrices rho for Hermiticity ||rho - rho^dagger||_F, "
        "unit trace |Tr(rho) - 1|, minimum Hermitian eigenvalue lambda_min >= -tol, "
        "and physical purity Tr(rho^2) <= 1 + tol."
    ),
    source_repos=("Qiskit/qiskit", "pulser-dev/Pulser", "pasqal-io/emulators"),
)
def check_cptp_trace_positivity(params: dict[str, Any], _base_dir: Path) -> GateReport:
    """Audit density matrix rho (via `rho` or `rho_real` + `rho_imag`) for CPTP physicality."""
    gate_name = "quantum.cptp_trace_positivity"
    tol = float(params.get("tol", 1.0e-6))

    raw_rho = params.get("rho")
    raw_real = params.get("rho_real")
    raw_imag = params.get("rho_imag")

    try:
        if raw_rho is not None:
            rho = as_complex128_array(raw_rho)
        elif raw_real is not None:
            real_part = as_f64_array(raw_real)
            if raw_imag is not None:
                imag_part = as_f64_array(raw_imag)
                if imag_part.shape != real_part.shape:
                    raise ValueError(
                        f"rho_real {real_part.shape} and rho_imag {imag_part.shape} mismatch."
                    )
                rho = (real_part + 1j * imag_part).astype(np.complex128)
            else:
                rho = real_part.astype(np.complex128)
        else:
            # Default valid damped Bell-like 2-level density matrix
            rho = np.array([[0.65, 0.25 - 0.10j], [0.25 + 0.10j, 0.35]], dtype=np.complex128)
    except (ValueError, TypeError) as exc:
        finding = Finding(
            code="QUANTUM_INVALID_DENSITY_MATRIX",
            severity=Severity.ERROR,
            message=f"Density matrix input could not be coerced to complex128 matrix: {exc}",
            subject="rho",
            remediation="Pass a square 2D complex `rho` or matching 2D `rho_real` and `rho_imag`.",
        )
        return GateReport(
            gate_name=gate_name,
            domain=DOMAIN,
            verdict=Verdict.FAIL,
            summary="Malformed quantum density matrix input.",
            findings=(finding,),
        )

    if (
        rho.ndim != 2
        or rho.shape[0] == 0
        or rho.shape[0] != rho.shape[1]
        or not (np.all(np.isfinite(rho.real)) and np.all(np.isfinite(rho.imag)))
        or not math.isfinite(tol)
        or tol < 0.0
    ):
        finding = Finding(
            code="QUANTUM_INVALID_DENSITY_MATRIX",
            severity=Severity.ERROR,
            message=(
                f"Density matrix rho must be a finite non-empty square (d x d) matrix with "
                f"tol >= 0; got shape={rho.shape}, tol={tol!r}."
            ),
            subject="rho",
            remediation="Supply a finite square (d, d) density matrix and non-negative tolerance.",
        )
        return GateReport(
            gate_name=gate_name,
            domain=DOMAIN,
            verdict=Verdict.FAIL,
            summary="Invalid density matrix shape, non-finite entries, or negative tolerance.",
            findings=(finding,),
        )

    dim = int(rho.shape[0])
    rho_dag = rho.conj().T
    hermiticity_err = float(np.linalg.norm(rho - rho_dag, ord="fro"))
    tr_complex = complex(np.trace(rho))
    trace_err = float(abs(tr_complex - (1.0 + 0.0j)))

    rho_herm = 0.5 * (rho + rho_dag)
    eigvals = np.linalg.eigvalsh(rho_herm)
    min_eig = float(np.min(eigvals))
    max_eig = float(np.max(eigvals))
    purity = float(np.real(np.trace(rho @ rho)))

    findings: list[Finding] = []
    if hermiticity_err > tol:
        findings.append(
            Finding(
                code="QUANTUM_NON_HERMITIAN_DENSITY",
                severity=Severity.ERROR,
                message=(
                    f"Density matrix violates Hermiticity: ||rho - rho^dagger||_F = "
                    f"{hermiticity_err:.3e} > tol {tol:.3e}."
                ),
                subject="rho",
                measured=round(hermiticity_err, 10),
                threshold=tol,
                remediation="Symmetrize or use Kraus/Choi CPTP channel propagation.",
            )
        )

    if trace_err > tol:
        findings.append(
            Finding(
                code="QUANTUM_TRACE_DRIFT",
                severity=Severity.ERROR,
                message=(
                    f"Density matrix trace drifted from unity: |Tr(rho) - 1| = "
                    f"{trace_err:.3e} > tol {tol:.3e} (Re(Tr)={tr_complex.real:.6f})."
                ),
                subject="trace",
                measured=round(trace_err, 10),
                threshold=tol,
                remediation="Use trace-preserving Lindblad or Kraus updates and check norm leak.",
            )
        )

    if min_eig < -tol:
        findings.append(
            Finding(
                code="QUANTUM_NEGATIVE_EIGENVALUE",
                severity=Severity.ERROR,
                message=(
                    f"Density matrix has unphysical negative eigenvalue lambda_min = "
                    f"{min_eig:.6e} < -{tol:.3e}."
                ),
                subject="eigenvalues",
                measured=round(min_eig, 10),
                threshold=-tol,
                remediation=(
                    "Reduce master-equation solver timestep, tighten ODE tolerances, or "
                    "evolve via completely positive Kraus operators."
                ),
            )
        )

    min_purity_floor = (1.0 / dim) - max(tol, 10.0 * trace_err)
    if purity > 1.0 + tol or (trace_err <= tol and purity < min_purity_floor - tol):
        findings.append(
            Finding(
                code="QUANTUM_UNPHYSICAL_PURITY",
                severity=Severity.ERROR,
                message=(
                    f"Density matrix purity Tr(rho^2) = {purity:.6f} lies outside physical "
                    f"interval [1/{dim}, 1] (tol={tol:.3e})."
                ),
                subject="purity",
                measured=round(purity, 10),
                threshold=1.0 + tol,
                remediation=(
                    "Check coherence damping terms so off-diagonal elements satisfy "
                    "|rho_ij|^2 <= rho_ii rho_jj."
                ),
            )
        )

    verdict = Verdict.FAIL if findings else Verdict.PASS
    return GateReport(
        gate_name=gate_name,
        domain=DOMAIN,
        verdict=verdict,
        summary=(
            f"d={dim} density matrix: |Tr(rho)-1|={trace_err:.2e}, "
            f"||rho-rho^dag||_F={hermiticity_err:.2e}, lambda_min={min_eig:.3e}, "
            f"purity={purity:.4f}."
        ),
        metrics={
            "hilbert_dim": dim,
            "trace_real": round(float(tr_complex.real), 10),
            "trace_imag": round(float(tr_complex.imag), 10),
            "trace_error": round(trace_err, 10),
            "hermiticity_fro_error": round(hermiticity_err, 10),
            "min_eigenvalue": round(min_eig, 10),
            "max_eigenvalue": round(max_eig, 10),
            "purity": round(purity, 10),
            "tol": tol,
        },
        findings=tuple(findings),
    )
