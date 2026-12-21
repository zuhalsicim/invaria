# Copyright 2026 Zuhal Karadavut
# SPDX-License-Identifier: Apache-2.0
"""FFT wave-optics angular-spectrum and Fresnel Nyquist phase-chirp aliasing gate."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np

from invaria.core.array_io import as_f64_array
from invaria.core.models import Finding, GateReport, Severity, Verdict
from invaria.core.registry import register_gate
from invaria.packs.geometry_quantum.manifold import DOMAIN


@register_gate(
    name="optics.nyquist_propagation",
    domain=DOMAIN,
    description=(
        "Audits angular-spectrum and Fresnel wave-optics grid pitch dx against wavelength, "
        "aperture width L, propagation distance z, and Nyquist chirp phase steps |dphi| <= pi."
    ),
    source_repos=("differentiable-optics", "proximafusion/raytrax"),
)
def check_nyquist_propagation(params: dict[str, Any], _base_dir: Path) -> GateReport:
    """Verify wave-optics Nyquist transfer/impulse sampling bounds and unwrapped phase steps."""
    gate_name = "optics.nyquist_propagation"
    wavelength_m = float(params.get("wavelength_m", 532.0e-9))
    dx_m = float(params.get("dx_m", 5.0e-6))
    raw_grid_n = params.get("grid_size", 256)
    pad_factor = float(params.get("pad_factor", 1.0))
    propagation_z_m = float(params.get("propagation_z_m", 0.006))
    propagator = str(params.get("propagator", "angular_spectrum")).strip().lower()

    if isinstance(raw_grid_n, bool) or not isinstance(raw_grid_n, int) or raw_grid_n < 2:
        finding = Finding(
            code="OPTICS_INVALID_GRID",
            severity=Severity.ERROR,
            message=f"grid_size ({raw_grid_n!r}) must be an integer >= 2.",
            subject="grid_size",
            remediation="Specify an integer spatial FFT grid_size >= 2.",
        )
        return GateReport(
            gate_name=gate_name,
            domain=DOMAIN,
            verdict=Verdict.FAIL,
            summary="Invalid spatial grid_size for wave-optics Nyquist audit.",
            findings=(finding,),
        )

    grid_n = int(raw_grid_n)
    raw_aperture = params.get("aperture_width_m")
    aperture_l_m = float(raw_aperture) if raw_aperture is not None else float(grid_n * dx_m)

    if (
        not all(
            math.isfinite(v)
            for v in (wavelength_m, dx_m, pad_factor, propagation_z_m, aperture_l_m)
        )
        or wavelength_m <= 0.0
        or dx_m <= 0.0
        or aperture_l_m <= 0.0
        or pad_factor < 1.0
        or propagation_z_m < 0.0
        or propagator not in ("angular_spectrum", "transfer_function", "impulse_response")
    ):
        finding = Finding(
            code="OPTICS_INVALID_GRID",
            severity=Severity.ERROR,
            message=(
                "wavelength_m > 0, dx_m > 0, aperture_width_m > 0, pad_factor >= 1.0, "
                "propagation_z_m >= 0, and propagator in "
                "('angular_spectrum', 'transfer_function', 'impulse_response') are required."
            ),
            subject="wavelength_m",
            remediation="Supply positive physical wave-optics grid parameters.",
        )
        return GateReport(
            gate_name=gate_name,
            domain=DOMAIN,
            verdict=Verdict.FAIL,
            summary="Invalid or non-positive optical propagation parameters.",
            findings=(finding,),
        )

    l_eff_m = aperture_l_m * pad_factor
    inv_lambda_sq = 1.0 / (wavelength_m * wavelength_m)
    nyquist_corner_sq = 1.0 / (2.0 * dx_m * dx_m)
    radicand = max(0.0, inv_lambda_sq - nyquist_corner_sq)
    z_critical_m = l_eff_m * dx_m * math.sqrt(radicand)
    fresnel_z_critical_m = (l_eff_m * dx_m) / wavelength_m
    impulse_max_dx_m = (
        wavelength_m * math.sqrt(propagation_z_m * propagation_z_m + 0.5 * l_eff_m * l_eff_m)
    ) / l_eff_m

    findings: list[Finding] = []
    if radicand <= 0.0:
        # Grid pitch dx <= lambda / sqrt(2) enters evanescent corner regime; use band-limited ASM
        max_chirp_step_rad = (math.pi * wavelength_m * propagation_z_m) / (dx_m * l_eff_m)
    elif propagator in ("angular_spectrum", "transfer_function"):
        max_chirp_step_rad = (
            math.pi * (propagation_z_m / z_critical_m) if z_critical_m > 0.0 else 0.0
        )
    else:
        max_chirp_step_rad = (
            math.pi * (z_critical_m / propagation_z_m) if propagation_z_m > 1.0e-18 else math.inf
        )

    if propagator in ("angular_spectrum", "transfer_function"):
        if radicand > 0.0 and propagation_z_m > z_critical_m * (1.0 + 1.0e-9):
            min_pad = math.ceil(propagation_z_m / max(z_critical_m / pad_factor, 1.0e-18))
            findings.append(
                Finding(
                    code="NYQUIST_PHASE_ALIASING",
                    severity=Severity.ERROR,
                    message=(
                        f"Transfer-function angular-spectrum propagation z={propagation_z_m:.5f} m "
                        f"exceeds Nyquist critical distance z_critical={z_critical_m:.5f} m "
                        f"(edge phase step {max_chirp_step_rad:.3f} rad > pi), causing wrap-around "
                        f"phase-aliasing ghosts."
                    ),
                    subject="propagation_z_m",
                    measured=round(max_chirp_step_rad, 6),
                    threshold=round(math.pi, 6),
                    remediation=(
                        f"Apply band-limited ASM frequency masking, zero-pad aperture by at least "
                        f"pad_factor >= {min_pad}, or switch to impulse-response propagation."
                    ),
                )
            )
        elif radicand <= 0.0 and max_chirp_step_rad > math.pi * (1.0 + 1.0e-9):
            findings.append(
                Finding(
                    code="NYQUIST_PHASE_ALIASING",
                    severity=Severity.ERROR,
                    message=(
                        f"Sub-wavelength corner grid (dx={dx_m:.3e} m) exceeds Fresnel chirp "
                        f"Nyquist step ({max_chirp_step_rad:.3f} rad > pi) "
                        f"at z={propagation_z_m:.5f} m."
                    ),
                    subject="propagation_z_m",
                    measured=round(max_chirp_step_rad, 6),
                    threshold=round(math.pi, 6),
                    remediation=(
                        "Zero-pad the FFT window and filter evanescent frequencies "
                        "k_x^2 + k_y^2 > k^2."
                    ),
                )
            )
    else:
        # Direct-space impulse-response sampling requires dx <= lambda * sqrt(z^2 + L^2/2) / L
        if dx_m > impulse_max_dx_m * (1.0 + 1.0e-9):
            findings.append(
                Finding(
                    code="NYQUIST_PHASE_ALIASING",
                    severity=Severity.ERROR,
                    message=(
                        f"Impulse-response grid pitch dx={dx_m:.3e} m exceeds Nyquist spatial "
                        f"sampling bound {impulse_max_dx_m:.3e} m at z={propagation_z_m:.5f} m."
                    ),
                    subject="dx_m",
                    measured=dx_m,
                    threshold=round(impulse_max_dx_m, 10),
                    remediation=(
                        "Refine spatial pixel pitch dx_m or use transfer-function angular-spectrum "
                        "propagation for near-field distances z < z_critical."
                    ),
                )
            )

    raw_phase_field = params.get("phase_field")
    measured_field_step = 0.0
    if raw_phase_field is not None:
        try:
            phase_arr = as_f64_array(raw_phase_field)
        except (ValueError, TypeError):
            phase_arr = np.array([math.nan], dtype=np.float64)
        if phase_arr.ndim not in (1, 2) or phase_arr.size < 2 or not np.all(np.isfinite(phase_arr)):
            findings.append(
                Finding(
                    code="OPTICS_INVALID_GRID",
                    severity=Severity.ERROR,
                    message="phase_field must be a finite 1D or 2D unwrapped phase array.",
                    subject="phase_field",
                    remediation="Pass a finite 1D or 2D phase_field in radians.",
                )
            )
        else:
            if phase_arr.ndim == 1:
                measured_field_step = float(np.max(np.abs(np.diff(phase_arr))))
            else:
                dx_step = (
                    float(np.max(np.abs(np.diff(phase_arr, axis=1))))
                    if phase_arr.shape[1] > 1
                    else 0.0
                )
                dy_step = (
                    float(np.max(np.abs(np.diff(phase_arr, axis=0))))
                    if phase_arr.shape[0] > 1
                    else 0.0
                )
                measured_field_step = max(dx_step, dy_step)
            if measured_field_step > math.pi * (1.0 + 1.0e-9):
                findings.append(
                    Finding(
                        code="PHASE_MASK_GRADIENT_ALIASING",
                        severity=Severity.ERROR,
                        message=(
                            f"Phase mask adjacent pixel jump {measured_field_step:.4f} rad > pi "
                            f"aliases high-angle diffraction orders."
                        ),
                        subject="phase_field",
                        measured=round(measured_field_step, 6),
                        threshold=round(math.pi, 6),
                        remediation=(
                            "Subsample phase mask onto finer dx_m or regularize phase slope."
                        ),
                    )
                )

    safe_chirp = round(max_chirp_step_rad, 6) if math.isfinite(max_chirp_step_rad) else 1.0e12
    verdict = Verdict.FAIL if findings else Verdict.PASS
    return GateReport(
        gate_name=gate_name,
        domain=DOMAIN,
        verdict=verdict,
        summary=(
            f"Wave-optics {propagator} audit: z={propagation_z_m:.4f} m, "
            f"z_critical={z_critical_m:.4f} m, max_chirp_step={safe_chirp:.3f} rad."
        ),
        metrics={
            "propagator": propagator,
            "wavelength_m": wavelength_m,
            "dx_m": dx_m,
            "grid_size": grid_n,
            "effective_aperture_m": l_eff_m,
            "propagation_z_m": propagation_z_m,
            "z_critical_m": round(z_critical_m, 9),
            "fresnel_z_critical_m": round(fresnel_z_critical_m, 9),
            "impulse_max_dx_m": round(impulse_max_dx_m, 10),
            "max_chirp_phase_step_rad": safe_chirp,
            "phase_field_max_step_rad": round(measured_field_step, 6),
        },
        findings=tuple(findings),
    )
