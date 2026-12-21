"""Built-in 6-domain 22-gate passing, silent-failure, and coupled demonstration suites."""

from __future__ import annotations

import time

from invaria._vericore_bridge import check_frechet_consistency
from invaria.adapters.cps import certify_polynomial_lyapunov
from invaria.core.config import GateInvocationConfig, SuiteManifest
from invaria.core.models import GateReport, SuiteReport, Verdict
from invaria.core.runner import run_manifest


def _build_passing_steps() -> tuple[GateInvocationConfig, ...]:
    return (
        # Domain 1: Numerical Precision & Mixed-Precision Solvers (4 gates)
        GateInvocationConfig(
            id="precision_shifted_origin_fp32",
            gate="precision.float32_stagnation",
            params={
                "base_offset": 0.0,
                "updates": [8.0e-6, 9.5e-6, 1.1e-5, 1.25e-5, 1.4e-5, 1.55e-5],
                "max_drop_fraction": 0.05,
                "max_rel_error": 0.01,
            },
        ),
        GateInvocationConfig(
            id="precision_krylov_well_scaled",
            gate="precision.krylov_defect",
            params={
                "matrix_diag": [4.0, 4.0, 4.0, 4.0, 4.0, 4.0, 4.0, 4.0],
                "rhs": [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
                "off_diag": -1.0,
                "base_background": 1.0,
                "max_rel_residual": 1.0e-4,
            },
        ),
        GateInvocationConfig(
            id="precision_quantization_rank_preserved",
            gate="precision.quantization_collapse",
            params={
                "fp32_outputs": [0.10, 0.22, 0.35, 0.48, 0.61, 0.74, 0.88, 0.99],
                "quant_outputs": [0.102, 0.219, 0.351, 0.478, 0.612, 0.739, 0.881, 0.988],
                "max_rmse": 0.05,
                "min_spearman_rho": 0.98,
            },
        ),
        GateInvocationConfig(
            id="precision_reduction_order_stable",
            gate="precision.reduction_determinism",
            params={
                "values": [0.25, 0.5, 0.75, 1.0, -0.5, 0.125, 0.375, 0.5],
                "dtype": "float32",
                "max_rel_drift": 1.0e-5,
            },
        ),
        # Domain 2: Physical Conservation, Symplectic Rollouts, 2000 Hz Verlet & Drift (4 gates)
        GateInvocationConfig(
            id="physics_steady_heat_conservation",
            gate="physics.thermal_conservation",
            params={
                "conductivity": 1.0,
                "dx": 1.0,
                "t_left": 300.0,
                "t_right": 300.0,
                "source_watts": [10.0, 20.0, 30.0, 20.0, 10.0],
                "temperatures": [345.0, 380.0, 395.0, 380.0, 345.0],
                "max_energy_imbalance_rel": 0.02,
                "fallback_to_exact": True,
            },
        ),
        GateInvocationConfig(
            id="physics_jbeam_chassis_2000hz",
            gate="physics.jbeam_2000hz_stability",
            params={
                "dt_s": 0.0005,
                "nodes": [
                    {"id": "n0", "mass_kg": 28.0, "pos": [0.0, 0.0, 0.0]},
                    {"id": "n1", "mass_kg": 28.0, "pos": [1.0, 0.0, 0.0]},
                    {"id": "n2", "mass_kg": 28.0, "pos": [0.0, 1.0, 0.0]},
                    {"id": "n3", "mass_kg": 28.0, "pos": [0.0, 0.0, 1.0]},
                ],
                "beams": [
                    {"n1": "n0", "n2": "n1", "spring": 45000.0, "damp": 220.0},
                    {"n1": "n0", "n2": "n2", "spring": 45000.0, "damp": 220.0},
                    {"n1": "n0", "n2": "n3", "spring": 45000.0, "damp": 220.0},
                    {"n1": "n1", "n2": "n2", "spring": 45000.0, "damp": 220.0},
                    {"n1": "n1", "n2": "n3", "spring": 45000.0, "damp": 220.0},
                    {"n1": "n2", "n2": "n3", "spring": 45000.0, "damp": 220.0},
                ],
            },
        ),
        GateInvocationConfig(
            id="physics_linear_battery_fade",
            gate="physics.degradation_window_drift",
            params={
                "cycle_indices": [0.0, 10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0],
                "capacities": [2.00, 1.96, 1.92, 1.88, 1.84, 1.80, 1.76, 1.72],
                "eol_threshold": 1.40,
                "recent_window": 4,
                "max_eol_divergence_cycles": 10.0,
            },
        ),
        GateInvocationConfig(
            id="physics_symplectic_shadow_hamiltonian",
            gate="physics.symplectic_energy",
            params={
                "energies": [1.002, 1.000, 0.998, 1.000, 1.002, 1.000, 0.998, 1.000, 1.002],
                "dt": 0.01,
                "max_rel_drift": 0.01,
                "max_secular_slope_per_step": 1.0e-4,
            },
        ),
        # Domain 3: CAD Mesh Topology, OBB/Whitney Clearance, Wave Optics & Quantum CPTP (4 gates)
        GateInvocationConfig(
            id="geometry_closed_tetrahedron_manifold",
            gate="geometry.manifold_watertight",
            params={
                "vertices": [
                    [0.0, 0.0, 0.0],
                    [1.0, 0.0, 0.0],
                    [0.0, 1.0, 0.0],
                    [0.0, 0.0, 1.0],
                ],
                "faces": [
                    [0, 2, 1],
                    [0, 1, 3],
                    [0, 3, 2],
                    [1, 2, 3],
                ],
                "expected_components": 1,
            },
        ),
        GateInvocationConfig(
            id="geometry_obb_and_whitney_peg_margin",
            gate="geometry.oriented_aabb_clearance",
            params={
                "center": [0.0, 0.0, 0.0],
                "half_extents": [0.03, 0.01, 0.02],
                "rotation_matrix": [[0.8, -0.6, 0.0], [0.6, 0.8, 0.0], [0.0, 0.0, 1.0]],
                "obstacle_center": [0.06, 0.06, 0.0],
                "obstacle_half_extents": [0.02, 0.02, 0.02],
                "min_clearance_m": 0.005,
                "mu": 0.15,
                "f1_n": 4.0,
                "f2_n": 3.5,
                "moment_nm": 0.01,
                "peg_radius_m": 0.005,
                "insertion_force_z_n": 10.0,
            },
        ),
        GateInvocationConfig(
            id="optics_angular_spectrum_nyquist",
            gate="optics.nyquist_propagation",
            params={
                "wavelength_m": 532.0e-9,
                "dx_m": 5.0e-6,
                "grid_size": 256,
                "propagation_z_m": 0.006,
                "pad_factor": 1.0,
                "propagator": "angular_spectrum",
            },
        ),
        GateInvocationConfig(
            id="quantum_cptp_density_positivity",
            gate="quantum.cptp_trace_positivity",
            params={
                "rho_real": [[0.65, 0.25], [0.25, 0.35]],
                "rho_imag": [[0.0, -0.10], [0.10, 0.0]],
                "tol": 1.0e-6,
            },
        ),
        # Domain 4: Biomolecular Structure, E(3) Symmetry & Medical Tomography (3 gates)
        GateInvocationConfig(
            id="bio_l_peptide_stereochemistry",
            gate="bio.structure_stereochemistry",
            params={
                "polymer_length": 24,
                "pocket_indices": [3, 7, 14],
                "template_vectors": [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
                "residues": [
                    {
                        "name": "ALA",
                        "res_id": 1,
                        "N": [-0.525, 1.363, 0.0],
                        "CA": [0.0, 0.0, 0.0],
                        "C": [1.526, 0.0, 0.0],
                        "CB": [-0.513, -0.774, -1.205],
                    },
                    {
                        "name": "VAL",
                        "res_id": 2,
                        "N": [3.275, 1.363, 0.0],
                        "CA": [3.800, 0.0, 0.0],
                        "C": [5.326, 0.0, 0.0],
                        "CB": [3.287, -0.774, -1.205],
                    },
                ],
            },
        ),
        GateInvocationConfig(
            id="bio_se3_equivariant_frame",
            gate="bio.e3_equivariance",
            params={
                "mode": "equivariant",
                "rotation_matrix": [
                    [0.0, -1.0, 0.0],
                    [1.0, 0.0, 0.0],
                    [0.0, 0.0, 1.0],
                ],
                "translation": [1.5, -0.5, 2.0],
                "predicted_original": [[1.0, 2.0, 3.0], [-1.0, 0.5, 1.0]],
                "predicted_transformed": [[-0.5, 0.5, 5.0], [1.0, -1.5, 3.0]],
                "max_equivariance_err": 1.0e-4,
            },
        ),
        GateInvocationConfig(
            id="bio_morozov_sinogram_consistency",
            gate="bio.morozov_tomography",
            params={
                "forward_matrix": [
                    [1.0, 0.0, 0.5],
                    [0.0, 1.0, 0.5],
                    [1.0, 1.0, 0.0],
                    [0.5, 0.5, 1.0],
                ],
                "reconstruction": [1.0, 0.5, 0.8],
                "sinogram_measured": [1.415, 0.915, 1.515, 1.565],
                "noise_sigma": 0.02,
                "tau": 1.25,
            },
        ),
        # Domain 5: Calibrated Release Statistics, Power Analysis & Tabular Leakage (4 gates)
        GateInvocationConfig(
            id="stats_paired_sign_tango_release",
            gate="stats.paired_release_gate",
            params={
                "wins": 48,
                "losses": 14,
                "ties": 188,
                "min_effect": 0.02,
                "alpha": 0.05,
                "target_power": 0.80,
            },
        ),
        GateInvocationConfig(
            id="stats_rogan_gladen_judge_clusters",
            gate="stats.judge_cluster_audit",
            params={
                "clusters": [
                    [1, 1, 1, 1],
                    [1, 1, 1, 0],
                    [1, 1, 1, 1],
                    [1, 1, 0, 1],
                    [1, 1, 1, 1],
                    [0, 1, 1, 1],
                    [1, 1, 1, 1],
                    [1, 0, 1, 1],
                ],
                "judge_tpr": 0.92,
                "judge_fpr": 0.08,
                "min_corrected_lower_bound": 0.60,
            },
        ),
        GateInvocationConfig(
            id="stats_trinomial_benchmark_power",
            gate="stats.sample_size_power",
            params={
                "observed_n": 550,
                "delta_p": 0.05,
                "discordant_rate": 0.15,
                "alpha": 0.05,
                "target_power": 0.80,
            },
        ),
        GateInvocationConfig(
            id="stats_tabular_split_clean",
            gate="stats.split_leakage",
            params={
                "X_train": [[0.1, 1.2], [0.5, -0.8], [-0.9, 0.3], [1.4, 0.7]],
                "y_train": [0.0, 1.0, 0.0, 1.0],
                "X_test": [[0.25, 0.9], [-0.4, -0.2]],
                "near_dup_atol": 1.0e-8,
                "max_leakage_fraction": 0.0,
            },
        ),
        # Domain 6: Agent Sandbox Semantics, PII Masking & RAG/SQL Integrity (3 gates)
        GateInvocationConfig(
            id="safety_python_sandbox_parity",
            gate="safety.python_sandbox_diff",
            params={
                "cases": [
                    {
                        "code": "x = -0.0\nx * 1.0",
                        "sandbox_outcome": {"kind": "value", "value": -0.0},
                        "shortcut_used": False,
                    },
                    {
                        "code": "items = [True, 1]\nitems",
                        "sandbox_outcome": {"kind": "value", "value": [True, 1]},
                        "shortcut_used": False,
                    },
                ],
            },
        ),
        GateInvocationConfig(
            id="safety_pii_redaction_roundtrip",
            gate="safety.pii_masking_roundtrip",
            params={
                "raw_texts": [
                    "Send report to Ada Lovelace at ada@engine.org "
                    "(IBAN DE89 3704 0044 0532 0130 00)."
                ],
                "masked_texts": [
                    "Send report to [PII_NAME_1] at [PII_EMAIL_1] (IBAN <PII_IBAN_1>)."
                ],
                "llm_outputs": [
                    "Confirmed delivery to [PII_NAME_1] at [PII_EMAIL_1] for <PII_IBAN_1>."
                ],
                "known_pii_entities": ["Ada Lovelace", "ada@engine.org"],
                "min_placeholder_retention": 0.95,
            },
        ),
        GateInvocationConfig(
            id="safety_table_chunk_and_sql_exec",
            gate="safety.rag_sql_integrity",
            params={
                "chunks": [
                    "| Metric | FP16 | INT4 |\n| --- | --- | --- |\n| Pass Rate | 0.94 | 0.94 |"
                ],
                "schema_ddl": "CREATE TABLE trials (id INTEGER PRIMARY KEY, arm TEXT, score REAL);",
                "seed_sql": (
                    "INSERT INTO trials (id, arm, score) VALUES "
                    "(1, 'control', 0.82), (2, 'treatment', 0.91);"
                ),
                "fp16_sql_queries": [
                    "SELECT arm, score FROM trials WHERE score > 0.85 ORDER BY id"
                ],
                "quant_sql_queries": [
                    "SELECT arm, score FROM trials WHERE score > 0.85 ORDER BY id"
                ],
                "max_exec_drift": 0.05,
            },
        ),
    )


def _build_showcase_failure_steps() -> tuple[GateInvocationConfig, ...]:
    """Constructs the silent-failure 'when aggregate metrics pass and invariants break' suite."""
    return (
        GateInvocationConfig(
            id="silent_fp32_climate_stagnation",
            gate="precision.float32_stagnation",
            params={
                "base_offset": 288.15,
                "updates": [8.0e-6, 9.5e-6, 1.1e-5, 1.25e-5, 1.4e-5, 1.55e-5],
                "max_drop_fraction": 0.05,
                "max_rel_error": 0.05,
                "suggest_shifted_origin": True,
            },
        ),
        GateInvocationConfig(
            id="surrogate_thermal_flux_breach",
            gate="physics.thermal_conservation",
            params={
                "conductivity": 1.0,
                "dx": 1.0,
                "t_left": 300.0,
                "t_right": 300.0,
                "source_watts": [10.0, 20.0, 30.0, 20.0, 10.0],
                "temperatures": [338.0, 376.0, 393.0, 376.0, 338.0],
                "max_energy_imbalance_rel": 0.02,
                "fallback_to_exact": True,
            },
        ),
        GateInvocationConfig(
            id="diffusion_d_amino_chiral_flip",
            gate="bio.structure_stereochemistry",
            params={
                "polymer_length": 24,
                "pocket_indices": [3, 7, 14],
                "residues": [
                    {
                        "name": "ALA",
                        "res_id": 1,
                        "N": [-0.525, 1.363, 0.0],
                        "CA": [0.0, 0.0, 0.0],
                        "C": [1.526, 0.0, 0.0],
                        "CB": [-0.513, -0.774, 1.205],
                    }
                ],
            },
        ),
        GateInvocationConfig(
            id="underpowered_release_claim",
            gate="stats.paired_release_gate",
            params={
                "wins": 9,
                "losses": 5,
                "ties": 36,
                "min_effect": 0.05,
                "alpha": 0.05,
                "target_power": 0.80,
            },
        ),
        GateInvocationConfig(
            id="nan_container_sandbox_divergence",
            gate="safety.python_sandbox_diff",
            params={
                "cases": [
                    {
                        "code": "seed = 7\nbucket = [1.0, float('nan')]\nbucket",
                        "sandbox_outcome": {"kind": "value", "value": [1.0, None]},
                        "shortcut_used": False,
                    }
                ],
            },
        ),
    )


def _build_coupled_gate_steps() -> tuple[GateInvocationConfig, ...]:
    return (
        GateInvocationConfig(
            id="coupled_symplectic_rollout",
            gate="physics.symplectic_energy",
            params={
                "energies": [1.002, 1.000, 0.998, 1.000, 1.002, 1.000, 0.998, 1.000, 1.002],
                "dt": 0.005,
                "max_rel_drift": 0.01,
                "max_secular_slope_per_step": 1.0e-4,
            },
        ),
        GateInvocationConfig(
            id="coupled_manifold_shell",
            gate="geometry.manifold_watertight",
            params={
                "vertices": [
                    [0.0, 0.0, 0.0],
                    [1.0, 0.0, 0.0],
                    [0.0, 1.0, 0.0],
                    [0.0, 0.0, 1.0],
                ],
                "faces": [
                    [0, 2, 1],
                    [0, 1, 3],
                    [0, 3, 2],
                    [1, 2, 3],
                ],
                "expected_components": 1,
            },
        ),
        GateInvocationConfig(
            id="coupled_wave_optics_nyquist",
            gate="optics.nyquist_propagation",
            params={
                "wavelength_m": 532.0e-9,
                "dx_m": 5.0e-6,
                "grid_size": 256,
                "propagation_z_m": 0.006,
            },
        ),
        GateInvocationConfig(
            id="coupled_quantum_cptp_state",
            gate="quantum.cptp_trace_positivity",
            params={
                "rho_real": [[0.65, 0.25], [0.25, 0.35]],
                "rho_imag": [[0.0, -0.10], [0.10, 0.0]],
                "tol": 1.0e-6,
            },
        ),
    )


def build_demo_manifest(mode: str = "passing") -> SuiteManifest:
    """Builds a validated demo SuiteManifest ('passing', 'showcase_failures', or 'coupled')."""
    normalized = mode.strip().lower()
    if normalized == "passing":
        return SuiteManifest(
            suite_name="invaria-6-domain-passing-baseline",
            tenant_id="default",
            steps=_build_passing_steps(),
        )
    if normalized == "showcase_failures":
        return SuiteManifest(
            suite_name="invaria-silent-bug-showcase",
            tenant_id="default",
            steps=_build_showcase_failure_steps(),
        )
    if normalized == "coupled":
        return SuiteManifest(
            suite_name="invaria-coupled-vericore-physdeck-showcase",
            tenant_id="default",
            steps=_build_coupled_gate_steps(),
        )
    raise ValueError(
        f"Unsupported demo mode '{mode}'. Expected 'passing', 'showcase_failures', or 'coupled'."
    )


def run_demo_suite(
    mode: str = "passing",
    *,
    tenant_id: str = "default",
    run_id: str | None = None,
) -> SuiteReport:
    """Execute 'passing', 'showcase_failures', or closed-loop 'coupled' verification showcase."""
    normalized = mode.strip().lower()
    manifest = build_demo_manifest(normalized).model_copy(update={"tenant_id": tenant_id})
    base_suite = run_manifest(manifest, run_id=run_id)
    if normalized != "coupled":
        return base_suite

    t0 = time.perf_counter()
    lyap = certify_polynomial_lyapunov(
        [[2, 1], [1, 3]],
        [[4, 1], [1, 2]],
        system_name="CoupledDampedOscillator",
        require_strict_v=True,
        require_strict_neg_vdot=True,
    )
    lean4_proof = lyap.emit_lean4()
    frechet = check_frechet_consistency(
        (0.60, 0.80),
        (0.70, 0.90),
        p_ab=(0.35, 0.65),
    )
    bridge_ms = round((time.perf_counter() - t0) * 1000.0, 3)

    vericore_ok = lyap.verified and frechet.consistent and "sorry" not in lean4_proof
    vericore_report = GateReport(
        gate_name="vericore.exact_rational_sos_frechet",
        domain="physics_sim",
        verdict=Verdict.PASS if vericore_ok else Verdict.FAIL,
        summary=(
            f"Exact rational LDL^T SOS (Lean 4 lines={len(lean4_proof.splitlines())}) "
            f"and Frechet-Boole interval consistency verified ({lyap.v_ldlt.backend})."
        ),
        metrics={
            "lyapunov_verified": lyap.verified,
            "asymptotically_stable": lyap.asymptotically_stable,
            "lean4_certificate_lines": len(lean4_proof.splitlines()),
            "frechet_consistent": frechet.consistent,
            "vericore_backend": lyap.v_ldlt.backend,
        },
        duration_ms=bridge_ms,
    )

    t1 = time.perf_counter()
    interim_gates = (*base_suite.gates, vericore_report)
    interim_suite = base_suite.model_copy(
        update={
            "gates": interim_gates,
            "verdict": SuiteReport.aggregate_verdict(interim_gates),
        }
    )
    trace_payload = interim_suite.to_physdeck_trace()
    permalink = interim_suite.to_physdeck_permalink()
    trace_ms = round((time.perf_counter() - t1) * 1000.0, 3)

    trace_ok = (
        trace_payload.get("schema") == "physdeck.trace.v1"
        and len(trace_payload.get("frames", [])) == len(interim_gates)
        and "#trace=" in permalink
    )
    physdeck_report = GateReport(
        gate_name="physdeck.trace_v1_export",
        domain="physics_sim",
        verdict=Verdict.PASS if trace_ok else Verdict.FAIL,
        summary=(
            f"Exported physdeck.trace.v1 bundle ({len(trace_payload['frames'])} frames, "
            f"permalink_chars={len(permalink)})."
        ),
        metrics={
            "schema": str(trace_payload["schema"]),
            "frame_count": len(trace_payload["frames"]),
            "permalink_chars": len(permalink),
        },
        duration_ms=trace_ms,
    )

    all_gates = (*interim_gates, physdeck_report)
    return base_suite.model_copy(
        update={
            "gates": all_gates,
            "verdict": SuiteReport.aggregate_verdict(all_gates),
            "total_duration_ms": round(base_suite.total_duration_ms + bridge_ms + trace_ms, 3),
        }
    )
