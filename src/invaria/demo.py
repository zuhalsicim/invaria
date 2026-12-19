"""Built-in 5-domain passing and silent-failure demonstration manifests for Invaria."""

from __future__ import annotations

from invaria.core.config import GateInvocationConfig, SuiteManifest


def _build_passing_steps() -> tuple[GateInvocationConfig, ...]:
    return (
        # Domain 1: Numerical Precision & Mixed-Precision Solvers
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
        # Domain 2: Physical Conservation, 2000 Hz Verlet Stability & Degradation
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
        # Domain 3: Biomolecular Structure, E(3) Symmetry & Medical Tomography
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
                        "N": [0.0, 1.3746, 0.4860],
                        "CA": [0.0, 0.0, 0.0],
                        "C": [-1.2452, -0.7189, 0.5083],
                        "CB": [1.2419, -0.7170, 0.5070],
                    },
                    {
                        "name": "VAL",
                        "res_id": 2,
                        "N": [3.8000, 1.3746, 0.4860],
                        "CA": [3.8000, 0.0, 0.0],
                        "C": [2.5548, -0.7189, 0.5083],
                        "CB": [5.0419, -0.7170, 0.5070],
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
        # Domain 4: Calibrated Release Statistics & Power Analysis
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
        # Domain 5: Agent Sandbox Semantics, PII Masking & RAG/SQL Integrity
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
    """Constructs the 5-domain 'when aggregate metrics pass and invariants break' audit suite."""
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
                        "N": [0.0, 1.3746, 0.4860],
                        "CA": [0.0, 0.0, 0.0],
                        "C": [-1.2452, -0.7189, 0.5083],
                        "CB": [-1.2419, 0.7170, -0.5070],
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


def build_demo_manifest(mode: str = "passing") -> SuiteManifest:
    """Builds a validated 5-domain demo SuiteManifest ('passing' or 'showcase_failures')."""
    normalized = mode.strip().lower()
    if normalized == "passing":
        return SuiteManifest(
            suite_name="invaria-5-domain-passing-baseline",
            tenant_id="default",
            steps=_build_passing_steps(),
        )
    if normalized == "showcase_failures":
        return SuiteManifest(
            suite_name="invaria-silent-bug-showcase",
            tenant_id="default",
            steps=_build_showcase_failure_steps(),
        )
    raise ValueError(f"Unsupported demo mode '{mode}'. Expected 'passing' or 'showcase_failures'.")
