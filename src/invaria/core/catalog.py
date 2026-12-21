"""Plain-English verification gate catalog, parameter guide, and snippet generators."""

from __future__ import annotations

import copy
import difflib
import json
import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from invaria.core.registry import GateSpec

DOMAIN_LABELS: dict[str, str] = {
    "precision": "Precision",
    "physics_sim": "Physics & Simulation",
    "geometry_quantum": "Geometry, Optics & Quantum",
    "bio_imaging": "Biomolecular Geometry",
    "stats_eval": "Statistical Power",
    "agent_data_safety": "Sandbox & SQL Parity",
}

DOMAIN_ORDER: tuple[str, ...] = (
    "precision",
    "physics_sim",
    "geometry_quantum",
    "bio_imaging",
    "stats_eval",
    "agent_data_safety",
)

MINIMAL_PRESET_GATES: tuple[str, ...] = (
    "precision.float32_stagnation",
    "physics.thermal_conservation",
    "geometry.manifold_watertight",
    "bio.structure_stereochemistry",
    "stats.paired_release_gate",
    "safety.python_sandbox_diff",
)


@dataclass(frozen=True)
class GateCatalogEntry:
    """Plain-English metadata, parameter documentation, and runnable fixtures for a gate."""

    gate_name: str
    domain: str
    domain_label: str
    plain_title: str
    plain_why: str
    key_params: tuple[tuple[str, str, str], ...]
    passing_example: dict[str, Any]
    failing_example: dict[str, Any]


GATE_CATALOG: dict[str, GateCatalogEntry] = {
    "precision.float32_stagnation": GateCatalogEntry(
        gate_name="precision.float32_stagnation",
        domain="precision",
        domain_label="Precision",
        plain_title="Float32 Baseline Update Stagnation",
        plain_why=(
            "Adding small per-step increments directly onto a large float32 baseline "
            "(such as micro-kelvin warming on 288.15 K) silently rounds each step back to the "
            "unchanged baseline once updates fall below half an ULP. Short unit tests with "
            "larger steps pass while long simulations freeze in place."
        ),
        key_params=(
            (
                "base_offset",
                "float = 288.15",
                "Baseline state magnitude where increments are accumulated.",
            ),
            (
                "updates",
                "list[float] (64 micro-steps)",
                "Sequence of per-step increments added to the state accumulator.",
            ),
            (
                "max_drop_fraction",
                "float = 0.05",
                "Maximum allowed fraction of non-zero updates lost to float32 rounding.",
            ),
            (
                "max_rel_error",
                "float = 0.05",
                "Maximum allowed relative accumulation drift versus float64.",
            ),
            (
                "suggest_shifted_origin",
                "bool = True",
                "Compare direct float32 accumulation against shifted-origin delta storage.",
            ),
        ),
        passing_example={
            "base_offset": 0.0,
            "updates": [8.0e-6, 9.5e-6, 1.1e-5, 1.25e-5],
            "max_drop_fraction": 0.05,
            "max_rel_error": 0.01,
        },
        failing_example={
            "base_offset": 288.15,
            "updates": [8.0e-6, 8.0e-6, 8.0e-6, 8.0e-6],
            "max_drop_fraction": 0.05,
            "max_rel_error": 0.05,
        },
    ),
    "precision.krylov_defect": GateCatalogEntry(
        gate_name="precision.krylov_defect",
        domain="precision",
        domain_label="Precision",
        plain_title="Float32 Krylov Residual Stagnation",
        plain_why=(
            "A pure float32 Conjugate Gradient solver initialized on a large background field "
            "reports internal convergence while its true float64 residual ||b - Ax||_2 / ||b||_2 "
            "stalls orders of magnitude higher. Checking only the solver return code misses the "
            "stalled true residual that one mixed-precision defect-correction step recovers."
        ),
        key_params=(
            (
                "matrix_diag",
                "list[float] ([4.0] * 24)",
                "Main diagonal of the symmetric positive-definite tridiagonal matrix.",
            ),
            (
                "rhs",
                "list[float] ([1.0] * 24)",
                "Right-hand side target vector b.",
            ),
            (
                "off_diag",
                "float = -1.0",
                "Sub-diagonal and super-diagonal coupling value.",
            ),
            (
                "base_background",
                "float = 1000.0",
                "Initial guess magnitude x0 where float32 cancellation occurs.",
            ),
            (
                "max_rel_residual",
                "float = 1e-5",
                "Maximum allowed true float64 relative residual.",
            ),
        ),
        passing_example={
            "matrix_diag": [4.0, 4.0, 4.0, 4.0, 4.0, 4.0, 4.0, 4.0],
            "rhs": [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
            "off_diag": -1.0,
            "base_background": 0.0,
            "max_rel_residual": 1.0e-5,
        },
        failing_example={
            "matrix_diag": [4.0, 4.0, 4.0, 4.0, 4.0, 4.0, 4.0, 4.0],
            "rhs": [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
            "off_diag": -1.0,
            "base_background": 5000.0,
            "max_rel_residual": 1.0e-5,
        },
    ),
    "precision.quantization_collapse": GateCatalogEntry(
        gate_name="precision.quantization_collapse",
        domain="precision",
        domain_label="Precision",
        plain_title="Silent Quantization Ranking & Contact Collapse",
        plain_why=(
            "Low-bit quantization can flatten nearby outputs into staircase buckets, invert "
            "candidate rankings, or drop long-range contact predictions while keeping aggregate "
            "RMSE comfortably below threshold. Top-line RMSE checks pass even when downstream "
            "ranking selects the wrong physical design."
        ),
        key_params=(
            (
                "fp32_outputs",
                "list[float]",
                "Reference full-precision scalar predictions.",
            ),
            (
                "quant_outputs",
                "list[float]",
                "Quantized scalar predictions evaluated on the same inputs.",
            ),
            (
                "max_rmse",
                "float = 0.15",
                "Maximum allowed aggregate root-mean-square error.",
            ),
            (
                "min_spearman_rho",
                "float = 0.90",
                "Minimum required tie-adjusted Spearman rank correlation.",
            ),
            (
                "max_contact_f1_drop",
                "float = 0.10",
                "Maximum allowed F1 drop when optional binary contact maps are supplied.",
            ),
        ),
        passing_example={
            "fp32_outputs": [0.10, 0.22, 0.35, 0.48, 0.61, 0.74],
            "quant_outputs": [0.102, 0.219, 0.351, 0.478, 0.612, 0.739],
            "max_rmse": 0.05,
            "min_spearman_rho": 0.98,
        },
        failing_example={
            "fp32_outputs": [1.00, 1.01, 1.02, 1.03, 1.04, 1.05, 1.06, 1.07],
            "quant_outputs": [1.04, 1.04, 1.03, 1.03, 1.03, 1.02, 1.02, 1.02],
            "max_rmse": 0.15,
            "min_spearman_rho": 0.90,
        },
    ),
    "physics.thermal_conservation": GateCatalogEntry(
        gate_name="physics.thermal_conservation",
        domain="physics_sim",
        domain_label="Physics & Simulation",
        plain_title="Steady-State Thermal Energy Conservation",
        plain_why=(
            "Neural and quantized thermal surrogates often post low interior temperature MAE "
            "while mispredicting wall gradients, creating or destroying net heat flux. Pointwise "
            "accuracy metrics miss conservation breaches unless boundary flux and cell PDE "
            "residuals are audited directly against heat sources."
        ),
        key_params=(
            (
                "temperatures",
                "list[float]",
                "Predicted steady-state cell-center temperatures.",
            ),
            (
                "source_watts",
                "list[float]",
                "Internal heat generation per cell.",
            ),
            (
                "conductivity",
                "float = 1.0",
                "Thermal conductivity k > 0.",
            ),
            (
                "dx",
                "float = 1.0",
                "Finite-volume cell spacing dx > 0.",
            ),
            (
                "t_left / t_right",
                "float = 300.0",
                "Dirichlet boundary temperatures at left and right domain walls.",
            ),
            (
                "max_energy_imbalance_rel",
                "float = 0.02",
                "Maximum allowed relative global energy imbalance and cell residual.",
            ),
            (
                "fallback_to_exact",
                "bool = True",
                "Route conservation breaches to the exact tridiagonal solver (HOLD verdict).",
            ),
        ),
        passing_example={
            "conductivity": 1.0,
            "dx": 1.0,
            "t_left": 300.0,
            "t_right": 300.0,
            "source_watts": [10.0, 20.0, 30.0, 20.0, 10.0],
            "temperatures": [345.0, 380.0, 395.0, 380.0, 345.0],
            "max_energy_imbalance_rel": 0.02,
            "fallback_to_exact": True,
        },
        failing_example={
            "conductivity": 1.0,
            "dx": 1.0,
            "t_left": 300.0,
            "t_right": 300.0,
            "source_watts": [10.0, 20.0, 30.0, 20.0, 10.0],
            "temperatures": [338.0, 376.0, 393.0, 376.0, 338.0],
            "max_energy_imbalance_rel": 0.02,
            "fallback_to_exact": False,
        },
    ),
    "physics.jbeam_2000hz_stability": GateCatalogEntry(
        gate_name="physics.jbeam_2000hz_stability",
        domain="physics_sim",
        domain_label="Physics & Simulation",
        plain_title="2000 Hz Explicit Verlet & Gershgorin Graph Stability",
        plain_why=(
            "In 2000 Hz explicit soft-body physics, every individual beam can satisfy a pairwise "
            "spring-mass limit while a light hub connected to multiple stiff spokes exceeds the "
            "coupled nodal Gershgorin bound and blows up at runtime. Pairwise tests also miss "
            "high-frequency (>35 Hz) force-feedback wheel rattle."
        ),
        key_params=(
            (
                "dt_s",
                "float = 0.0005",
                "Explicit physics timestep in seconds (0.0005 s corresponds to 2000 Hz).",
            ),
            (
                "nodes",
                "list[dict]",
                "Mass nodes containing id, mass_kg, and 3D pos coordinates.",
            ),
            (
                "beams",
                "list[dict]",
                "Spring-damper edges with n1, n2, spring (N/m), and damp (N*s/m).",
            ),
            (
                "ffb_torque_nm",
                "list[float] | None",
                "Optional steering torque trace checked for saturation and >35 Hz rattle.",
            ),
        ),
        passing_example={
            "dt_s": 0.0005,
            "nodes": [
                {"id": "n0", "mass_kg": 28.0, "pos": [0.0, 0.0, 0.0]},
                {"id": "n1", "mass_kg": 28.0, "pos": [1.0, 0.0, 0.0]},
                {"id": "n2", "mass_kg": 28.0, "pos": [0.0, 1.0, 0.0]},
            ],
            "beams": [
                {"n1": "n0", "n2": "n1", "spring": 45000.0, "damp": 220.0},
                {"n1": "n1", "n2": "n2", "spring": 45000.0, "damp": 220.0},
                {"n1": "n0", "n2": "n2", "spring": 45000.0, "damp": 220.0},
            ],
        },
        failing_example={
            "dt_s": 0.0005,
            "nodes": [
                {"id": "hub", "mass_kg": 1.0, "pos": [0.0, 0.0, 0.0]},
                {"id": "rim_0", "mass_kg": 100.0, "pos": [1.0, 0.0, 0.0]},
                {"id": "rim_1", "mass_kg": 100.0, "pos": [0.0, 1.0, 0.0]},
                {"id": "rim_2", "mass_kg": 100.0, "pos": [-1.0, 0.0, 0.0]},
                {"id": "rim_3", "mass_kg": 100.0, "pos": [0.0, -1.0, 0.0]},
            ],
            "beams": [
                {"n1": "hub", "n2": "rim_0", "spring": 2400000.0, "damp": 0.0},
                {"n1": "hub", "n2": "rim_1", "spring": 2400000.0, "damp": 0.0},
                {"n1": "hub", "n2": "rim_2", "spring": 2400000.0, "damp": 0.0},
                {"n1": "hub", "n2": "rim_3", "spring": 2400000.0, "damp": 0.0},
            ],
        },
    ),
    "physics.degradation_window_drift": GateCatalogEntry(
        gate_name="physics.degradation_window_drift",
        domain="physics_sim",
        domain_label="Physics & Simulation",
        plain_title="Knee-Point Degradation Window Drift",
        plain_why=(
            "Batteries and hardware components often fade gently for many cycles before entering "
            "a steep knee-point drop. A whole-history linear trend averages away the recent "
            "acceleration and overestimates remaining useful life despite low historical fit error."
        ),
        key_params=(
            (
                "cycle_indices",
                "list[float]",
                "Monotonic cycle numbers or operating hours.",
            ),
            (
                "capacities",
                "list[float]",
                "Measured capacity or health series matching cycle_indices.",
            ),
            (
                "eol_threshold",
                "float = 1.4",
                "End-of-life capacity threshold.",
            ),
            (
                "recent_window",
                "int = 15",
                "Trailing observation count used to fit recent degradation slope.",
            ),
            (
                "max_eol_divergence_cycles",
                "float = 25.0",
                "Maximum allowed gap between full-history and recent-window EoL forecasts.",
            ),
        ),
        passing_example={
            "cycle_indices": [0.0, 10.0, 20.0, 30.0, 40.0, 50.0, 60.0],
            "capacities": [2.00, 1.96, 1.92, 1.88, 1.84, 1.80, 1.76],
            "eol_threshold": 1.40,
            "recent_window": 4,
            "max_eol_divergence_cycles": 10.0,
        },
        failing_example={
            "cycle_indices": [0.0, 20.0, 40.0, 60.0, 80.0, 90.0, 100.0],
            "capacities": [2.00, 1.95, 1.90, 1.85, 1.80, 1.65, 1.50],
            "eol_threshold": 1.40,
            "recent_window": 3,
            "max_eol_divergence_cycles": 15.0,
        },
    ),
    "bio.structure_stereochemistry": GateCatalogEntry(
        gate_name="bio.structure_stereochemistry",
        domain="bio_imaging",
        domain_label="Biomolecular Geometry",
        plain_title="Biomolecular Stereochemistry, Pocket Bounds & Seed Stability",
        plain_why=(
            "Generative protein models and preprocessing pipelines can emit mirror-image "
            "D-amino acids, distorted backbone bonds, 0-based pocket indices, or batch-dependent "
            "coordinates while distance-based RMSD still looks reasonable. Distance matrices "
            "alone are blind to chiral reflection."
        ),
        key_params=(
            (
                "polymer_length",
                "int = 20",
                "Total polymer residue count enforcing 1-based pocket bounds [1, L].",
            ),
            (
                "pocket_indices",
                "list[int]",
                "1-based binding-pocket residue indices.",
            ),
            (
                "residues",
                "list[dict]",
                "Residue N, CA, C, and CB atom coordinates in Angstroms.",
            ),
            (
                "template_vectors",
                "list[list[float]] | None",
                "Optional 3D orientation vectors audited for unit L2 norm.",
            ),
            (
                "solo_coords / batch_coords",
                "list[list[float]] | None",
                "Optional (N, 3) coordinate runs checked for Kabsch-aligned seed drift.",
            ),
        ),
        passing_example={
            "polymer_length": 24,
            "pocket_indices": [3, 7, 14],
            "residues": [
                {
                    "name": "ALA",
                    "res_id": 1,
                    "N": [-0.525, 1.363, 0.0],
                    "CA": [0.0, 0.0, 0.0],
                    "C": [1.526, 0.0, 0.0],
                    "CB": [-0.513, -0.774, -1.205],
                }
            ],
        },
        failing_example={
            "polymer_length": 24,
            "pocket_indices": [0, 7, 14],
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
    "bio.e3_equivariance": GateCatalogEntry(
        gate_name="bio.e3_equivariance",
        domain="bio_imaging",
        domain_label="Biomolecular Geometry",
        plain_title="Proper SO(3) & SE(3) Symmetry Consistency",
        plain_why=(
            "3D molecular and medical-imaging networks easily pick up axis-aligned shortcuts "
            "from non-equivariant normalization or improper reflection frames (det(R) = -1). "
            "Testing only unrotated validation benchmarks hides physical predictions that drift "
            "when the input structure rotates in 3D space."
        ),
        key_params=(
            (
                "mode",
                "str = 'equivariant'",
                "Symmetry contract: 'equivariant' for 3D vectors or 'invariant' for scalars.",
            ),
            (
                "rotation_matrix",
                "list[list[float]]",
                "3x3 rotation matrix checked for orthogonality and det(R) = +1.",
            ),
            (
                "translation",
                "list[float] = [0.0, 0.0, 0.0]",
                "3D translation vector applied to coordinates.",
            ),
            (
                "predicted_original",
                "list[list[float]]",
                "Model predictions on original unrotated coordinates.",
            ),
            (
                "predicted_transformed",
                "list[list[float]]",
                "Model predictions on rotated and translated coordinates.",
            ),
            (
                "max_equivariance_err",
                "float = 1e-4",
                "Maximum allowed symmetry discrepancy norm.",
            ),
        ),
        passing_example={
            "mode": "equivariant",
            "rotation_matrix": [[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]],
            "translation": [1.5, -0.5, 2.0],
            "predicted_original": [[1.0, 2.0, 3.0], [-1.0, 0.5, 1.0]],
            "predicted_transformed": [[-0.5, 0.5, 5.0], [1.0, -1.5, 3.0]],
            "max_equivariance_err": 1.0e-4,
        },
        failing_example={
            "mode": "equivariant",
            "rotation_matrix": [[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]],
            "translation": [1.5, -0.5, 2.0],
            "predicted_original": [[1.0, 2.0, 3.0], [-1.0, 0.5, 1.0]],
            "predicted_transformed": [[1.0, 2.0, 3.0], [-1.0, 0.5, 1.0]],
            "max_equivariance_err": 1.0e-4,
        },
    ),
    "bio.morozov_tomography": GateCatalogEntry(
        gate_name="bio.morozov_tomography",
        domain="bio_imaging",
        domain_label="Biomolecular Geometry",
        plain_title="Morozov Discrepancy Principle for Inverse Reconstruction",
        plain_why=(
            "Learned tomographic and optical reconstructions can score well on perceptual "
            "sharpness while hallucinating structures that disagree with measured sensor rays, "
            "or while overfitting detector noise below the physical noise floor. Comparing "
            "||A x_hat - y||_2 against sqrt(m) * sigma catches both failures."
        ),
        key_params=(
            (
                "forward_matrix",
                "list[list[float]]",
                "Forward projection matrix A mapping voxels to sensor rays.",
            ),
            (
                "reconstruction",
                "list[float]",
                "Reconstructed voxel vector x_hat.",
            ),
            (
                "sinogram_measured",
                "list[float]",
                "Measured noisy ray vector y.",
            ),
            (
                "noise_sigma",
                "float = 0.02",
                "Per-ray measurement noise standard deviation.",
            ),
            (
                "tau",
                "float = 1.25",
                "Upper Morozov discrepancy ratio bound before flagging underfit or hallucination.",
            ),
        ),
        passing_example={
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
        failing_example={
            "forward_matrix": [
                [1.0, 0.0, 0.5],
                [0.0, 1.0, 0.5],
                [1.0, 1.0, 0.0],
                [0.5, 0.5, 1.0],
            ],
            "reconstruction": [1.0, 0.5, 0.8],
            "sinogram_measured": [1.95, 1.35, 2.05, 2.10],
            "noise_sigma": 0.02,
            "tau": 1.25,
        },
    ),
    "stats.paired_release_gate": GateCatalogEntry(
        gate_name="stats.paired_release_gate",
        domain="stats_eval",
        domain_label="Statistical Power",
        plain_title="Exact Sign-Test & Tango Paired Score Release Gate",
        plain_why=(
            "Promoting a model or solver because its average score nudged up on a small test set "
            "frequently ships random noise or masks paired regressions. Unpaired averages ignore "
            "shared item difficulty, Tango score confidence intervals, and statistical power."
        ),
        key_params=(
            (
                "wins",
                "int = 42",
                "Paired items where candidate outperformed baseline.",
            ),
            (
                "losses",
                "int = 12",
                "Paired items where candidate lost to baseline.",
            ),
            (
                "ties",
                "int = 146",
                "Paired items with identical outcomes.",
            ),
            (
                "min_effect",
                "float = 0.02",
                "Minimum practical net paired gain (wins - losses) / total.",
            ),
            (
                "alpha",
                "float = 0.05",
                "Two-sided Type I significance level.",
            ),
            (
                "target_power",
                "float = 0.80",
                "Required statistical power to separate HOLD from INSUFFICIENT_POWER.",
            ),
        ),
        passing_example={
            "wins": 48,
            "losses": 14,
            "ties": 188,
            "min_effect": 0.02,
            "alpha": 0.05,
            "target_power": 0.80,
        },
        failing_example={
            "wins": 6,
            "losses": 28,
            "ties": 166,
            "min_effect": 0.02,
            "alpha": 0.05,
            "target_power": 0.80,
        },
    ),
    "stats.judge_cluster_audit": GateCatalogEntry(
        gate_name="stats.judge_cluster_audit",
        domain="stats_eval",
        domain_label="Statistical Power",
        plain_title="Rogan-Gladen & Cluster-Robust Judge Calibration",
        plain_why=(
            "Automated evaluators make false-positive and false-negative grading errors, and "
            "multiple rubric items on the same prompt are strongly correlated. Naive i.i.d. "
            "averages ignore judge error rates and design-effect variance inflation, producing "
            "overconfident pass rates."
        ),
        key_params=(
            (
                "clusters",
                "list[list[int]]",
                "Binary 0/1 judge scores grouped by prompt or document cluster.",
            ),
            (
                "judge_tpr",
                "float = 0.90",
                "Judge true positive rate measured on gold labels.",
            ),
            (
                "judge_fpr",
                "float = 0.10",
                "Judge false positive rate measured on gold labels.",
            ),
            (
                "min_corrected_lower_bound",
                "float = 0.50",
                "Minimum required 95% cluster-robust Rogan-Gladen lower confidence bound.",
            ),
        ),
        passing_example={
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
        failing_example={
            "clusters": [
                [0, 0, 1, 0],
                [0, 0, 0, 0],
                [1, 0, 0, 0],
                [0, 1, 0, 0],
                [0, 0, 0, 1],
                [0, 0, 0, 0],
            ],
            "judge_tpr": 0.90,
            "judge_fpr": 0.10,
            "min_corrected_lower_bound": 0.50,
        },
    ),
    "stats.sample_size_power": GateCatalogEntry(
        gate_name="stats.sample_size_power",
        domain="stats_eval",
        domain_label="Statistical Power",
        plain_title="Trinomial Paired Benchmark Power & Sample-Size Solver",
        plain_why=(
            "A 120-item benchmark cannot reliably detect a 3% accuracy regression when 15% of "
            "question pairs disagree, yet small suites are routinely treated as proof of "
            "non-regression. Solving exact trinomial power blocks underpowered release claims."
        ),
        key_params=(
            (
                "observed_n",
                "int = 200",
                "Current number of paired benchmark items.",
            ),
            (
                "delta_p",
                "float = 0.03",
                "Minimum accuracy difference the benchmark must detect.",
            ),
            (
                "discordant_rate",
                "float = 0.15",
                "Expected fraction of items where baseline and candidate disagree.",
            ),
            (
                "alpha",
                "float = 0.05",
                "Two-sided significance threshold.",
            ),
            (
                "target_power",
                "float = 0.80",
                "Required detection probability (1 - beta).",
            ),
        ),
        passing_example={
            "observed_n": 550,
            "delta_p": 0.05,
            "discordant_rate": 0.15,
            "alpha": 0.05,
            "target_power": 0.80,
        },
        failing_example={
            "observed_n": 120,
            "delta_p": 0.03,
            "discordant_rate": 0.15,
            "alpha": 0.05,
            "target_power": 0.80,
        },
    ),
    "safety.python_sandbox_diff": GateCatalogEntry(
        gate_name="safety.python_sandbox_diff",
        domain="agent_data_safety",
        domain_label="Sandbox & SQL Parity",
        plain_title="Restricted Python Sandbox Differential Semantics",
        plain_why=(
            "Agent execution sandboxes and JSON bridges frequently normalize -0.0 to +0.0, turn "
            "NaN inside containers into None, conflate bool with int, or fail to block dunder "
            "and environment shortcuts. Happy-path integer tests miss these edge divergences."
        ),
        key_params=(
            (
                "cases",
                "list[dict]",
                "Execution cases ({code, sandbox_outcome, shortcut_used}) audited against CPython.",
            ),
        ),
        passing_example={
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
        failing_example={
            "cases": [
                {
                    "code": "prefix = 10\nsign = -1.0\nzero = 0.0\nsign * zero",
                    "sandbox_outcome": {"kind": "value", "value": 0.0},
                    "shortcut_used": False,
                }
            ],
        },
    ),
    "safety.pii_masking_roundtrip": GateCatalogEntry(
        gate_name="safety.pii_masking_roundtrip",
        domain="agent_data_safety",
        domain_label="Sandbox & SQL Parity",
        plain_title="Zero-Leak PII Masking & Placeholder Roundtrip",
        plain_why=(
            "Privacy pipelines fail at both ends: incomplete redaction leaks raw names, emails, "
            "IBANs, or phone numbers into prompts, while language models drop or alter "
            "[PII_NAME_1] placeholders so downstream re-hydration silently corrupts records."
        ),
        key_params=(
            (
                "raw_texts",
                "list[str]",
                "Original unmasked source documents.",
            ),
            (
                "masked_texts",
                "list[str]",
                "Redacted prompts checked for zero entity or regex PII leakage.",
            ),
            (
                "llm_outputs",
                "list[str]",
                "Model outputs checked for exact [PII_*] and <PII_*> placeholder retention.",
            ),
            (
                "known_pii_entities",
                "list[str]",
                "Sensitive literal strings forbidden from appearing in masked_texts.",
            ),
            (
                "min_placeholder_retention",
                "float = 0.95",
                "Minimum required fraction of placeholders preserved in llm_outputs.",
            ),
        ),
        passing_example={
            "raw_texts": [
                "Send report to Ada Lovelace at ada@engine.org (IBAN DE89 3704 0044 0532 0130 00)."
            ],
            "masked_texts": ["Send report to [PII_NAME_1] at [PII_EMAIL_1] (IBAN <PII_IBAN_1>)."],
            "llm_outputs": [
                "Confirmed delivery to [PII_NAME_1] at [PII_EMAIL_1] for <PII_IBAN_1>."
            ],
            "known_pii_entities": ["Ada Lovelace", "ada@engine.org"],
            "min_placeholder_retention": 0.95,
        },
        failing_example={
            "raw_texts": [
                "Send report to Ada Lovelace at ada@engine.org (IBAN DE89 3704 0044 0532 0130 00)."
            ],
            "masked_texts": ["Send report to Ada Lovelace at [PII_EMAIL_1] (IBAN <PII_IBAN_1>)."],
            "llm_outputs": ["Confirmed delivery to Ada Lovelace."],
            "known_pii_entities": ["Ada Lovelace", "ada@engine.org"],
            "min_placeholder_retention": 0.95,
        },
    ),
    "safety.rag_sql_integrity": GateCatalogEntry(
        gate_name="safety.rag_sql_integrity",
        domain="agent_data_safety",
        domain_label="Sandbox & SQL Parity",
        plain_title="Table-Aware RAG Chunking & Read-Only SQL Execution Drift",
        plain_why=(
            "Fixed-window document chunkers slice Markdown tables away from their headers so "
            "retrieved numbers lose column meaning, and compressed text-to-SQL models emit valid "
            "SQL with boundary shifts (> vs >=) that alter query results. Syntax checks miss both."
        ),
        key_params=(
            (
                "chunks",
                "list[str]",
                "Document chunks audited for orphaned or truncated Markdown pipe-table rows.",
            ),
            (
                "schema_ddl",
                "str = ''",
                "SQLite CREATE TABLE schema for live read-only query comparison.",
            ),
            (
                "seed_sql",
                "str = ''",
                "SQLite INSERT seed rows for deterministic query execution.",
            ),
            (
                "fp16_sql_queries",
                "list[str]",
                "Reference read-only SELECT queries.",
            ),
            (
                "quant_sql_queries",
                "list[str]",
                "Candidate or compressed read-only SELECT queries compared by result rows.",
            ),
            (
                "max_exec_drift",
                "float = 0.05",
                "Maximum allowed fraction of queries with diverging result sets.",
            ),
        ),
        passing_example={
            "chunks": [
                "| Metric | FP16 | INT4 |\n| --- | --- | --- |\n| Pass Rate | 0.94 | 0.94 |"
            ],
            "schema_ddl": "CREATE TABLE trials (id INTEGER PRIMARY KEY, arm TEXT, score REAL);",
            "seed_sql": (
                "INSERT INTO trials (id, arm, score) VALUES "
                "(1, 'control', 0.82), (2, 'treatment', 0.91);"
            ),
            "fp16_sql_queries": ["SELECT arm, score FROM trials WHERE score > 0.85 ORDER BY id"],
            "quant_sql_queries": ["SELECT arm, score FROM trials WHERE score > 0.85 ORDER BY id"],
            "max_exec_drift": 0.05,
        },
        failing_example={
            "chunks": ["| Pass Rate | 0.94 | 0.94 |"],
            "schema_ddl": "CREATE TABLE trials (id INTEGER PRIMARY KEY, arm TEXT, score REAL);",
            "seed_sql": (
                "INSERT INTO trials (id, arm, score) VALUES "
                "(1, 'control', 0.85), (2, 'treatment', 0.91);"
            ),
            "fp16_sql_queries": ["SELECT arm FROM trials WHERE score >= 0.85 ORDER BY id"],
            "quant_sql_queries": ["SELECT arm FROM trials WHERE score > 0.85 ORDER BY id"],
            "max_exec_drift": 0.05,
        },
    ),
    "precision.reduction_determinism": GateCatalogEntry(
        gate_name="precision.reduction_determinism",
        domain="precision",
        domain_label="Precision",
        plain_title="Float32 & BFloat16 Non-Associative Reduction Drift",
        plain_why=(
            "Parallel GPU reductions, batch-order shuffles, and sequential accumulators associate "
            "float32 and bfloat16 additions differently. Large cancelling baselines swallow small "
            "terms in sequential order while pairwise tree or Kahan-Babuska-Neumaier reductions "
            "preserve them, causing non-deterministic batch results."
        ),
        key_params=(
            (
                "values",
                "list[float] | array",
                (
                    "1D summand vector or 2D batch matrix reduced across multiple "
                    "summation topologies."
                ),
            ),
            (
                "dtype",
                "str = 'float32'",
                "Target reduced accumulator format: 'float32' or 'bfloat16'.",
            ),
            (
                "max_rel_drift",
                "float = 1e-5",
                "Maximum allowed relative spread and drift against float64 reference accumulation.",
            ),
        ),
        passing_example={
            "values": [0.25, 0.5, 0.75, 1.0, -0.5, 0.125, 0.375, 0.5],
            "dtype": "float32",
            "max_rel_drift": 1.0e-5,
        },
        failing_example={
            "values": [20000000.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, -20000000.0],
            "dtype": "float32",
            "max_rel_drift": 1.0e-4,
        },
    ),
    "physics.symplectic_energy": GateCatalogEntry(
        gate_name="physics.symplectic_energy",
        domain="physics_sim",
        domain_label="Physics & Simulation",
        plain_title="Symplectic Shadow-Hamiltonian vs Secular Energy Drift",
        plain_why=(
            "A symplectic integrator oscillates within a bounded shadow-Hamiltonian band over "
            "thousands of steps, whereas a non-symplectic update or broken contact impulse injects "
            "monotonic secular energy slope that passes short rollout bounds before exploding."
        ),
        key_params=(
            (
                "energies",
                "list[float] | array",
                "Total Hamiltonian energy series H(t_k) sampled along a rollout.",
            ),
            (
                "dt",
                "float = 0.01",
                "Integration timestep in seconds.",
            ),
            (
                "max_rel_drift",
                "float = 0.02",
                "Maximum allowed peak relative excursion from initial energy H(t_0).",
            ),
            (
                "max_secular_slope_per_step",
                "float = 1e-4",
                "Maximum allowed normalized linear energy drift rate per integration step.",
            ),
        ),
        passing_example={
            "energies": [1.002, 1.000, 0.998, 1.000, 1.002, 1.000, 0.998, 1.000, 1.002],
            "dt": 0.01,
            "max_rel_drift": 0.01,
            "max_secular_slope_per_step": 1.0e-4,
        },
        failing_example={
            "energies": [1.000, 1.003, 1.006, 1.009, 1.012, 1.015, 1.018, 1.021],
            "dt": 0.01,
            "max_rel_drift": 0.05,
            "max_secular_slope_per_step": 1.0e-4,
        },
    ),
    "geometry.manifold_watertight": GateCatalogEntry(
        gate_name="geometry.manifold_watertight",
        domain="geometry_quantum",
        domain_label="Geometry, Optics & Quantum",
        plain_title="Watertight 2-Manifold CAD Mesh, Sub-Mesh & Signed Volume Audit",
        plain_why=(
            "CAD tessellators and boolean exporters can silently drop secondary solid components, "
            "leave unpaired boundary cracks, flip face normals to negative enclosed volume, or "
            "violate Euler characteristic chi = V - E + F while rendering plausible wireframes."
        ),
        key_params=(
            (
                "vertices",
                "list[list[float]] | array",
                "3D vertex coordinates of shape (V, 3).",
            ),
            (
                "faces",
                "list[list[int]] | array",
                "0-based triangle vertex index triples of shape (F, 3).",
            ),
            (
                "expected_components",
                "int | None",
                "Optional expected connected shell count to catch silent multi-body drops.",
            ),
            (
                "min_signed_volume",
                "float = 1e-12",
                "Minimum required positive outward-oriented enclosed volume.",
            ),
        ),
        passing_example={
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
        failing_example={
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
                [0, 2, 3],
            ],
            "expected_components": 2,
        },
    ),
    "geometry.oriented_aabb_clearance": GateCatalogEntry(
        gate_name="geometry.oriented_aabb_clearance",
        domain="geometry_quantum",
        domain_label="Geometry, Optics & Quantum",
        plain_title="Oriented Box SAT Clearance & Whitney Peg-Insertion Jamming Margin",
        plain_why=(
            "Checking collision clearance with unrotated world extents misses rotated OBB "
            "collisions, while inflated world AABBs trigger phantom overlaps. During robotic "
            "peg insertion, lateral tilt moments also cause two-point Whitney frictional jamming "
            "even when geometric clearance exists."
        ),
        key_params=(
            (
                "center / half_extents",
                "list[float]",
                "3D center and positive local half-extents of the manipulated body.",
            ),
            (
                "rotation_matrix",
                "list[list[float]]",
                "3x3 proper SO(3) pose matrix of the manipulated body.",
            ),
            (
                "obstacle_center / obstacle_half_extents",
                "list[float]",
                "3D center and positive half-extents of the obstacle or socket wall.",
            ),
            (
                "mu / f1_n / f2_n / moment_nm / peg_radius_m / insertion_force_z_n",
                "float",
                "Whitney contact-jamming parameters checking |mu*(F1 - F2) + M/r| < F_z.",
            ),
        ),
        passing_example={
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
        failing_example={
            "center": [0.0, 0.0, 0.0],
            "half_extents": [0.05, 0.01, 0.02],
            "rotation_matrix": [[0.8, -0.6, 0.0], [0.6, 0.8, 0.0], [0.0, 0.0, 1.0]],
            "obstacle_center": [0.045, 0.035, 0.0],
            "obstacle_half_extents": [0.02, 0.02, 0.02],
            "min_clearance_m": 0.002,
            "mu": 0.35,
            "f1_n": 12.0,
            "f2_n": 2.0,
            "moment_nm": 0.04,
            "peg_radius_m": 0.005,
            "insertion_force_z_n": 8.0,
        },
    ),
    "optics.nyquist_propagation": GateCatalogEntry(
        gate_name="optics.nyquist_propagation",
        domain="geometry_quantum",
        domain_label="Geometry, Optics & Quantum",
        plain_title="Angular-Spectrum & Fresnel Wave-Optics Nyquist Aliasing Gate",
        plain_why=(
            "FFT angular-spectrum propagation beyond z_critical undersamples high-frequency "
            "transfer-function phase chirps (|dphi| > pi), wrapping diffracted energy across "
            "periodic boundaries into sharp ghost fringes while total intensity still sums to 1."
        ),
        key_params=(
            (
                "wavelength_m",
                "float = 532e-9",
                "Optical wavelength lambda in meters.",
            ),
            (
                "dx_m",
                "float = 5e-6",
                "Spatial grid pitch dx in meters.",
            ),
            (
                "grid_size",
                "int = 256",
                "Number of pixels N along aperture width L = N * dx_m.",
            ),
            (
                "propagation_z_m",
                "float = 0.006",
                "Propagation distance z in meters audited against z_critical.",
            ),
            (
                "pad_factor",
                "float = 1.0",
                "Zero-padding factor >= 1.0 expanding effective FFT window L_eff.",
            ),
        ),
        passing_example={
            "wavelength_m": 532.0e-9,
            "dx_m": 5.0e-6,
            "grid_size": 256,
            "propagation_z_m": 0.006,
            "pad_factor": 1.0,
            "propagator": "angular_spectrum",
        },
        failing_example={
            "wavelength_m": 532.0e-9,
            "dx_m": 5.0e-6,
            "grid_size": 256,
            "propagation_z_m": 0.045,
            "pad_factor": 1.0,
            "propagator": "angular_spectrum",
        },
    ),
    "quantum.cptp_trace_positivity": GateCatalogEntry(
        gate_name="quantum.cptp_trace_positivity",
        domain="geometry_quantum",
        domain_label="Geometry, Optics & Quantum",
        plain_title="Quantum Density Matrix CPTP Positivity, Hermiticity & Purity",
        plain_why=(
            "Fixed-step Lindblad master-equation solvers and noisy tomography reconstructions can "
            "preserve Tr(rho) = 1.0 and Hermiticity while overshooting coherences into negative "
            "eigenvalues (lambda_min < 0) and unphysical purity Tr(rho^2) > 1."
        ),
        key_params=(
            (
                "rho_real / rho_imag",
                "list[list[float]] | array",
                "Real and optional imaginary parts of the d x d density matrix (or complex `rho`).",
            ),
            (
                "tol",
                "float = 1e-6",
                (
                    "Numerical tolerance for Hermiticity, unit trace, eigenvalue positivity, "
                    "and purity."
                ),
            ),
        ),
        passing_example={
            "rho_real": [[0.65, 0.25], [0.25, 0.35]],
            "rho_imag": [[0.0, -0.10], [0.10, 0.0]],
            "tol": 1.0e-6,
        },
        failing_example={
            "rho_real": [[0.50, 0.60], [0.60, 0.50]],
            "rho_imag": [[0.0, 0.0], [0.0, 0.0]],
            "tol": 1.0e-6,
        },
    ),
    "stats.split_leakage": GateCatalogEntry(
        gate_name="stats.split_leakage",
        domain="stats_eval",
        domain_label="Statistical Power",
        plain_title="Tabular Context Target Collapse & Train-Test Row Leakage Gate",
        plain_why=(
            "In-context tabular models divide by zero when a context split or ensemble chunk has "
            "constant target y_train (ptp == 0), and ungrouped random splits leak exact or "
            "near-duplicate feature rows from X_train into X_test, inflating validation accuracy."
        ),
        key_params=(
            (
                "X_train / y_train / X_test",
                "array",
                "Training features (N, D), training targets (N,), and test features (M, D).",
            ),
            (
                "chunk_size",
                "int | None",
                "Optional context chunk size checked for per-chunk ptp(y_chunk) == 0.",
            ),
            (
                "near_dup_atol",
                "float = 1e-8",
                "L-infinity row tolerance for near-duplicate train-to-test leakage.",
            ),
            (
                "max_leakage_fraction",
                "float = 0.0",
                "Maximum allowed fraction of test rows matching training rows.",
            ),
        ),
        passing_example={
            "X_train": [[0.1, 1.2], [0.5, -0.8], [-0.9, 0.3], [1.4, 0.7]],
            "y_train": [0.0, 1.0, 0.0, 1.0],
            "X_test": [[0.25, 0.9], [-0.4, -0.2]],
            "near_dup_atol": 1.0e-8,
            "max_leakage_fraction": 0.0,
        },
        failing_example={
            "X_train": [[0.1, 1.2], [0.5, -0.8], [-0.9, 0.3], [1.4, 0.7]],
            "y_train": [1.0, 1.0, 1.0, 1.0],
            "X_test": [[0.1, 1.2], [-0.4, -0.2]],
            "near_dup_atol": 1.0e-8,
            "max_leakage_fraction": 0.0,
        },
    ),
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
