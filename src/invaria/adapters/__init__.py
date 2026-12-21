# Copyright 2026 Zuhal Karadavut
# SPDX-License-Identifier: Apache-2.0
"""Duck-typed ecosystem adapters for scientific simulators, Bayesian/ML evals, and Lean 4."""

from invaria.adapters import (
    astera,
    cps,
    eleuther,
    fp_witness,
    genesis,
    inspect_ai,
    pymc,
    tesseract,
    vericore,
    verifiers,
)
from invaria.adapters.astera import (
    audit_bio_design_batch,
    audit_ringtest_eval,
    audit_world_rollout,
)
from invaria.adapters.cps import (
    LyapunovCertificateResult,
    certify_polynomial_lyapunov,
)
from invaria.adapters.eleuther import (
    audit_sae_forward_backward,
    compare_lm_eval_samples,
)
from invaria.adapters.fp_witness import audit_prover_witness
from invaria.adapters.genesis import audit_rollout
from invaria.adapters.inspect_ai import (
    audit_eval_pair,
    audit_lean_submission,
)
from invaria.adapters.pymc import (
    audit_inference_data,
    audit_pytensor_rewrite,
)
from invaria.adapters.tesseract import (
    TesseractStageProtocol,
    audit_tesseract_pipeline,
)
from invaria.adapters.vericore import (
    audit_gpu_suballoc,
    invoke_vericore_domain,
    run_vericore_pipeline,
)
from invaria.adapters.verifiers import (
    audit_arc_replay,
    compute_arc_frame_hash,
    log_to_trackio,
    make_finite_reward,
)

__all__ = [
    "LyapunovCertificateResult",
    "TesseractStageProtocol",
    "astera",
    "audit_arc_replay",
    "audit_bio_design_batch",
    "audit_eval_pair",
    "audit_gpu_suballoc",
    "audit_inference_data",
    "audit_lean_submission",
    "audit_prover_witness",
    "audit_pytensor_rewrite",
    "audit_ringtest_eval",
    "audit_rollout",
    "audit_sae_forward_backward",
    "audit_tesseract_pipeline",
    "audit_world_rollout",
    "certify_polynomial_lyapunov",
    "compare_lm_eval_samples",
    "compute_arc_frame_hash",
    "cps",
    "eleuther",
    "fp_witness",
    "genesis",
    "inspect_ai",
    "invoke_vericore_domain",
    "log_to_trackio",
    "make_finite_reward",
    "pymc",
    "run_vericore_pipeline",
    "tesseract",
    "vericore",
    "verifiers",
]
