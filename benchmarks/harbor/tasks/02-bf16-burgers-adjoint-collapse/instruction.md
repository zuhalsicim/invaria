# Task 02: Repair BFloat16 Reverse-Mode Burgers PDE Adjoint Drift

## Problem

`/workspace/burgers_task.py` solves the 1D periodic viscous Burgers equation for `steps = 60` time steps and backpropagates through the unrolled trajectory to compute `dL / du0` for `L = mean(u_T^2)`.

To save memory, the starter code quantizes both the forward state trajectory and the reverse-mode adjoint tape to `bfloat16` (7 mantissa bits). Even though the scalar forward loss stays within ~1% of `float64`, the reverse-mode adjoint gradient drifts sharply and fails `invaria.packs.precision.adjoint.audit_adjoint_gradient`.

## Requirements

Edit `/workspace/burgers_task.py` so `compute_burgers_gradient(n=128, steps=60, nu=0.05, dt=0.002)` preserves reverse-mode adjoint fidelity:

1. Keep the PDE discretization, initial condition `u0 = sin(x) + 0.25 * cos(3x)`, and loss `L = mean(u_T^2)` unchanged.
2. Promote the forward state trajectory and reverse-mode adjoint tape to IEEE-754 `float64` (or `float32` + `float64` tape) so `audit_adjoint_gradient(cand_grad, ref_grad, max_rel_l2_err=0.01, min_cosine_similarity=0.999, max_sign_flip_frac=0.01)` returns `Verdict.PASS`.
3. Return `(float(loss), grad_array)` as finite `float64` outputs.
