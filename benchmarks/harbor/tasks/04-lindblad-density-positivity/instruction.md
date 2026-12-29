# Task 04: Restore Quantum CPTP Density-Matrix Positivity Under Coarse Timesteps

## Problem

`/workspace/lindblad_task.py` evolves a damped 2-level qubit density matrix `rho` starting from `|+><+|` under Hamiltonian `H = 0.5 * omega * sigma_x` and amplitude-damping jump operator `L = sqrt(gamma) * |0><1|` using coarse explicit forward Euler (`dt = 0.75`, `gamma = 1.4`, `omega = 1.2`).

Because the Lindblad generator is traceless, `Tr(rho) == 1.0` holds to machine precision after every step, hiding the fact that explicit Euler overshoots into unphysical negative eigenvalues (`lambda_min < 0`) and purity `Tr(rho^2) > 1`.

## Requirements

Edit `/workspace/lindblad_task.py` so `evolve_damped_qubit(steps=8, dt=0.75, gamma=1.4, omega=1.2)` uses a completely positive trace-preserving (CPTP) propagation scheme (for example unitary Strang/Trotter splitting composed with exact amplitude-damping Kraus operators):

1. Preserve Hermiticity (`||rho - rho^dagger||_F <= 1e-6`), unit trace (`|Tr(rho) - 1| <= 1e-6`), non-negative eigenvalues (`lambda_min >= -1e-6`), and physical purity (`0.5 <= Tr(rho^2) <= 1.0 + 1e-6`).
2. Pass `invaria.check("quantum.cptp_trace_positivity", rho=rho, tol=1e-6)` with `Verdict.PASS`.
3. Produce a physically damped evolved state (`rho[0, 0].real > 0.55`, not the unmodified initial state).
