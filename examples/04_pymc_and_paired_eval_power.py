# Copyright 2026 Zuhal Karadavut
# SPDX-License-Identifier: Apache-2.0
"""Example 04: Bayesian NUTS/E-BFMI/Frechet audit and Tango trinomial paired evaluation power."""

from __future__ import annotations

from typing import Any

import numpy as np

import invaria
from invaria.adapters.pymc import audit_inference_data
from invaria.core.models import Verdict


class DuckInferenceData:
    """Minimal duck-typed `arviz.InferenceData` container."""

    def __init__(
        self,
        sample_stats: dict[str, Any],
        posterior: dict[str, Any],
        posterior_predictive: dict[str, Any],
    ) -> None:
        self.sample_stats = sample_stats
        self.posterior = posterior
        self.posterior_predictive = posterior_predictive


def main() -> int:
    rng = np.random.default_rng(2026)
    energy = rng.normal(loc=12.0, scale=1.4, size=(2, 250))
    mu = rng.normal(loc=1.5, scale=0.25, size=(2, 250))
    y_pred = mu + rng.normal(loc=0.0, scale=0.45, size=(2, 250))

    idata_ok = DuckInferenceData(
        sample_stats={"diverging": np.zeros((2, 250)), "energy": energy},
        posterior={
            "mu": mu,
            "p_a": np.full((2, 250), 0.70),
            "p_b": np.full((2, 250), 0.80),
            "p_ab": np.full((2, 250), 0.56),
        },
        posterior_predictive={"y_hat": y_pred},
    )
    mcmc_rep = audit_inference_data(idata_ok)
    assert mcmc_rep.verdict == Verdict.PASS

    underpowered = invaria.check(
        "stats.paired_release_gate",
        wins=9,
        losses=5,
        ties=36,
        min_effect=0.05,
        alpha=0.05,
        target_power=0.80,
    )
    assert underpowered.verdict == Verdict.INSUFFICIENT_POWER

    powered = invaria.check(
        "stats.paired_release_gate",
        wins=48,
        losses=14,
        ties=188,
        min_effect=0.02,
        alpha=0.05,
        target_power=0.80,
    )
    assert powered.verdict == Verdict.PASS

    sizing = invaria.check(
        "stats.sample_size_power",
        observed_n=550,
        delta_p=0.05,
        discordant_rate=0.15,
        alpha=0.05,
        target_power=0.80,
    )
    assert sizing.verdict == Verdict.PASS

    print(f"PyMC InferenceData audit: {mcmc_rep.verdict.value} ({mcmc_rep.summary})")
    print(f"50-item paired evaluation: {underpowered.verdict.value} ({underpowered.summary})")
    print(f"250-item paired evaluation: {powered.verdict.value} ({powered.summary})")
    print(
        f"Trinomial sample-size solver: required_n={sizing.metrics['required_n']}, "
        f"achieved_power={sizing.metrics['achieved_power']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
