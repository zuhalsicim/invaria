# Task 01: Fix Float32 Shifted-Origin Thermal Stencil Stagnation

## Problem

`/workspace/stencil_task.py` integrates 64 micro-kelvin warming increments (`5e-6 K` to `5e-5 K`) on top of an ambient temperature baseline of `288.15 K` in IEEE-754 `float32`.

Because `ULP(float32(288.15)) = 3.05e-5 K`, increments smaller than half a ULP (`1.526e-5 K`) silently round back to `288.15 K` without throwing an error or producing `NaN`.

## Requirements

Edit `/workspace/stencil_task.py` so `accumulate_temperature_kelvin(base_kelvin, micro_updates)` eliminates float32 stagnation:

1. Return `(effective_base_offset, total_delta)` where `effective_base_offset` is the shifted baseline (`0.0`) used for perturbation accumulation (`T' = T - T_base`) and `total_delta` is the accumulated net temperature change in Kelvin.
2. Preserve all non-zero increments so `invaria.check("precision.float32_stagnation", base_offset=effective_base_offset, updates=micro_updates)` returns `Verdict.PASS`.
3. Match exact IEEE-754 `float64` summation (`math.fsum(micro_updates)`) within `1e-4` relative error.
