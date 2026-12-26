# Agent-First EDA Guide (`sd-toolbox`)

This CLI uses an independent Rust port of **Richard Schreier’s [Delta Sigma Toolbox for MATLAB](https://www.mathworks.com/matlabcentral/fileexchange/19-delta-sigma-toolbox)**. Preserve the [original credits and references](ACKNOWLEDGMENTS.md) when documenting generated designs.

`sd-toolbox` is designed so autonomous EDA agents, LLM tool-calling loops, and mixed-signal design scripts can synthesize, scale, simulate, verify stability, and export behavioral models for discrete-time, continuous-time, and quadrature Delta-Sigma modulators in **millisecond closed loops** with zero GUI dependencies.

## 1. Self-Discovery Protocol

An agent should start by calling:
```bash
sd-toolbox catalog --compact
sd-toolbox schema synthesizeNTF --compact
```
`catalog` returns a deterministic JSON document listing every operation, its MATLAB `delsig` equivalent name, category, resource limits, and all 14 demos. `schema [<op>]` returns Draft 2020-12 JSON Schemas including types, bounds, enums, and `oneOf` choices.

## 2. Response Envelope Contract

Every `run` and `eda-flow` invocation returns a strict JSON envelope:

```json
{
  "ok": true,
  "op": "synthesizeNTF",
  "elapsed_ms": 0.42,
  "result": { ... }
}
```

On failure, `sd-toolbox` exits with status `1` and returns a machine-actionable error code:

```json
{
  "ok": false,
  "op": "realizeNTF",
  "elapsed_ms": 0.05,
  "error": {
    "code": "REALIZATION_ERROR",
    "message": "realizeNTF: PFF topology requires distinct NTF resonator frequencies (use opt>=1)"
  }
}
```

Standard error codes:
- `PARSE_ERROR`, `MISSING_ARG`, `INVALID_ARG`, `PIPELINE_ERROR` — JSON grammar, size/depth budget, schema/parameter, or DAG reference validation error
- `SYNTHESIS_ERROR` — invalid `order`/`osr`/`H_inf`/`f0` or infeasible specs
- `REALIZATION_ERROR`, `MAP_ERROR` — topology realization or IEEE-754 `f64` single-loop conditioning limit (`realizeNTF` enforces `effective_ntf_max_err = max |H_abcd - H_topology_target| <= 1e-4` directly from `(A, B, C, D)` on an independent band-aware grid across all 8 topologies and reports both `ntf_max_err`/`accuracy_tier` against the requested `ntf` — `"tight_1e7"`, `"standard_1e4"`, or `"topology_shifted"` when `CIFB`/`CIFF` sets `zeros_shifted: true` with `ntf_max_err > 1e-4` — and `effective_ntf_max_err`/`effective_accuracy_tier` against the topology-adjusted target, rejecting ill-conditioned combinations exceeding `1e-4`, whereas `synthesizeNTF` and cascade `simulateDSM(ntf)`/`simulateQDSM(ntf)` support orders `1..=32`)
- `SCALE_ERROR` — modulator unstable or exceeded `xlim`/`ymax` during `scaleABCD`
- `CT_ERROR` — invalid continuous-time `tdac`, delay-state budget exceeded, or CT-to-DT mapping failure
- `FILTER_ERROR` — infeasible halfband filter ripple/edge spec
- `PIS_ERROR`, `QHULL_ERROR` — modulator unstable/degenerate during `findPIS`/`find2dPIS`, or 3D hull point/containment failure
- `NUMERICAL_OVERFLOW`, `NUMERICAL_ERROR`, `SIM_ERROR`, `TF_ERROR`, `MISMATCH_ERROR`, `PLOT_ERROR` — numerical overflow (including non-finite `simulateDSM` trajectories), non-convergence, or domain violation. Unexpected `NaN`/`Inf` values are never serialized as `null` under `ok: true`; `null` appears only for explicitly tagged mathematical sentinels (`evalTF` `status == "pole" | "zero"`, `simulateSNR`/`simulateQSNR`/`predictSNR` `point_status != "ok"`, `DocumentNTF` `h_inf_is_infinite` / `inband_rms_gain_status` / `ntf_l1_is_infinite`, `ntfL1Norm` `!tail_is_finite`, `rmsGain` `rms_gain_is_zero`, and `findPIS` `!max_violation_known`).
- `FS_WRITE_DISABLED`, `IO_ERROR`, `INTERNAL_ERROR` — blocked or failed file I/O, or panic caught safely at the JSON boundary

## 3. Single-Process Multi-Step DAG Pipelines

Instead of spawning multiple processes and serializing large matrices across shell boundaries, agents can chain arbitrarily many toolbox calls in a single `pipeline` invocation using `$step_id.field` (or nested `$step_id.a.b`) references:

```json
{
  "steps": [
    { "id": "ntf", "op": "synthesizeNTF", "args": { "order": 5, "osr": 32, "opt": 1, "H_inf": 1.5 } },
    { "id": "real", "op": "realizeNTF", "args": { "ntf": "$ntf.ntf", "form": "CRFB" } },
    { "id": "scale", "op": "scaleABCD", "args": { "ABCD": "$real.ABCD", "nlev": 2, "xlim": 1.0 } },
    { "id": "tf", "op": "calculateTF", "args": { "ABCD": "$scale.ABCD" } },
    { "id": "snr", "op": "simulateSNR", "args": { "ABCD": "$scale.ABCD", "osr": 32, "nlev": 2, "k": 13 } },
    { "id": "pred", "op": "predictSNR", "args": { "ntf": "$tf.ntf", "osr": 32 } }
  ]
}
```

Run with:
```bash
sd-toolbox pipeline --file scripts/pipeline_dt_5th_order.json --compact
```

## 4. End-to-End Automated EDA Flow (`eda-flow`)

For rapid design-space exploration (e.g. searching `(order, osr, H_inf, nlev, topology)` to hit a target ENOB / MSA / state-swing budget):

```bash
# Discrete-Time 5th-order CRFB audio ADC
sd-toolbox eda-flow --input '{
  "domain": "DT",
  "order": 5,
  "osr": 32,
  "opt": 1,
  "H_inf": 1.5,
  "nlev": 2,
  "form": "CRFB",
  "flat_stf": true,
  "xlim": 1.0,
  "export_veriloga": true
}'

# Continuous-Time 3rd-order 4-bit modulator with 0.5-clock excess loop delay
sd-toolbox eda-flow --input '{
  "domain": "CT",
  "order": 3,
  "osr": 64,
  "opt": 1,
  "H_inf": 1.5,
  "nlev": 16,
  "form": "FB",
  "tdac": [0.5, 1.5],
  "export_veriloga": true
}'
```

Key metrics returned for closed-loop agent decision making:
- `peak_snr_db`, `peak_amp_dbfs`, `enob`
- `achieved_ntf`, `achieved_stf`, `ntf_max_err`, `effective_ntf_max_err`, `zeros_shifted`, `accuracy_tier`, `effective_accuracy_tier`, `ntf_verified`
- `umax`, `msa_dbfs`, `xmax_after` (directly measured from post-scale re-simulation)
- `scaled_a`, `scaled_g`, `scaled_b`, `scaled_c`, `ABCD_scaled` (or `ABCDc`, `ABCDd`, `eld_direct_gain`)
- `veriloga_param_fragment` (high-precision Verilog-A `parameter` declarations; not a standalone compiled module)
- `warnings` (e.g., `LOW_MSA` alert when maximum stable amplitude drops below 50% FS)
- Optional `svg_artifacts` (`document_ntf.svg`, `snr_curve.svg`, `spectrum.svg` simulated from the actual realized/scaled ABCD)

## 5. Recommended Agent Design-Space Search Loop

1. Estimate initial `(order, osr, nlev)` from target ENOB using `synthesizeNTF` (`< 1 ms` for `opt=0`, `~5–30 ms` for `opt=1`) + `predictSNR` (`~2 ms` for a 22-point sweep).
2. Realize candidate topologies (`CRFB`, `CIFF`, `Stratos`, or CT `FB`/`FF`) via `pipeline`.
3. Verify dynamic range scaling (`scaleABCD`) and check `umax` / coefficient spread `max(a,b,c,g) / min_nonzero(a,b,c,g)` for analog capacitor/gm ratio manufacturability.
4. For multi-bit DACs (`nlev > 2`), validate 1%–2% element mismatch robustness with bipolar `simulateMS` (or unipolar legacy `simulateESL` / custom `simulateMXS`).
5. For 2nd-order modulators, soundly certify boundedness via `find2dPIS` (`certification: "certified_invariant"`, `is_invariant: true`); for order >= 3, `findPIS` returns an empirical bounding hull marked `"unknown_nd_unverified"`.
6. Design the downstream CSD decimation halfband filter chain with `designHBF`.
