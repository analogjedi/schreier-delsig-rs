# Rust port of Richard Schreier’s Delta Sigma Toolbox

**Richard Schreier** created the [original MATLAB Delta Sigma Toolbox (`delsig`)](https://www.mathworks.com/matlabcentral/fileexchange/19-delta-sigma-toolbox). This independent Rust project carries his design workflow and familiar function names into a standalone library and command-line tool.

**A note from Jamie Haas**

In 2006, I attended a MEAD seminar on sigma-delta ADCs. Richard Schreier signed my copy of the “Green Book,” *Understanding Delta-Sigma Data Converters*, which he wrote with Gabor C. Temes. Twenty years later, I wanted Richard’s name on the first page of this project, too.

The design references are *Understanding Delta-Sigma Data Converters* by **Richard Schreier and Gabor C. Temes** (first edition) and **Shanthi Pavan, Richard Schreier and Gabor C. Temes** (second edition). See the [acknowledgments and references](ACKNOWLEDGMENTS.md) and [original toolbox license](Schreier-Toolbox-LICENSE.txt). Please cite Schreier’s toolbox when you use this port.

The crate runs offline with no external dependencies. It includes double-precision numerical kernels, multithreaded amplitude sweeps and a JSON interface for EDA applications. Build the library and CLI with Cargo on their own or embed the library in another application.

## Key Engineering Highlights

- **Zero External Dependencies**: Pure Rust (`std` only; empty `[dependencies]` in `Cargo.toml`) — compiles offline with no BLAS/LAPACK/FFTW/Python/MATLAB runtime.
- **Numerically Hardened `f64` Kernels**:
  - Overflow-safe Higham (2005) Padé `[13/13]` scaling-and-squaring `try_expm`
  - Iteration-bounded Parlett-Reinsch balancing, Householder Hessenberg, and Francis/Wilkinson QR `try_eigvals` with cancellation-free 2×2 solvers
  - Companion matrix + Aberth-Ehrlich polynomial roots with backward-error stopping checks and scaled quadratic solver
  - Scale-invariant LU & one-sided Jacobi SVD (`pinv`, single-SVD multi-RHS `lstsq`, rank/residual diagnostics)
  - Reusable `Radix2Plan` Cooley-Tukey + Bluestein arbitrary-length FFT (`O(N log N)`)
  - Overflow-safe pre-scaled complex division and square root (`C64`)
  - Strict RFC 8259 JSON parser (bounded depth/size, lossless round-trip `f64`, exact `Int(i64)`, duplicate-key & control-char rejection)
- **High-Throughput Execution**:
  - Zero-allocation stack-buffered inner loops in `simulateDSM` (`order <= 16`)
  - Multi-threaded `simulateSNR` with shared `Radix2Plan` and per-worker reusable buffers
  - Cached CT state transitions (`O(1)` matrix exponentials) in `realizeNTF_ct`
  - `O(M)` partial-selection workspace in `simulateMS`/`simulateESL`, ping-pong buffers in `simulateHBF`
- **Agent-First EDA CLI**:
  - Self-describing `sd-toolbox catalog` and machine-readable JSON Schema `sd-toolbox schema [op]`
  - Strictly validated JSON I/O (`--input`, `--file`, or `stdin`), `--no-fs-writes` guard, ordered `pipeline` executor with `$step.field[idx]` references and `return_outputs` pruning
  - `eda-flow` macro exporting verified metrics, Verilog-A parameter fragments, and headless SVG plots

## Coverage

This port targets a subset of Schreier’s `delsig` functions. The following table records the scope of the Rust implementation, its tests, differences and omissions. The port’s release numbers are independent of the MATLAB distribution.

### 1. Function-by-Function Coverage Manifest

| Subsystem / Function | Coverage Tier | Contract, Verified Equations, & Explicit Omissions |
|---|---|---|
| `synthesizeNTF` (`opt=0,1,2,3,4`, custom zeros), `ds_optzeros` | **Core parity (verified)** | Implements Schreier's `synthesizeNTF0.m` digital pole locus `m - sqrt(m^2 - 1)` reflected into the unit disk, adaptive near-unity `H_inf` search (`H_inf >= 1 + 1e-4`), and `ds_optzeros.m` odd/even rules (`opt=2` odd = `opt=1`). `synthesizeNTFButterworth` is a separate custom bilinear-Butterworth alternative. |
| `stuffABCD` & `mapABCD` (`CRFB`, `CRFBD`, `CIFB`, `CRFF`, `CRFFD`, `CIFF`, `Stratos`, `PFF`) | **Core parity (verified)** | Direct row-operation parity with `stuffABCD.m` and exact reverse-elimination `mapABCD` across all 8 DT topologies (including input-column row additions in `CRFBD`/`CRFF`, `(n+2)x(n+3)` output-delayed `CRFFD` with `D1=0` and `yscale = ABCD(n+1, n)` recovery after state scaling, pure delaying `CIFB`/`CIFF`, `Stratos`, and frequency-partitioned `PFF` when `|theta - theta0| > 0.5`). |
| `realizeNTF` | **Core parity (verified)** | Enforces `CIFB`/`CIFF` `g = Im(z)^2` zero shifting (`zeros_shifted`, `effective_ntf_max_err`, `effective_accuracy_tier`, and `accuracy_tier = "topology_shifted"`), lossless unit-circle resonator checks, `CRFFD` `STF(z) = z^-1` default, row/column-equilibrated fitting, `coeff_spread` conditioning diagnostics, and direct-from-`ABCD` band-aware validation on frequencies distinct from the fitting set. |
| `calculateTF`, `calculateQTF`, `mapQtoR`, `realizeQNTF` | **Core / reduced quadrature** | Preserves complex gains `Zpk.k: C64` across `NTF`, `STF`, `INTF`, `ISTF`. `realizeQNTF` implements direct `FB`/`FF`/`FBD`/`FFD` cascades; **omitted**: `realizeQNTF` rotation/parallel flags and `mapR2Q`. |
| `simulateDSM`, `simulateQDSM`, `simulateSNR`, `simulateQSNR` | **Core parity (SOS/cascade NTF basis)** | Post-update state recording `xn[:,t] = x[t+1]` matches `simulateDSM.m`; rejects `D2 != 0` and non-conjugate complex NTFs in real simulators. `simulateDSM(..., ntf)` uses a paired real SOS cascade of `H(z) - 1`, and `simulateQDSM(..., ntf)` uses a 1st-order complex cascade (orders `1..=32`; `v`/`y` match any `STF=1` realization from `x0=0`, while `x0`/`xn` use the cascade state basis rather than `zp2ss` controller form). Both `simulateSNR` (real `ABCD` and SOS `ntf`) and `simulateQSNR` stream directly into `fft_buf` under an enforced 128 MiB sweep + pipeline-retained workspace budget (rejecting before buffer allocation if even one worker cannot fit). |
| `predictSNR` | **Core parity (verified)** | Composite Gauss-Legendre integration over `[0,f1] U [f1,f2] U [f2,0.5]` + Schreier's exact `predictSNR.m` DC equations (`u = 10^(amp/20)` in `erfinv(u)` and `sigma_e2 = 1 - u^2 - (2/pi)*exp(-2*erfinv(u)^2)`, reported `P_sig = u^2 / 2`) for `f0 == 0` and Ardalan-Paulos sine branch for `f0 != 0`. |
| `pulse`, `mapCtoD`, `realizeNTF_ct` | **Reduced CT subset** | Scale-invariant left-limit sampling `y[n] = y_c(n^-)` (`t1 < k <= t2`). Supports NRZ/RZ/HRZ and single-cycle ELD (`0 <= t1 < 1 < t2 <= 2`). **Omitted**: `Gp` continuous-time prefilters, `[-1,-1]` continuous-input markers, and multi-cycle/per-stage arbitrary `tdac` matrices. |
| `scaleABCD` | **Hardened sinusoidal scaling** | Enforces 100% trial pass rate (`valid_trials == 6/6`), automatic `umax` backoff across full `N_sim`, and post-scale verification `xmax_after <= xlim`. Uses sinusoidal sweeps rather than MATLAB's random/ramp stimulus mix. |
| `clans`, `synthesizeChebyshevNTF`, `synthesizeQNTF` | **Behavioral / hardened** | Uses Schur-Cohn reflection parameterization, rigorous positive-majorant `L1` tail upper bounds (valid for repeated poles), and specification checks; Nelder-Mead penalty solver differs from MATLAB `fmincon`. |
| `simulateMS`, `simulateESL`, `ESLselect`, `simulateQESL` | **Core DEM subset** | Bipolar `simulateMS` (`v in [-W,+W]`, reusable DP workspace for integer `dw`, separate physical `elem_vals`) and unipolar `simulateESL` (`0..=M`). `simulateMXS` is a custom extension. **Omitted**: `simulateTSMS`, `simulateBiDWA`, `simulateXS`. |
| `designHBF`, `simulateHBF`, `evalF0`, `evalF1` | **Core parity (verified)** | `f1` = outer prototype, `f2` = inner subfilter; `simulateHBF` modes `0..=3`; Brent-refined minimax passband ripple check with safety margin (`achieved_ripple <= delta`). |
| `designPBF`, `designLCBP` | **Custom / reduced** | `designPBF` is an equiripple halfband FIR prototype designer (not Schreier's polynomial-based `designPBF`). `designLCBP` synthesizes ideal CT resonators (no physical LC tank optimizer). |
| `impL1`, `ntfL1Norm`, `evalTF`, `rmsGain`, `cancelPZ`, `circ_smooth` | **Core parity (verified)** | `impL1` returns loop impulse `h[0..=n]`; `ntfL1Norm` returns truncated norm + rigorous positive-majorant tail upper bound; `h_inf` cancels only exact coincidences and refines pole-cluster peaks; `circ_smooth` uses normalized periodic `ds_hann(n)`. **Omitted**: `findPattern`, `mod1`, `mod2`. |
| `find2dPIS`, `findPIS`, `qhull` (`PosInvSet/`) | **Conservative 2D / heuristic N-D** | 2D `dsistest` normalizes `u / umax in [-1, 1]`, accounts for every nonzero `D1 * umax` with rounding-uncertainty brackets, and certifies invariance only under strict conservative margin (`UnknownNumericalUncertainty` on boundary ties). 3D `qhull` verifies full input containment (`N <= 4096`). Order >= 3 `findPIS` returns `unknown_nd_unverified` (`is_invariant: false`). |
| `demos` (`dsdemo1..8`, `dsexample1..4`, etc.) | **Subsystem demos** | Rust demonstration workflows inspired by Schreier's examples; organized by subsystem rather than 1:1 historical MATLAB script numbering. |

### 2. Numerical & Resource Operating Envelope (IEEE-754 `f64`)

- **Synthesis & Cascade NTF Simulation (`synthesizeNTF`, `simulateDSM(ntf)`, `simulateQDSM(ntf)`)**: Verified for orders `1..=32` (`OSR > 1`, `H_inf >= 1 + 1e-4`).
- **Monolithic Single-Loop DT State-Space Realization (`realizeNTF` -> `ABCD`)**:
  - **Enforced runtime acceptance contract (`effective_ntf_max_err = max |H_abcd(e^{j 2 pi f}) - H_topology_target(e^{j 2 pi f})| <= 1e-4`)**: Every accepted realization is validated directly from `(A, B, C, D)` on an independent band-aware frequency grid (distinct from the fitting points) for both `NTF` and `STF`, and returns `ntf_max_err` (deviation vs requested `ntf`), `effective_ntf_max_err` (numerical error vs topology-adjusted target), `zeros_shifted`, `coeff_spread`, `accuracy_tier` (vs requested `ntf`), and `effective_accuracy_tier` (vs topology-adjusted target):
    - `accuracy_tier = "tight_1e7"` (`ntf_max_err <= 1e-7`, `stuffABCD <-> mapABCD` coefficient round-trip `< 1e-10`): typical for lowpass and mid-band designs (`order in 1..=8`, `OSR in [8, 128]`, `H_inf >= 1.2`, `f0 in [0, 0.35]`).
    - `accuracy_tier = "standard_1e4"` (`1e-7 < ntf_max_err <= 1e-4`): typical for narrowband / near-Nyquist bandpass designs (`OSR` up to `256`, `f0` up to `0.45`) and extended monolithic orders (`order in 9..=12`, `OSR in [16, 64]`, `H_inf >= 1.4`, where physical loop-filter gains span `coeff_spread ~ 10^9..10^12` and deep-notch relative error is `~ 10^-5..10^-3` where `|NTF| ~ 10^-20`).
    - `accuracy_tier = "topology_shifted"` (`CIFB`/`CIFF` when `zeros_shifted == true` and `ntf_max_err > 1e-4`): pure delaying-integrator cascades without local resonator feedback intentionally shift complex zeros off the unit circle to `1 + j*Im(z)` (`g = Im(z)^2`); `ntf_max_err` measures the structural shift against the requested unit-circle `ntf`, while `effective_ntf_max_err <= 1e-4` and `effective_accuracy_tier` (`"tight_1e7"` or `"standard_1e4"`) verify exact numerical realization of the shifted target.
  - Combinations whose `f64` conditioning exceeds the `1e-4` direct-`ABCD` tolerance (e.g. `order = 12, OSR = 64, H_inf = 1.1` with `coeff_spread > 10^14`, or `order > 12` at high `OSR`) are rejected (`REALIZATION_ERROR`) in `< 100 ms`; systems outside the monolithic single-loop `f64` envelope should use cascaded (MASH) stages or SOS simulation (`simulateDSM(ntf)`).
- **CLI Resource & Memory Budgets**: `MAX_JSON_BYTES = 32 MiB` (enforced during streaming read), `MAX_JSON_DEPTH = 128`, `MAX_ORDER = 32` (logical ZPK order; `MAX_DT_STATES = 33` allowing +1 structural delay state for `CRFFD` or single-cycle CT ELD, enforced identically in JSON Schemas and runtime), `MAX_NLEV = 65,536`, `MAX_SAMPLES = 2,000,000`, `MAX_FFT_K = 20`, `MAX_DAC_ELEMENTS = 4096`, `MAX_CT_DELAY_STATES = 256`, `MAX_QHULL_3D_POINTS = 4096`, `MAX_WORK_BUDGET = 32,000,000` base units (including `M*(W+1)*N` for weighted-DAC DP and `O(N * n_states^2)` dense `ABCD` state updates), and an enforced **128 MiB** sweep + pipeline-retained workspace budget (`MAX_PIPELINE_RETAINED_BYTES = 128 MiB` and `SWEEP_WORKSPACE_BUDGET_BYTES = 128 MiB` for zero-allocation streaming `simulateSNR` / `simulateQSNR`, throttling worker threads down to 1 and rejecting before buffer allocation if even one worker cannot fit alongside retained outputs; library callers can pass `retained_bytes_hint` via `try_simulate_snr_with_mem_hint` / `try_simulate_qsnr_with_mem_hint`).

## Quick Start

### Build & Verify
```bash
cargo build --release
cargo test --release -- --nocapture
```

### Run Agent-First CLI
```bash
# Discover operations and JSON Schemas
./target/release/sd-toolbox catalog --compact
./target/release/sd-toolbox schema synthesizeNTF

# Synthesize a 5th-order lowpass NTF (OSR=32, opt=1, H_inf=1.5)
./target/release/sd-toolbox run synthesizeNTF --input '{"order":5,"osr":32,"opt":1,"H_inf":1.5}'

# End-to-end automated EDA flow (DT CRFB + scaling + SNR + Verilog-A parameter fragment + SVGs)
./target/release/sd-toolbox eda-flow --input '{"order":5,"osr":32,"form":"CRFB","svg_dir":"out_svgs"}'

# Execute an ordered multi-step JSON pipeline in a single process
./target/release/sd-toolbox pipeline --file scripts/pipeline_dt_5th_order.json

# Run all 14 demos
./target/release/sd-toolbox demo all --compact

# Run performance benchmarks
./target/release/sd-toolbox bench
```

### Use as a Rust Library (with MATLAB-identical names)
```rust
use sigma_delta_toolbox::matlab::*;
use sigma_delta_toolbox::{NtfOpt, Topology, ModulatorSpec};

let ntf = synthesizeNTF(5, 32.0, NtfOpt::Optimized, 1.5, 0.0).unwrap();
let mut coeffs = realizeNTF(&ntf, Topology::CRFB, None).unwrap();
for bi in coeffs.b.iter_mut().skip(1) { *bi = 0.0; } // flat STF
let abcd = stuffABCD(&coeffs.a, &coeffs.g, &coeffs.b, &coeffs.c, Topology::CRFB);
let scaled = scaleABCD(&abcd, 2, 0.0, &[1.0], None, None, 16384).unwrap();
let snr = simulateSNR(&ModulatorSpec::Abcd(scaled.abcd_scaled), 32.0, None, 0.0, 2, None, 13);
println!("Peak SNR = {:.2} dB @ {:.1} dBFS", snr.peak_snr, snr.peak_amp);
```

See [AGENT_GUIDE.md](AGENT_GUIDE.md) for JSON protocol details, error codes, and pipeline examples.

## License

The original work in this repository is available under the [Mozilla Public License 2.0](LICENSE). See [COPYRIGHT](COPYRIGHT) and [Richard Schreier’s original toolbox notice](Schreier-Toolbox-LICENSE.txt).

You can use this software privately or commercially. If you distribute it outside your organization, keep the covered source files and your modifications to them under MPL 2.0. If you distribute binaries, tell recipients how to obtain the corresponding covered source. You can keep separate files that contain no MPL-covered code under other terms. We welcome contributions back to this project.

See [Mozilla’s FAQ](https://www.mozilla.org/en-US/MPL/2.0/FAQ/) for examples. The license text governs.
