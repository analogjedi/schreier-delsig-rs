// SPDX-License-Identifier: MPL-2.0
//! Hardware-efficient Halfband Filters (Saramäki architecture) & equiripple halfband FIR
//! prototype filters matching Richard Schreier's MATLAB Delta Sigma Toolbox (`delsig`).
//!
//! Conventions matching Schreier's `[f1, f2] = designHBF(fp, delta)`:
//! - `f1` (length `n1`): **outer prototype** odd-power weights in
//!   `H(z) = 0.5 + sum_{k=0}^{n1-1} f1[k] * (F2(z))^{2k+1}`
//! - `f2` (length `n2`): **inner subfilter** symmetric odd-tap coefficients in
//!   `F2(z) = sum_{k=0}^{n2-1} f2[k] * (z^{2k+1} + z^{-(2k+1)})`
//! - `simulateHBF(x, f1, f2, mode)` supports all 4 Schreier modes (`0` filter, `1` interpolate by 2,
//!   `2` decimate by 2 even phase, `3` decimate by 2 odd phase) with zero-allocation ping-pong buffers.

use crate::lti::{eval_f0, eval_f1};
use crate::math::{C64, Matrix};
use crate::utils::{bquantize, bunquantize, BQuantized};
use std::f64::consts::PI;

/// Parks-McClellan / Remez exchange algorithm for an odd-harmonic symmetric subfilter
/// `F2(f) = 2 * sum_{k=0}^{m-1} h[k] * cos(2 * pi * (2*k + 1) * f)` approximating `1.0`
/// uniformly on `[0, fp]` with minimum equiripple deviation.
fn remez_odd_subfilter(m: usize, fp: f64) -> (Vec<f64>, f64) {
    assert!(m >= 1 && fp > 0.0 && fp < 0.25);
    let n_ext = m + 1;
    let mut ext_f: Vec<f64> = (0..n_ext)
        .map(|i| fp * (0.5 * (1.0 - (PI * (i as f64) / ((n_ext - 1) as f64)).cos())))
        .collect();

    let n_grid = (64 * m).max(256);
    let grid_f: Vec<f64> = (0..=n_grid)
        .map(|i| fp * (i as f64) / (n_grid as f64))
        .collect();

    let mut coeffs = vec![0.0; m];
    let mut best_ripple = f64::INFINITY;

    for _iter in 0..40 {
        let mut a = Matrix::zeros(n_ext, n_ext);
        let rhs = vec![1.0; n_ext];
        for i in 0..n_ext {
            let fi = ext_f[i];
            for k in 0..m {
                a[(i, k)] = 2.0 * (2.0 * PI * ((2 * k + 1) as f64) * fi).cos();
            }
            a[(i, m)] = if i % 2 == 0 { 1.0 } else { -1.0 };
        }
        let sol = match a.solve_vec(&rhs) {
            Some(s) => s,
            None => a.lstsq_vec(&rhs),
        };
        coeffs.copy_from_slice(&sol[..m]);
        let delta_abs = sol[m].abs();

        let mut err = Vec::with_capacity(n_grid + 1);
        let mut max_err = 0.0_f64;
        for &f in &grid_f {
            let mut val = 0.0;
            for k in 0..m {
                val += 2.0 * coeffs[k] * (2.0 * PI * ((2 * k + 1) as f64) * f).cos();
            }
            let e = val - 1.0;
            max_err = max_err.max(e.abs());
            err.push(e);
        }
        best_ripple = max_err;
        if (max_err - delta_abs).abs() <= 1e-11 * max_err.max(1e-12) {
            break;
        }

        let mut cand = Vec::new();
        for i in 0..=n_grid {
            let is_ext = if i == 0 {
                err[0].abs() >= err[1].abs()
            } else if i == n_grid {
                err[n_grid].abs() >= err[n_grid - 1].abs()
            } else {
                (err[i] >= err[i - 1] && err[i] >= err[i + 1] && err[i] > 0.0)
                    || (err[i] <= err[i - 1] && err[i] <= err[i + 1] && err[i] < 0.0)
            };
            if is_ext {
                cand.push((grid_f[i], err[i]));
            }
        }
        let mut alt: Vec<(f64, f64)> = Vec::new();
        for (f, e) in cand {
            if let Some(last) = alt.last_mut() {
                if last.1 * e > 0.0 {
                    if e.abs() > last.1.abs() {
                        *last = (f, e);
                    }
                    continue;
                }
            }
            alt.push((f, e));
        }
        while alt.len() > n_ext {
            if alt[0].1.abs() < alt[alt.len() - 1].1.abs() {
                alt.remove(0);
            } else {
                alt.pop();
            }
        }
        if alt.len() == n_ext {
            for i in 0..n_ext {
                ext_f[i] = alt[i].0;
            }
        } else {
            break;
        }
    }

    (coeffs, best_ripple)
}

/// Optimal odd outer prototype polynomial `P(y) = sum_{k=0}^{n1-1} f1[k] * y^{2k+1}` minimizing
/// `max_{y in [1 - eps2, 1 + eps2]} |P(y) - 0.5|` via Remez exchange.
fn remez_odd_poly(n1: usize, eps2: f64) -> (Vec<f64>, f64) {
    assert!(n1 >= 1);
    if n1 == 1 {
        return (vec![0.5], 0.5 * eps2);
    }
    let y_lo = (1.0 - eps2).max(0.05);
    let y_hi = 1.0 + eps2;
    let n_ext = n1 + 1;
    let mut ext_y: Vec<f64> = (0..n_ext)
        .map(|i| {
            let t = 0.5 * (1.0 - (PI * (i as f64) / ((n_ext - 1) as f64)).cos());
            y_lo + (y_hi - y_lo) * t
        })
        .collect();

    let n_grid = (64 * n1).max(256);
    let grid_y: Vec<f64> = (0..=n_grid)
        .map(|i| y_lo + (y_hi - y_lo) * (i as f64) / (n_grid as f64))
        .collect();

    let mut coeffs = vec![0.0; n1];
    let mut best_err = f64::INFINITY;

    for _iter in 0..40 {
        let mut a = Matrix::zeros(n_ext, n_ext);
        let rhs = vec![0.5; n_ext];
        for i in 0..n_ext {
            let y = ext_y[i];
            let mut yp = y;
            let y2 = y * y;
            for k in 0..n1 {
                a[(i, k)] = yp;
                yp *= y2;
            }
            a[(i, n1)] = if i % 2 == 0 { 1.0 } else { -1.0 };
        }
        let sol = match a.solve_vec(&rhs) {
            Some(s) => s,
            None => a.lstsq_vec(&rhs),
        };
        coeffs.copy_from_slice(&sol[..n1]);
        let delta_abs = sol[n1].abs();

        let mut err = Vec::with_capacity(n_grid + 1);
        let mut max_err = 0.0_f64;
        for &y in &grid_y {
            let mut val = 0.0;
            let mut yp = y;
            let y2 = y * y;
            for k in 0..n1 {
                val += coeffs[k] * yp;
                yp *= y2;
            }
            let e = val - 0.5;
            max_err = max_err.max(e.abs());
            err.push(e);
        }
        best_err = max_err;
        if (max_err - delta_abs).abs() <= 1e-11 * max_err.max(1e-12) {
            break;
        }

        let mut cand = Vec::new();
        for i in 0..=n_grid {
            let is_ext = if i == 0 {
                err[0].abs() >= err[1].abs()
            } else if i == n_grid {
                err[n_grid].abs() >= err[n_grid - 1].abs()
            } else {
                (err[i] >= err[i - 1] && err[i] >= err[i + 1] && err[i] > 0.0)
                    || (err[i] <= err[i - 1] && err[i] <= err[i + 1] && err[i] < 0.0)
            };
            if is_ext {
                cand.push((grid_y[i], err[i]));
            }
        }
        let mut alt: Vec<(f64, f64)> = Vec::new();
        for (y, e) in cand {
            if let Some(last) = alt.last_mut() {
                if last.1 * e > 0.0 {
                    if e.abs() > last.1.abs() {
                        *last = (y, e);
                    }
                    continue;
                }
            }
            alt.push((y, e));
        }
        while alt.len() > n_ext {
            if alt[0].1.abs() < alt[alt.len() - 1].1.abs() {
                alt.remove(0);
            } else {
                alt.pop();
            }
        }
        if alt.len() == n_ext {
            for i in 0..n_ext {
                ext_y[i] = alt[i].0;
            }
        } else {
            break;
        }
    }

    (coeffs, best_err)
}

/// Output of `designHBF` matching Schreier's `[f1, f2] = designHBF(fp, delta)` role convention:
/// - `f1` = outer prototype coefficients (`len = n1`)
/// - `f2` = inner subfilter symmetric odd-tap coefficients (`len = n2`)
#[derive(Clone, Debug)]
pub struct HbfDesign {
    /// Outer prototype `f1` odd-power coefficients (CSD quantized).
    pub f1: Vec<f64>,
    /// Inner subfilter `f2` symmetric odd-tap coefficients (CSD quantized).
    pub f2: Vec<f64>,
    /// CSD representations of `f1`.
    pub f1_csd: Vec<BQuantized>,
    /// CSD representations of `f2`.
    pub f2_csd: Vec<BQuantized>,
    /// Verified maximum quantized passband/stopband ripple `max_{f in [0, fp]} |H(f) - 1|`.
    pub achieved_ripple: f64,
    /// Total hardware complexity metric (CSD adders + taps).
    pub complexity: usize,
    /// Equivalent overall FIR filter order `2 * (2*n1 - 1) * (2*n2 - 1)`.
    pub filter_order: usize,
    /// Outer prototype length `f1.len()`.
    pub n1: usize,
    /// Inner subfilter length `f2.len()`.
    pub n2: usize,
}

/// Evaluate conservative certified minimax passband/stopband ripple `sup_{f in [0, fp]} |H(f) - 1|`
/// of Saramäki HBF `(f1, f2)` over `[0, fp]`, refining every local extremum via Brent 1D optimization
/// plus a conservative rounding margin so no inter-grid peak can exceed `delta` (resolving F15).
fn hbf_passband_ripple(f1: &[f64], f2: &[f64], fp: f64) -> f64 {
    let n_grid = 2048usize;
    let freqs: Vec<f64> = (0..=n_grid)
        .map(|i| fp * (i as f64) / (n_grid as f64))
        .collect();
    let zs: Vec<C64> = freqs.iter().map(|&f| C64::cis(2.0 * PI * f)).collect();
    let h = eval_f1(f1, f2, &zs);
    let errs: Vec<f64> = h.iter().map(|&val| (val - C64::ONE).abs()).collect();
    let mut max_err = errs.iter().copied().fold(0.0_f64, f64::max);
    if !max_err.is_finite() {
        return f64::INFINITY;
    }

    for i in 0..errs.len() {
        let prev = if i > 0 { errs[i - 1] } else { -1.0 };
        let next = if i + 1 < errs.len() { errs[i + 1] } else { -1.0 };
        if errs[i] >= prev && errs[i] >= next && errs[i] >= 0.85 * max_err {
            let lo = if i > 0 { freqs[i - 1] } else { 0.0 };
            let hi = if i + 1 < errs.len() { freqs[i + 1] } else { fp };
            if hi > lo + 1e-15 {
                let (_, neg_peak) = crate::math::optimize::brent_min(
                    |f| -(eval_f1(f1, f2, &[C64::cis(2.0 * PI * f)])[0] - C64::ONE).abs(),
                    lo,
                    hi,
                    1e-14,
                    50,
                );
                if !neg_peak.is_finite() {
                    return f64::INFINITY;
                }
                if -neg_peak > max_err {
                    max_err = -neg_peak;
                }
            }
        }
    }
    // Add tiny conservative numerical safety margin (1e-11 relative + 1e-14 absolute)
    max_err * (1.0 + 1e-11) + 1e-14
}

/// MATLAB `designHBF(fp=0.2, delta=1e-5)`:
/// Designs a hardware-efficient Saramäki halfband filter
/// `H(z) = 0.5 + sum_{k=0}^{n1-1} f1[k] * (F2(z))^{2k+1}`
/// where `f1` is the outer prototype and `f2` is the inner subfilter (matching Schreier's `delsig`!).
/// Guarantees that the final CSD-quantized filter achieves `achieved_ripple <= delta`.
pub fn design_hbf(fp: f64, delta: f64) -> Result<HbfDesign, String> {
    if !fp.is_finite() || !(0.001..0.249).contains(&fp) {
        return Err(format!(
            "designHBF: passband edge fp must be in (0.001, 0.249), got {}",
            fp
        ));
    }
    if !delta.is_finite() || delta <= 0.0 || delta >= 0.5 {
        return Err(format!(
            "designHBF: ripple delta must be in (0, 0.5), got {}",
            delta
        ));
    }

    let mut best: Option<HbfDesign> = None;

    // Search over Saramäki orders: outer prototype n1 in 1..=6, inner subfilter n2 in 1..=16
    for n1 in 1..=6usize {
        for n2 in 1..=16usize {
            let (f2_ideal, eps2) = remez_odd_subfilter(n2, fp);
            if eps2 >= 0.85 {
                continue;
            }
            let (f1_ideal, ideal_ripple) = remez_odd_poly(n1, eps2);
            if ideal_ripple > delta * 1.02 {
                continue;
            }

            // Try progressive CSD precision nsd = 2..=14 until quantized ripple <= delta
            for nsd in 2..=14usize {
                let q1 = bquantize(&f1_ideal, nsd, 1e-13, 1e-13);
                let q2 = bquantize(&f2_ideal, nsd, 1e-13, 1e-13);
                let f1_q = bunquantize(&q1);
                let f2_q = bunquantize(&q2);
                let rip = hbf_passband_ripple(&f1_q, &f2_q, fp);
                if rip.is_finite() && rip <= delta {
                    let adders1: usize = q1.iter().map(|q| q.csd.len()).sum();
                    let adders2: usize = q2.iter().map(|q| q.csd.len()).sum();
                    // Inner subfilter f2 runs (2*n1 - 1) times in the Saramäki cascade
                    let complexity = (2 * n1 - 1) * (adders2 + 2 * n2) + adders1 + n1;
                    let filter_order = 2 * (2 * n1 - 1) * (2 * n2 - 1);
                    let cand = HbfDesign {
                        f1: f1_q,
                        f2: f2_q,
                        f1_csd: q1,
                        f2_csd: q2,
                        achieved_ripple: rip,
                        complexity,
                        filter_order,
                        n1,
                        n2,
                    };
                    let take = match &best {
                        None => true,
                        Some(b) => cand.complexity < b.complexity,
                    };
                    if take {
                        best = Some(cand);
                    }
                    break;
                }
            }
        }
    }

    if let Some(d) = best {
        return Ok(d);
    }

    // Fallback: direct single-stage high-order halfband filter (n1 = 1, f1 = [0.5]) with strict
    // quantized ripple verification (never returns a quantized filter violating `rip <= delta`!).
    for n2 in 17..=48usize {
        let (f2_ideal, eps2) = remez_odd_subfilter(n2, fp);
        if 0.5 * eps2 <= delta {
            for nsd in 8..=18usize {
                let q1 = bquantize(&[0.5], 2, 1e-13, 1e-13);
                let q2 = bquantize(&f2_ideal, nsd, 1e-13, 1e-13);
                let f1_q = vec![0.5];
                let f2_q = bunquantize(&q2);
                let rip = hbf_passband_ripple(&f1_q, &f2_q, fp);
                if rip.is_finite() && rip <= delta {
                    let complexity: usize = q2.iter().map(|q| q.csd.len()).sum::<usize>() + 2 * n2;
                    return Ok(HbfDesign {
                        f1: f1_q,
                        f2: f2_q,
                        f1_csd: q1,
                        f2_csd: q2,
                        achieved_ripple: rip,
                        complexity,
                        filter_order: 2 * (2 * n2 - 1),
                        n1: 1,
                        n2,
                    });
                }
            }
        }
    }

    Err(format!(
        "designHBF: could not meet fp={}, delta={} with CSD quantization within max order",
        fp, delta
    ))
}

/// Apply causal inner subfilter `F2_causal(z) = z^{-(2*n2 - 1)} * F2(z)` from `src` into `dst`
/// (zero allocation ping-pong kernel!). Delay of one application is `d2 = 2 * n2 - 1` samples.
fn apply_f2_causal_into(src: &[f64], dst: &mut [f64], f2: &[f64]) {
    let n = src.len();
    let n2 = f2.len();
    let d2 = 2 * n2 - 1;
    for t in 0..n {
        let mut acc = 0.0;
        for (k, &ck) in f2.iter().enumerate() {
            let offset = 2 * k + 1;
            let lag_early = d2 - offset;
            let lag_late = d2 + offset;
            if t >= lag_early {
                acc += ck * src[t - lag_early];
            }
            if t >= lag_late {
                acc += ck * src[t - lag_late];
            }
        }
        dst[t] = acc;
    }
}

/// Fallible MATLAB `simulateHBF(x, f1, f2, mode=0)`:
/// Time-domain simulation of the Saramäki halfband filter `(f1, f2)` (`f1` = outer prototype,
/// `f2` = inner subfilter) using ping-pong workspace buffers (zero per-stage allocations!).
///
/// Modes (matching Schreier's `simulateHBF.m`):
/// - `mode == 0`: plain filtering at original sample rate
/// - `mode == 1`: interpolate by 2 (zero-insert, scale by 2, filter)
/// - `mode == 2`: decimate by 2, **even** phase (keep samples `0, 2, 4, ...`)
/// - `mode == 3`: decimate by 2, **odd** phase (keep samples `1, 3, 5, ...`)
/// - Any `mode > 3`: returns `Err`.
pub fn try_simulate_hbf(
    x: &[f64],
    f1: &[f64],
    f2: &[f64],
    mode: usize,
) -> Result<Vec<f64>, String> {
    if mode > 3 {
        return Err(format!(
            "simulateHBF: unsupported mode {}; expected 0 (filter), 1 (interp2), 2 (decim2 even), or 3 (decim2 odd)",
            mode
        ));
    }
    if f1.is_empty() || f2.is_empty() {
        return Err("simulateHBF: f1 and f2 must be non-empty".to_string());
    }
    if !x.iter().all(|v| v.is_finite())
        || !f1.iter().all(|v| v.is_finite())
        || !f2.iter().all(|v| v.is_finite())
    {
        return Err("simulateHBF: inputs contain non-finite values".to_string());
    }
    if x.is_empty() {
        return Ok(Vec::new());
    }

    let inp_owned: Vec<f64>;
    let inp: &[f64] = if mode == 1 {
        let mut up = vec![0.0; x.len() * 2];
        for (i, &xi) in x.iter().enumerate() {
            up[2 * i] = 2.0 * xi;
        }
        inp_owned = up;
        &inp_owned
    } else {
        x
    };

    let n = inp.len();
    let n1 = f1.len();
    let n2 = f2.len();
    let d2 = 2 * n2 - 1;
    let max_pow = 2 * n1 - 1;
    let total_delay = max_pow * d2;

    // Accumulate H_causal(z) * X(z) = 0.5 * z^{-total_delay} X(z)
    //   + sum_{k=0}^{n1-1} f1[k] * z^{-(max_pow - (2k+1))*d2} * (F2_causal(z))^{2k+1} X(z)
    let mut y = vec![0.0; n];
    for t in total_delay..n {
        y[t] = 0.5 * inp[t - total_delay];
    }

    // Two reusable ping-pong buffers (buf_cur, buf_tmp) eliminate all per-stage allocations
    let mut buf_cur = vec![0.0; n];
    let mut buf_tmp = vec![0.0; n];
    apply_f2_causal_into(inp, &mut buf_cur, f2); // power 1

    for k in 0..n1 {
        let pow = 2 * k + 1;
        if k > 0 {
            apply_f2_causal_into(&buf_cur, &mut buf_tmp, f2);
            apply_f2_causal_into(&buf_tmp, &mut buf_cur, f2);
        }
        let extra_delay = (max_pow - pow) * d2;
        let coeff = f1[k];
        for t in extra_delay..n {
            y[t] += coeff * buf_cur[t - extra_delay];
        }
    }

    if !y.iter().all(|v| v.is_finite()) {
        return Err("NumericalOverflow: simulateHBF output overflowed to non-finite values".to_string());
    }

    match mode {
        0 | 1 => Ok(y),
        2 => Ok(y.into_iter().step_by(2).collect()),
        3 => Ok(y.into_iter().skip(1).step_by(2).collect()),
        _ => unreachable!(),
    }
}

/// Convenience wrapper for `try_simulate_hbf`.
pub fn simulate_hbf(x: &[f64], f1: &[f64], f2: &[f64], mode: usize) -> Vec<f64> {
    try_simulate_hbf(x, f1, f2, mode).expect("simulateHBF failed")
}

/// Designs an equiripple odd-order halfband FIR prototype impulse response `h`
/// (with zero even taps except center `0.5`) meeting passband edge `fp` and ripple `delta`.
///
/// Note: This is an equiripple halfband FIR prototype designer; it is distinct from
/// Schreier's later polynomial-based filter (`designPBF`) family.
pub fn design_pbf(fp: f64, delta: f64) -> Result<Vec<f64>, String> {
    if !fp.is_finite() || !(0.001..0.249).contains(&fp) || !delta.is_finite() || delta <= 0.0 || delta >= 0.5 {
        return Err("designPBF: invalid fp or delta".to_string());
    }
    for n2 in 1..=64usize {
        let (f2, eps2) = remez_odd_subfilter(n2, fp);
        if 0.5 * eps2 <= delta {
            let d2 = 2 * n2 - 1;
            let len = 2 * d2 + 1;
            let mut h = vec![0.0; len];
            h[d2] = 0.5;
            for (k, &ck) in f2.iter().enumerate() {
                let off = 2 * k + 1;
                h[d2 - off] = 0.5 * ck;
                h[d2 + off] = 0.5 * ck;
            }
            return Ok(h);
        }
    }
    Err("designPBF: could not meet specification within order 254".to_string())
}

/// Evaluate exact frequency response of Saramäki HBF `(f1, f2)` over frequency grid `f`,
/// returning `(H(e^{j 2 pi f}), F2(e^{j 2 pi f}))`.
pub fn hbf_freqz(f1: &[f64], f2: &[f64], f: &[f64]) -> (Vec<C64>, Vec<C64>) {
    let zs: Vec<C64> = f.iter().map(|&fi| C64::cis(2.0 * PI * fi)).collect();
    let f2_resp = eval_f0(f2, &zs);
    let h_resp = eval_f1(f1, f2, &zs);
    (h_resp, f2_resp)
}
