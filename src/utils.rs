// SPDX-License-Identifier: MPL-2.0
//! Core Delta-Sigma Toolbox utility functions matching Richard Schreier's MATLAB `delsig`.
//!
//! Includes:
//! - Decibel conversions: `dbv`, `dbp`, `dbm`, `undbv`, `undbp`, `undbm`
//! - Quantization & binary/CSD quantization: `ds_quantize`, `bquantize`, `bunquantize`, `sgn`
//! - Windowing, frequency grids, & band edges: `ds_hann`, `ds_f1f2`, `ds_freq`, `ds_optzeros`
//! - Thermometer encoding, formatting, filtering, & statistics: `ds_therm`, `ds_order_string`, `ds_filt`, `uvar`, `rms`
//! - Spectral smoothing & SNR: `logsmooth`, `bplogsmooth`, `circ_smooth`, `calculate_snr`, `peak_snr`

use crate::math::special::gauss_legendre;
use crate::math::C64;
use std::f64::consts::PI;

// ============================================================================
// Decibel conversions
// ============================================================================

/// Voltage/amplitude ratio to dB: `20 * log10(|x|)`.
#[inline]
pub fn dbv(x: f64) -> f64 {
    let ax = x.abs();
    if ax <= 0.0 {
        f64::NEG_INFINITY
    } else {
        20.0 * ax.log10()
    }
}

/// Complex amplitude to dB: `20 * log10(|z|)`.
#[inline]
pub fn dbv_c(z: C64) -> f64 {
    dbv(z.abs())
}

/// Power ratio to dB: `10 * log10(|x|)`.
#[inline]
pub fn dbp(x: f64) -> f64 {
    let ax = x.abs();
    if ax <= 0.0 {
        f64::NEG_INFINITY
    } else {
        10.0 * ax.log10()
    }
}

/// RMS voltage `v` across load `r` (default 50 ohm) to dBm (dB relative to 1 mW).
#[inline]
pub fn dbm(v: f64, r: f64) -> f64 {
    dbp(v * v / (r * 1e-3))
}

/// Inverse of `dbv`: `10^(x / 20)`.
#[inline]
pub fn undbv(x: f64) -> f64 {
    10.0_f64.powf(x / 20.0)
}

/// Inverse of `dbp`: `10^(x / 10)`.
#[inline]
pub fn undbp(x: f64) -> f64 {
    10.0_f64.powf(x / 10.0)
}

/// Inverse of `dbm`: RMS voltage corresponding to `x` dBm across `r` ohms (default 50).
#[inline]
pub fn undbm(x: f64, r: f64) -> f64 {
    (r * 1e-3 * undbp(x)).sqrt()
}

// ============================================================================
// Sign, Quantization, CSD Coefficient Quantization
// ============================================================================

/// Schreier's sign function `sgn(x)`: returns `+1.0` if `x >= 0.0`, else `-1.0`.
#[inline]
pub fn sgn(x: f64) -> f64 {
    if x >= 0.0 { 1.0 } else { -1.0 }
}

/// Schreier's `ds_quantize(y, n=2)`:
/// Multi-level uniform quantizer with `n` levels spaced by 2:
/// - Even `n` (mid-rise): output in `{-(n-1), -(n-3), ..., -1, +1, ..., +(n-1)}`
/// - Odd `n` (mid-tread): output in `{-(n-1), ..., -2, 0, +2, ..., +(n-1)}`
#[inline]
pub fn ds_quantize_scalar(y: f64, n: usize) -> f64 {
    if n <= 1 {
        return 0.0;
    }
    let lim = (n - 1) as f64;
    let v = if n % 2 == 0 {
        2.0 * (0.5 * y).floor() + 1.0
    } else {
        2.0 * (0.5 * (y + 1.0)).floor()
    };
    v.clamp(-lim, lim)
}

/// Vectorized `ds_quantize(y, n)`.
pub fn ds_quantize(y: &[f64], n: usize) -> Vec<f64> {
    y.iter().map(|&yi| ds_quantize_scalar(yi, n)).collect()
}

/// Canonical Signed Digit (CSD) / binary-weighted quantized value (matches `bquantize` struct).
#[derive(Clone, Debug)]
pub struct BQuantized {
    pub val: f64,
    pub csd: Vec<(i32, i8)>, // (exponent p, sign +-1) meaning sum sign * 2^p
}

/// MATLAB `bquantize(x, nsd=3, abstol=eps, reltol=10*eps)`:
/// Quantizes each number in `x` to a sum of at most `nsd` signed powers of two (CSD representation).
pub fn bquantize(x: &[f64], nsd: usize, abstol: f64, reltol: f64) -> Vec<BQuantized> {
    x.iter()
        .map(|&xi| bquantize_scalar(xi, nsd, abstol, reltol))
        .collect()
}

/// Maximum meaningful signed digits in IEEE-754 `f64` CSD quantization (prevents capacity-overflow panics on huge `nsd`, F03).
pub const MAX_CSD_NSD: usize = 64;

pub fn bquantize_scalar(x: f64, nsd: usize, abstol: f64, reltol: f64) -> BQuantized {
    if x == 0.0 || !x.is_finite() || nsd == 0 {
        return BQuantized {
            val: 0.0,
            csd: Vec::new(),
        };
    }
    let nsd_cap = nsd.min(MAX_CSD_NSD);
    let mut rem = x;
    let mut val = 0.0;
    let mut csd = Vec::with_capacity(nsd_cap);
    let tol = abstol.max(reltol * x.abs());

    for _ in 0..nsd_cap {
        if rem.abs() <= tol {
            break;
        }
        let sign: i8 = if rem >= 0.0 { 1 } else { -1 };
        let abs_rem = rem.abs();
        // Nearest power of 2 in log2 space: round(log2(|rem|)) is optimal when |rem| in [2/3, 4/3]*2^p
        let p_floor = abs_rem.log2().floor() as i32;
        let low = 2.0_f64.powi(p_floor);
        let high = 2.0_f64.powi(p_floor + 1);
        let p = if (high - abs_rem) < (abs_rem - low) {
            p_floor + 1
        } else {
            p_floor
        };
        let term = (sign as f64) * 2.0_f64.powi(p);
        val += term;
        rem -= term;
        csd.push((p, sign));
    }
    BQuantized { val, csd }
}

/// MATLAB `bunquantize(q)`: recovers floating-point values from `bquantize` output.
pub fn bunquantize(q: &[BQuantized]) -> Vec<f64> {
    q.iter()
        .map(|qi| {
            qi.csd
                .iter()
                .map(|&(p, s)| (s as f64) * 2.0_f64.powi(p))
                .sum()
        })
        .collect()
}

// ============================================================================
// Windows, Frequency Grids, Band Edges, Optimal Zeros
// ============================================================================

/// MATLAB `ds_hann(n)`: periodic Hann window `0.5 * (1 - cos(2 * pi * k / n))` for `k = 0..n`.
pub fn ds_hann(n: usize) -> Vec<f64> {
    if n == 0 {
        return Vec::new();
    }
    let factor = 2.0 * PI / (n as f64);
    (0..n)
        .map(|k| 0.5 * (1.0 - (factor * (k as f64)).cos()))
        .collect()
}

/// MATLAB `ds_f1f2(OSR=64, f0=0, complex_flag=false)`:
/// Returns `(f1, f2)` normalized passband edges.
pub fn ds_f1f2(osr: f64, f0: f64, complex_flag: bool) -> (f64, f64) {
    if complex_flag {
        (f0 - 0.5 / osr, f0 + 0.5 / osr)
    } else if f0 != 0.0 {
        (f0 - 0.25 / osr, f0 + 0.25 / osr)
    } else {
        (0.0, 0.5 / osr)
    }
}

/// MATLAB `ds_freq(osr=64, f0=0, quadrature=false)`:
/// Generates a frequency vector dense in the signal band and smoothly spaced out-of-band.
pub fn ds_freq(osr: f64, f0: f64, quadrature: bool) -> Vec<f64> {
    let f_min = if quadrature { -0.5 } else { 0.0 };
    let f_max = 0.5;
    let (f1, f2) = ds_f1f2(osr, f0, quadrature);
    let f1 = f1.max(f_min);
    let f2 = f2.min(f_max);
    let mut freqs = Vec::with_capacity(256);

    if f1 > f_min {
        let n_low = 40usize;
        for i in 0..n_low {
            freqs.push(f_min + (f1 - f_min) * (i as f64) / (n_low as f64));
        }
    }
    let n_in = 100usize;
    for i in 0..=n_in {
        freqs.push(f1 + (f2 - f1) * (i as f64) / (n_in as f64));
    }
    if f2 < f_max {
        let n_hi = 100usize;
        for i in 1..=n_hi {
            freqs.push(f2 + (f_max - f2) * (i as f64) / (n_hi as f64));
        }
    }
    freqs
}

/// MATLAB `ds_optzeros(n, opt=1)`:
/// Returns optimal normalized zero frequencies in `[-1, 1]` that minimize in-band noise power
/// `\int_{-1}^{1} |\prod (x - z_i)|^2 dx`.
///
/// Matches Richard Schreier's exact `ds_optzeros.m` odd/even convention:
/// - `opt == 0`: all zeros at 0.
/// - `opt == 1` (default): exact roots of the `n`-th Legendre polynomial `P_n(x)`.
/// - `opt == 2`: for **even** `n >= 2`, forces 2 zeros at 0 and optimally places the remaining
///   `n - 2` zeros (exact Golub-Welsch Jacobi roots for weight `x^4` on `[-1, 1]`); for **odd**
///   `n`, identical to `opt == 1` (which already places 1 zero at 0, e.g., `n=3 -> [0, ±sqrt(3/5)]`!).
pub fn ds_optzeros(n: usize, opt: usize) -> Vec<f64> {
    if n == 0 {
        return Vec::new();
    }
    if opt == 0 {
        return vec![0.0; n];
    }
    if opt == 1 || n <= 1 || (opt == 2 && n % 2 == 1) {
        let (nodes, _) = gauss_legendre(n);
        return nodes;
    }
    if opt == 2 {
        // Even n >= 2: force 2 zeros at DC and optimize the remaining n - 2 zeros
        // with weight x^4 on [-1, 1] via Golub-Welsch Jacobi P_k^{(0, 3/2)}(2*x^2 - 1).
        let m = 2usize;
        let rem = n - m;
        let mut zeros = vec![0.0; m];
        if rem > 0 {
            let k_deg = rem / 2;
            let beta = 1.5_f64;
            let mut jac = crate::math::Matrix::zeros(k_deg, k_deg);
            for i in 0..k_deg {
                let id = i as f64;
                let denom_a = (2.0 * id + beta) * (2.0 * id + beta + 2.0);
                jac[(i, i)] = if denom_a.abs() < 1e-15 {
                    0.0
                } else {
                    (beta * beta) / denom_a
                };
                if i + 1 < k_deg {
                    let j = (i + 1) as f64;
                    let num_b = 4.0 * j * j * (j + beta) * (j + beta);
                    let den_b =
                        (2.0 * j + beta) * (2.0 * j + beta) * ((2.0 * j + beta) * (2.0 * j + beta) - 1.0);
                    let off = (num_b / den_b).sqrt();
                    jac[(i, i + 1)] = off;
                    jac[(i + 1, i)] = off;
                }
            }
            let eigs = jac.eigvals();
            for e in eigs {
                let t = (0.5 * (e.re + 1.0)).clamp(0.0, 1.0);
                let x = t.sqrt();
                zeros.push(-x);
                zeros.push(x);
            }
        }
        zeros.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        return zeros;
    }
    let mut z: Vec<f64> = (0..n)
        .map(|k| (PI * (2 * k + 1) as f64 / (2 * n) as f64).cos())
        .collect();
    z.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    z
}

// ============================================================================
// Thermometer Coding, Ordering Strings, Filtering, Statistics
// ============================================================================

/// MATLAB `ds_therm(sv, m)`:
/// Converts an integer vector `sv` (each entry in `0..=m`) into an `m x N` thermometer matrix
/// stored row-major as `Vec<Vec<i8>>` (element `i` is `1` if `i < sv[t]`, else `0`).
pub fn ds_therm(sv: &[i32], m: usize) -> Vec<Vec<i8>> {
    let n = sv.len();
    let mut out = vec![vec![0i8; n]; m];
    for (t, &val) in sv.iter().enumerate() {
        let count = (val.clamp(0, m as i32)) as usize;
        for row in out.iter_mut().take(count) {
            row[t] = 1;
        }
    }
    out
}

/// MATLAB `ds_orderString(order, f0=0)`: human-readable modulator order description.
pub fn ds_order_string(order: usize, f0: f64) -> String {
    let suffix = match order % 100 {
        11 | 12 | 13 => "th",
        _ => match order % 10 {
            1 => "st",
            2 => "nd",
            3 => "rd",
            _ => "th",
        },
    };
    if f0 == 0.0 {
        format!("{}{}-order lowpass", order, suffix)
    } else {
        format!("{}{}-order bandpass (f0={:.4})", order, suffix, f0)
    }
}

/// MATLAB `ds_filt(b, a, x)` / `filter(b, a, x)`:
/// Direct Form II Transposed IIR/FIR digital filter.
pub fn ds_filt(b: &[f64], a: &[f64], x: &[f64]) -> Vec<f64> {
    assert!(!a.is_empty() && a[0] != 0.0, "ds_filt: a[0] must be non-zero");
    let a0 = a[0];
    let nb = b.len();
    let na = a.len();
    let n_ord = nb.max(na);
    let mut bn = vec![0.0; n_ord];
    let mut an = vec![0.0; n_ord];
    for i in 0..nb {
        bn[i] = b[i] / a0;
    }
    for i in 0..na {
        an[i] = a[i] / a0;
    }
    let mut z = vec![0.0; n_ord];
    let mut y = Vec::with_capacity(x.len());
    for &xi in x {
        let yi = bn[0] * xi + z[0];
        for i in 1..n_ord {
            z[i - 1] = bn[i] * xi + z[i] - an[i] * yi;
        }
        if n_ord > 0 {
            z[n_ord - 1] = 0.0;
        }
        y.push(yi);
    }
    y
}

/// Root-mean-square value of a vector.
pub fn rms(x: &[f64]) -> f64 {
    if x.is_empty() {
        return 0.0;
    }
    (x.iter().map(|v| v * v).sum::<f64>() / (x.len() as f64)).sqrt()
}

/// MATLAB `uvar(x)` helper: sample variance of a vector.
pub fn uvar(x: &[f64]) -> f64 {
    if x.len() <= 1 {
        return 0.0;
    }
    let mean = x.iter().sum::<f64>() / (x.len() as f64);
    x.iter().map(|v| (v - mean) * (v - mean)).sum::<f64>() / (x.len() as f64)
}

// ============================================================================
// Spectral Smoothing & SNR Calculation
// ============================================================================

/// MATLAB `logsmooth(X, inBin, nbin=8, n=3)`:
/// Smooths a one-sided FFT spectrum `X` (length `N/2 + 1` or `N`) for clean log-frequency plotting.
/// Preserves exact unsmoothed bins around the signal tone `in_bin` (`in_bin - n ..= in_bin + n`)
/// and averages high-frequency bins over geometrically growing bandwidths.
/// Returns `(f_smooth, p_db_smooth)`.
pub fn logsmooth(x: &[C64], in_bin: usize, nbin: usize, n_sig: usize) -> (Vec<f64>, Vec<f64>) {
    let n_total = x.len();
    if n_total < 4 {
        return (Vec::new(), Vec::new());
    }
    let n_half = n_total / 2;
    let mut f_out = Vec::new();
    let mut p_out = Vec::new();

    // Normalized power per bin
    let power = |k: usize| -> f64 { x[k].norm_sqr() };

    let mut i = 1usize;
    let bin_width_base = 1.0_f64;
    let mut step = bin_width_base;

    while i < n_half {
        let near_sig = i + (step as usize) + n_sig >= in_bin && i <= in_bin + n_sig + 1;
        if near_sig || i < nbin.max(4) {
            f_out.push((i as f64) / (n_total as f64));
            p_out.push(dbp(power(i)));
            i += 1;
        } else {
            let w = (step.round() as usize).max(1);
            let end = (i + w).min(n_half);
            let mut sum_p = 0.0;
            for k in i..end {
                sum_p += power(k);
            }
            let count = (end - i).max(1) as f64;
            let f_mid = 0.5 * ((i as f64) + ((end - 1) as f64)) / (n_total as f64);
            f_out.push(f_mid);
            p_out.push(dbp(sum_p / count));
            i = end;
            step *= 1.0 + 1.0 / (nbin.max(2) as f64);
        }
    }
    (f_out, p_out)
}

/// MATLAB `bplogsmooth(X, bin_f0, bin_bw, nbin=8)`:
/// Bandpass spectral smoother centered around `bin_f0` with finer resolution in-band.
pub fn bplogsmooth(x: &[C64], bin_f0: usize, bin_bw: usize, nbin: usize) -> (Vec<f64>, Vec<f64>) {
    let n_total = x.len();
    let n_half = n_total / 2;
    let mut f_out = Vec::new();
    let mut p_out = Vec::new();
    let lo = bin_f0.saturating_sub(bin_bw);
    let hi = (bin_f0 + bin_bw).min(n_half);

    // Below band: coarsened
    let mut i = 1usize;
    let step_oob = (n_half / (nbin.max(1) * 16)).max(1);
    while i < lo {
        let end = (i + step_oob).min(lo);
        let avg: f64 = (i..end).map(|k| x[k].norm_sqr()).sum::<f64>() / ((end - i) as f64);
        f_out.push(0.5 * ((i + end - 1) as f64) / (n_total as f64));
        p_out.push(dbp(avg));
        i = end;
    }
    // In-band: full resolution
    for k in lo..hi {
        f_out.push((k as f64) / (n_total as f64));
        p_out.push(dbp(x[k].norm_sqr()));
    }
    // Above band: coarsened
    i = hi;
    while i < n_half {
        let end = (i + step_oob).min(n_half);
        let avg: f64 = (i..end).map(|k| x[k].norm_sqr()).sum::<f64>() / ((end - i) as f64);
        f_out.push(0.5 * ((i + end - 1) as f64) / (n_total as f64));
        p_out.push(dbp(avg));
        i = end;
    }
    (f_out, p_out)
}

/// MATLAB `circ_smooth(x, n)`: circular periodic-Hann smoother of width `n` matching Schreier's
/// `ds_hann(n) / (n / 2)` kernel and circular convolution alignment (e.g. `circ_smooth([1,0,0,0], 2) == [1,0,0,0]`, F20).
pub fn circ_smooth(x: &[f64], n: usize) -> Vec<f64> {
    let len = x.len();
    if len == 0 || n <= 1 {
        return x.to_vec();
    }
    let h_raw = ds_hann(n);
    let w_sum: f64 = h_raw.iter().sum();
    let inv_w = if w_sum > 0.0 { 1.0 / w_sum } else { 1.0 / (n as f64) };
    let half = (n / 2) as isize;
    let len_i = len as isize;
    let mut out = vec![0.0; len];
    for i in 0..len {
        let mut s = 0.0;
        for (k, &wk) in h_raw.iter().enumerate() {
            let idx = (i as isize + half - k as isize).rem_euclid(len_i) as usize;
            s += wk * x[idx];
        }
        out[i] = s * inv_w;
    }
    out
}

/// MATLAB `calculateSNR(hwfft, f, nsig=1)`:
/// Estimates SNR in dB from the in-band portion `hwfft` of a Hann-windowed FFT,
/// where the input tone is located at 0-based index `f` within `hwfft`, and
/// `2*nsig + 1` bins centered at `f` belong to the signal (default `nsig = 1` for Hann window).
pub fn calculate_snr(hwfft: &[C64], f: usize, nsig: usize) -> f64 {
    let n = hwfft.len();
    if n == 0 || f >= n {
        return f64::NAN;
    }
    let lo = f.saturating_sub(nsig);
    let hi = (f + nsig).min(n - 1);
    let mut s_pow = 0.0;
    let mut n_pow = 0.0;
    for (i, &val) in hwfft.iter().enumerate() {
        let p = val.norm_sqr();
        if i >= lo && i <= hi {
            s_pow += p;
        } else {
            n_pow += p;
        }
    }
    if n_pow <= 0.0 {
        return f64::INFINITY;
    }
    dbp(s_pow / n_pow)
}

/// MATLAB `peakSNR(snr, amp)` helper: returns `(peak_snr_db, peak_amp_db)`.
pub fn peak_snr(snr: &[f64], amp: &[f64]) -> (f64, f64) {
    let mut best_snr = f64::NEG_INFINITY;
    let mut best_amp = f64::NAN;
    for (&s, &a) in snr.iter().zip(amp.iter()) {
        if s.is_finite() && s > best_snr {
            best_snr = s;
            best_amp = a;
        }
    }
    (best_snr, best_amp)
}
