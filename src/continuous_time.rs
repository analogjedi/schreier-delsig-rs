// SPDX-License-Identifier: MPL-2.0
//! Continuous-Time (CT) Delta-Sigma Modulator synthesis, pulse response computation,
//! exact CT-to-DT impulse-invariant mapping, and LC bandpass design matching
//! Richard Schreier's MATLAB Delta Sigma Toolbox (`delsig`).
//!
//! Includes:
//! - `try_pulse` / `pulse` (`pulse`) — exact sampled left-limit pulse response via overflow-safe matrix exponential
//! - `map_c_to_d` (`mapCtoD`) — exact CT-to-DT impulse-invariant mapping using Schreier's left-limit `y[n] = y_c(n^-)`
//! - `realize_ntf_ct` (`realizeNTF_ct`) — CT realizations (`FB`, `FF`, `FBD`, `FFD`, `FFR`) with ELD verification
//! - `design_lcbp` — continuous-time LC resonator bandpass modulator synthesis

use crate::lti::{assemble_abcd, imp_l1, try_partition_abcd, Zpk};
use crate::math::poly::cplxpair;
use crate::math::{C64, Matrix};
use crate::realization::try_calculate_tf;
use crate::synthesis::{synthesize_ntf, NtfOpt};
use std::f64::consts::PI;

/// Continuous-time modulator topology for `realizeNTF_ct`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CtTopology {
    FB,
    FF,
    FBD,
    FFD,
    FFR,
}

impl CtTopology {
    pub fn from_str(s: &str) -> Result<Self, String> {
        match s.trim().to_ascii_uppercase().as_str() {
            "FB" => Ok(CtTopology::FB),
            "FF" => Ok(CtTopology::FF),
            "FBD" => Ok(CtTopology::FBD),
            "FFD" => Ok(CtTopology::FFD),
            "FFR" => Ok(CtTopology::FFR),
            other => Err(format!(
                "Unknown CT topology '{}'. Expected one of: FB, FF, FBD, FFD, FFR",
                other
            )),
        }
    }
}

pub const MAX_CT_DELAY_STATES: usize = 256;

/// Overflow-safe, scale-invariant computation of `(Phi(tau), Gamma(tau))` where
/// `Phi(tau) = exp(A * tau)` and `Gamma(tau) = \int_0^tau exp(A * s) ds * B`
/// via `try_expm([[A, B], [0, 0]] * tau)`.
/// Never discards non-zero short durations `tau != 0.0` (resolving F14).
fn try_phi_gamma(a: &Matrix, b: &Matrix, tau: f64) -> Result<(Matrix, Matrix), String> {
    if !tau.is_finite() {
        return Err("phi_gamma: tau must be finite".to_string());
    }
    let n = a.rows;
    let m = b.cols;
    if tau == 0.0 {
        return Ok((Matrix::eye(n), Matrix::zeros(n, m)));
    }
    let mut aug = Matrix::zeros(n + m, n + m);
    for i in 0..n {
        for j in 0..n {
            aug[(i, j)] = a[(i, j)] * tau;
        }
        for j in 0..m {
            aug[(i, n + j)] = b[(i, j)] * tau;
        }
    }
    let e = aug.try_expm()?;
    let phi = e.submatrix(0, n, 0, n);
    let gamma = e.submatrix(0, n, n, n + m);
    Ok((phi, gamma))
}

/// Scale-invariant left-limit active check in normalized sample coordinates `u = t / dt`:
/// active iff `u1 < k <= u2` within floating-point rounding of `max(|u1|, |u2|, 1)` (resolving F14).
#[inline]
fn left_limit_active_norm(k_norm: f64, u1: f64, u2: f64) -> bool {
    let eps = 64.0 * f64::EPSILON * u1.abs().max(u2.abs()).max(1.0);
    k_norm > u1 + eps && k_norm <= u2 + eps
}

/// Fallible MATLAB `pulse(S, tp, dt=1.0, tfinal)`:
/// Computes the sampled pulse response of a continuous-time state-space system `(Ac, Bc, Cc, Dc)`
/// at times `t = 0, dt, 2*dt, ..., (n_samples - 1)*dt` using Schreier's left-limit convention
/// `y[k] = y_c((k*dt)^-)`, where input `j` is a unit rectangular pulse on `[tp[j].0, tp[j].1]`.
///
/// Scale-invariant in `(Ac, Bc, tp, dt)` (resolving F14) and precomputes `(Phi(dt), Gamma(dt))`
/// outside the sample loop with reusable state buffers so `expm` is only called at fractional
/// pulse start/end boundaries (resolving F18).
pub fn try_pulse(
    ac: &Matrix,
    bc: &Matrix,
    cc: &Matrix,
    dc: &Matrix,
    tp: &[(f64, f64)],
    dt: f64,
    n_samples: usize,
) -> Result<Vec<Matrix>, String> {
    if !ac.is_finite() || !bc.is_finite() || !cc.is_finite() || !dc.is_finite() {
        return Err("pulse: state-space matrices contain non-finite entries".to_string());
    }
    if ac.rows != ac.cols || bc.rows != ac.rows || cc.cols != ac.rows || dc.rows != cc.rows || dc.cols != bc.cols {
        return Err("pulse: incompatible state-space matrix dimensions".to_string());
    }
    if !dt.is_finite() || dt <= 0.0 {
        return Err(format!("pulse: dt must be finite and > 0, got {}", dt));
    }
    let n = ac.rows;
    let nu = bc.cols;
    let ny = cc.rows;
    if tp.len() != nu {
        return Err(format!(
            "pulse: tp length {} must match Bc column count {}",
            tp.len(),
            nu
        ));
    }

    let mut out = vec![Matrix::zeros(ny, nu); n_samples];
    if n_samples == 0 || nu == 0 {
        return Ok(out);
    }

    let (phi_dt, gamma_all_dt) = try_phi_gamma(ac, bc, dt)?;
    let mut x_cur = vec![0.0_f64; n];
    let mut x_next = vec![0.0_f64; n];
    let mut bj = Matrix::zeros(n, 1);

    for j in 0..nu {
        let (t1, t2) = tp[j];
        if !t1.is_finite() || !t2.is_finite() {
            return Err(format!("pulse: non-finite tp interval ({}, {})", t1, t2));
        }
        let u1 = t1 / dt;
        let u2 = t2 / dt;
        if !u1.is_finite() || !u2.is_finite() {
            return Err("pulse: normalized timing u = tp / dt overflowed".to_string());
        }
        if u2 <= u1 {
            continue;
        }
        for i in 0..n {
            bj[(i, 0)] = bc[(i, j)];
        }
        let gamma_j_dt: Vec<f64> = (0..n).map(|i| gamma_all_dt[(i, j)]).collect();
        x_cur.fill(0.0);

        for k in 0..n_samples {
            if k > 0 {
                // Propagate state across sample interval [(k-1)*dt, k*dt] with pulse active on [t1, t2].
                // Never discard a strictly positive overlap `b_u > a_u` based on a fixed duration epsilon,
                // because narrow high-amplitude pulses (e.g. Bc=1e16, tdac=[0, 1e-16], dt=1) carry unit
                // integrated impulse area (resolving R3-03)!
                let k_prev_u = (k - 1) as f64;
                let k_cur_u = k as f64;
                let a_u = k_prev_u.max(u1);
                let b_u = k_cur_u.min(u2);
                if b_u <= a_u {
                    // Pure autonomous propagation over dt: x_next = phi_dt * x_cur
                    let any_x = x_cur.iter().any(|&v| v != 0.0);
                    if any_x {
                        for r in 0..n {
                            let mut s = 0.0;
                            for col in 0..n {
                                s += phi_dt[(r, col)] * x_cur[col];
                            }
                            x_next[r] = s;
                        }
                        x_cur.copy_from_slice(&x_next);
                    }
                } else if a_u == k_prev_u && b_u == k_cur_u {
                    // Exact full-step forced + autonomous update: x_next = phi_dt * x_cur + gamma_j_dt (ZERO expm!)
                    for r in 0..n {
                        let mut s = gamma_j_dt[r];
                        for col in 0..n {
                            s += phi_dt[(r, col)] * x_cur[col];
                        }
                        x_next[r] = s;
                    }
                    x_cur.copy_from_slice(&x_next);
                } else {
                    // Fractional boundary step (occurs at most TWICE per input j: at pulse onset and pulse end!)
                    let t_step_start = k_prev_u * dt;
                    let t_step_end = k_cur_u * dt;
                    let seg_start = t1.max(t_step_start);
                    let seg_end = t2.min(t_step_end);
                    let dur = if seg_end > seg_start {
                        seg_end - seg_start
                    } else {
                        (b_u - a_u) * dt
                    };
                    let rem = if t_step_end > seg_end {
                        t_step_end - seg_end
                    } else {
                        (k_cur_u - b_u).max(0.0) * dt
                    };
                    // 1) Autonomous propagation over full step dt for existing state x_cur
                    for r in 0..n {
                        let mut s = 0.0;
                        for col in 0..n {
                            s += phi_dt[(r, col)] * x_cur[col];
                        }
                        x_next[r] = s;
                    }
                    // 2) Forced integral over `dur` propagated over `rem`
                    if dur > 0.0 {
                        let (_, g_seg) = try_phi_gamma(ac, &bj, dur)?;
                        let forced = if rem > 0.0 {
                            ac.scale(rem).try_expm()?.mul(&g_seg)
                        } else {
                            g_seg
                        };
                        for r in 0..n {
                            x_next[r] += forced[(r, 0)];
                        }
                    }
                    x_cur.copy_from_slice(&x_next);
                }
            }

            let active_now = left_limit_active_norm(k as f64, u1, u2);
            for r in 0..ny {
                let mut val = if active_now { dc[(r, j)] } else { 0.0 };
                for col in 0..n {
                    val += cc[(r, col)] * x_cur[col];
                }
                if !val.is_finite() {
                    return Err("NumericalOverflow: pulse response overflowed to non-finite value".to_string());
                }
                out[k][(r, j)] = val;
            }
        }
    }
    Ok(out)
}

/// Convenience wrapper for `try_pulse`.
pub fn pulse(
    ac: &Matrix,
    bc: &Matrix,
    cc: &Matrix,
    dc: &Matrix,
    tp: &[(f64, f64)],
    dt: f64,
    n_samples: usize,
) -> Vec<Matrix> {
    try_pulse(ac, bc, cc, dc, tp, dt, n_samples).expect("pulse failed")
}

/// Output of `mapCtoD`.
#[derive(Clone, Debug)]
pub struct MapCtoDResult {
    /// Equivalent discrete-time `(n_d + 1) x (n_d + 2)` `ABCD` matrix.
    pub abcd_d: Matrix,
    /// Number of extra excess-loop-delay states added (`n_d - n_c`).
    pub extra_states: usize,
}

/// MATLAB `mapCtoD(ABCDc, tdac=[0, 1])`:
/// Maps a continuous-time modulator `ABCDc` (with 1 ZOH signal input `u` and `n_dac >= 1`
/// feedback DAC columns having rectangular pulse intervals `tdac = [(t1_k, t2_k), ...]`)
/// to its exact impulse-invariant discrete-time equivalent `ABCDd` under Schreier's left-limit
/// sampling convention `y[n] = y_c(n^-)`.
///
/// Key left-limit semantics (matching Schreier's `mapCtoD.m`):
/// - A direct feedthrough `Dc2` active on `[t1, t2]` contributes to sample `k` iff `t1 < k <= t2`.
/// - Consequently, `[0, 1]` with `Dc2 != 0` produces a 1-sample delay (`z^-1`, `extra_states >= 1`, `D2 = 0`),
///   `[1, 2]` produces a 2-sample delay (`z^-2`, `extra_states >= 2`), and multi-period pulses
///   populate every integer tap `k` in `(t1, t2]`.
pub fn map_c_to_d(abcd_c: &Matrix, tdac: &[(f64, f64)]) -> Result<MapCtoDResult, String> {
    let n_dac = tdac.len();
    if n_dac == 0 {
        return Err("mapCtoD: tdac must contain at least one (t1, t2) interval".to_string());
    }
    let m_inputs = 1 + n_dac;
    let (ac, bc, cc, dc) = try_partition_abcd(abcd_c, m_inputs)?;
    let n = ac.rows;
    if n == 0 || cc.rows != 1 {
        return Err(format!(
            "mapCtoD: expected single-output CT ABCD with n>=1 and 1+{} inputs, got {}x{}",
            n_dac, abcd_c.rows, abcd_c.cols
        ));
    }

    // Determine maximum integer delay states needed across both state integration and direct feedthrough
    let mut max_delay = 0usize;
    for (j, &(t1, t2)) in tdac.iter().enumerate() {
        if !t1.is_finite() || !t2.is_finite() || t1 < 0.0 || t2 < t1 {
            return Err(format!("mapCtoD: invalid tdac interval ({}, {})", t1, t2));
        }
        if t2 > MAX_CT_DELAY_STATES as f64 {
            return Err(format!(
                "mapCtoD: tdac upper bound {} exceeds supported delay-state budget {}",
                t2, MAX_CT_DELAY_STATES
            ));
        }
        let eps_t = 64.0 * f64::EPSILON * t2.abs().max(1.0);
        if t2 > 1.0 + eps_t {
            let d_int = (t2 - eps_t).ceil() as usize - 1;
            max_delay = max_delay.max(d_int);
        }
        let d_direct = dc[(0, 1 + j)];
        if d_direct != 0.0 && t2 > t1 {
            let k_max = (t2 + eps_t).floor() as isize;
            if k_max >= 1 && left_limit_active_norm(k_max as f64, t1, t2) {
                max_delay = max_delay.max(k_max as usize);
            }
        }
    }
    if max_delay > MAX_CT_DELAY_STATES {
        return Err(format!(
            "mapCtoD: required delay states {} exceeds budget {}",
            max_delay, MAX_CT_DELAY_STATES
        ));
    }

    let n_d = n + max_delay;
    let mut ad = Matrix::zeros(n_d, n_d);
    let mut bd = Matrix::zeros(n_d, 2);
    let mut cd = Matrix::zeros(1, n_d);
    let mut dd = Matrix::zeros(1, 2);

    // Continuous-time state transition over 1 clock period [0, 1]
    let mut bc1 = Matrix::zeros(n, 1);
    for i in 0..n {
        bc1[(i, 0)] = bc[(i, 0)];
    }
    let (phi1, gamma_u) = try_phi_gamma(&ac, &bc1, 1.0)?;
    ad.set_submatrix(0, 0, &phi1);
    for i in 0..n {
        bd[(i, 0)] = gamma_u[(i, 0)];
        cd[(0, i)] = cc[(0, i)];
    }
    dd[(0, 0)] = dc[(0, 0)];

    // Delay-line shift register for excess loop delay / delayed direct feedthrough:
    //   x_eld[0][k+1] = v[k]
    //   x_eld[p][k+1] = x_eld[p-1][k]  for p = 1..max_delay
    // so x_eld[p][k] = v[k - (p + 1)]!
    if max_delay > 0 {
        bd[(n, 1)] = 1.0;
        for p in 1..max_delay {
            ad[(n + p, n + p - 1)] = 1.0;
        }
    }

    // Accumulate exact impulse-invariant contribution of every DAC pulse (t1, t2)
    for (j, &(t1, t2)) in tdac.iter().enumerate() {
        if t2 <= t1 {
            continue;
        }
        let eps_t = 64.0 * f64::EPSILON * t2.abs().max(1.0);
        let mut bj = Matrix::zeros(n, 1);
        for i in 0..n {
            bj[(i, 0)] = bc[(i, 1 + j)];
        }
        let d_direct = dc[(0, 1 + j)];

        // Left-limit direct feedthrough: active at every integer k satisfying t1 < k <= t2
        if d_direct != 0.0 {
            let k_first = ((t1 + eps_t).floor() as isize + 1).max(1) as usize;
            let k_last = (t2 + eps_t).floor() as usize;
            for k_hit in k_first..=k_last {
                if left_limit_active_norm(k_hit as f64, t1, t2) && k_hit <= max_delay {
                    cd[(0, n + k_hit - 1)] += d_direct;
                }
            }
        }

        // Partition [t1, t2] across integer clock boundaries [m, m+1]
        let m_start = t1.floor() as usize;
        let m_end = (t2 - eps_t).ceil().max((m_start + 1) as f64) as usize;
        for m in m_start..m_end {
            let seg_a = t1.max(m as f64) - (m as f64);
            let seg_b = t2.min((m + 1) as f64) - (m as f64);
            if seg_b <= seg_a {
                continue;
            }
            let (_, gamma_seg) = try_phi_gamma(&ac, &bj, seg_b - seg_a)?;
            let contrib = if 1.0 - seg_b > 0.0 {
                ac.scale(1.0 - seg_b).try_expm()?.mul(&gamma_seg)
            } else {
                gamma_seg
            };
            if m == 0 {
                for i in 0..n {
                    bd[(i, 1)] += contrib[(i, 0)];
                }
            } else {
                let col_idx = n + m - 1;
                for i in 0..n {
                    ad[(i, col_idx)] += contrib[(i, 0)];
                }
            }
        }
    }

    let abcd_d = assemble_abcd(&ad, &bd, &cd, &dd);
    if !abcd_d.is_finite() {
        return Err("NumericalOverflow: mapCtoD produced non-finite discrete-time matrix".to_string());
    }
    Ok(MapCtoDResult {
        abcd_d,
        extra_states: max_delay,
    })
}

/// Output of `realizeNTF_ct`.
#[derive(Clone, Debug)]
pub struct CtRealization {
    pub abcd_c: Matrix,
    pub tdac2: Vec<(f64, f64)>,
    pub abcd_d: Matrix,
    pub coeffs: Vec<f64>,
    pub eld_direct_gain: f64,
    pub form: CtTopology,
    pub fit_residual: f64,
    pub ntf_max_err: f64,
    pub achieved_ntf: Zpk,
    pub achieved_stf: Zpk,
}

/// Build continuous-time `Ac` matrix whose eigenvalues are `s_k = ln(z_k)` for both
/// unit-circle zeros (`r = 1`) and general damped/real positive zeros (`z = r * e^{+-jw}`).
fn build_ct_a_matrix(ntf: &Zpk) -> Result<Matrix, String> {
    let order = ntf.order();
    let paired = cplxpair(&ntf.zeros, 1e-7);
    let mut ac = Matrix::zeros(order, order);

    let mut real_poles_s: Vec<f64> = Vec::new();
    let mut complex_pairs_s: Vec<(f64, f64)> = Vec::new(); // (sigma, omega)
    let mut i = 0;
    while i < paired.len() {
        let z = paired[i];
        if !z.is_finite() {
            return Err("realizeNTF_ct: NTF contains non-finite zeros".to_string());
        }
        if z.im.abs() > 1e-7 {
            if i + 1 >= paired.len() || (paired[i + 1] - z.conj()).abs() > 1e-5 {
                return Err(format!(
                    "realizeNTF_ct: complex zero {} lacks conjugate partner",
                    z
                ));
            }
            let r = z.abs();
            if r <= 1e-12 {
                return Err("realizeNTF_ct: zero at origin cannot map via s = ln(z)".to_string());
            }
            let sigma = if (r - 1.0).abs() < 1e-12 { 0.0 } else { r.ln() };
            let omega = z.arg().abs();
            complex_pairs_s.push((sigma, omega));
            i += 2;
        } else {
            if z.re <= 1e-12 {
                return Err(format!(
                    "realizeNTF_ct: non-positive real zero {} cannot map to real CT integrator via ln(z)",
                    z.re
                ));
            }
            let s = if (z.re - 1.0).abs() < 1e-12 { 0.0 } else { z.re.ln() };
            real_poles_s.push(s);
            i += 1;
        }
    }

    let mut row = 0usize;
    for &s in &real_poles_s {
        if row > 0 {
            ac[(row, row - 1)] = 1.0;
        }
        ac[(row, row)] = s;
        row += 1;
    }
    for &(sigma, omega) in &complex_pairs_s {
        if row + 1 < order {
            if row > 0 {
                ac[(row, row - 1)] = 1.0;
            }
            // Characteristic polynomial of [[2*sigma, -(sigma^2 + omega^2)], [1, 0]] is
            // s^2 - 2*sigma*s + (sigma^2 + omega^2) = (s - sigma)^2 + omega^2!
            // Reduces to [[0, -omega^2], [1, 0]] when sigma == 0 (unit-circle zero).
            ac[(row, row)] = 2.0 * sigma;
            ac[(row, row + 1)] = -(sigma * sigma + omega * omega);
            ac[(row + 1, row)] = 1.0;
            row += 2;
        }
    }
    while row < order {
        if row > 0 {
            ac[(row, row - 1)] = 1.0;
        }
        row += 1;
    }
    Ok(ac)
}

/// MATLAB `realizeNTF_ct(ntf, form='FB', tdac=[0, 1])`:
/// Synthesizes a continuous-time modulator realization `(ABCDc, tdac2)` whose exact left-limit
/// impulse-invariant mapping `mapCtoD(ABCDc, tdac2)` reproduces `ntf`.
///
/// Supports:
/// - Standard NRZ `[0, 1]`, RZ `[0, 0.5]`, HRZ `[0.5, 1.0]` DAC pulses (`0 <= t1 < t2 <= 1`)
/// - Single-cycle Excess Loop Delay (ELD) pulses `0 <= t1 < 1 < t2 <= 2` (automatically adding
///   a direct `z^-1` feedback DAC path `tdac = [0, 1]`, `Dc2 = -eld_direct_gain` under left-limit sampling)
/// - `FB`, `FF`, `FBD`, `FFD`, and `FFR` topologies
///
/// Rejects unsupported multi-cycle delays (e.g., `t1 >= 1` or `t2 > 2`), caches CT matrix
/// exponentials across all basis columns (`O(1)` `expm` calls), and independently verifies
/// `calculateTF(mapCtoD(ABCDc, tdac2))` against `ntf` before returning `Ok`.
pub fn realize_ntf_ct(
    ntf: &Zpk,
    form: CtTopology,
    tdac: (f64, f64),
) -> Result<CtRealization, String> {
    let order = ntf.order();
    if order == 0 {
        return Err("realizeNTF_ct: order must be >= 1".to_string());
    }
    if ntf.zeros.len() != order {
        return Err(format!(
            "realizeNTF_ct: NTF must have equal zeros ({}) and poles ({})",
            ntf.zeros.len(),
            order
        ));
    }
    if !ntf.k.is_finite() || (ntf.k - C64::ONE).abs() > 1e-6 {
        return Err(format!(
            "realizeNTF_ct: monic NTF gain k = 1 required, got {}",
            ntf.k
        ));
    }
    let (t1, t2) = tdac;
    if !t1.is_finite() || !t2.is_finite() || t1 < 0.0 || t2 <= t1 {
        return Err(format!("realizeNTF_ct: invalid tdac ({}, {})", t1, t2));
    }
    if t1 >= 1.0 - 1e-9 || t2 > 2.0 + 1e-9 {
        return Err(format!(
            "realizeNTF_ct: unsupported multi-cycle ELD tdac ({}, {}); single-ELD realization requires 0 <= t1 < 1 and t2 <= 2",
            t1, t2
        ));
    }

    let ac = build_ct_a_matrix(ntf)?;
    let has_eld = t2 > 1.0 + 1e-12;

    // Target loop impulse response h_L1[1..=n_match] of L1(z) = 1 - 1 / NTF(z)
    let n_match = (2 * order + 8).max(20);
    let h_l1 = imp_l1(ntf, n_match);
    let target: Vec<f64> = (1..=n_match).map(|k| h_l1[k]).collect();

    // Cached transition computation: compute state impulse matrix X[k] = response of `x' = Ac x + I_n * p(t)`
    // at integer times k = 1..=n_match using ONLY 2-3 matrix exponentials total (P2-6)!
    let eye_n = Matrix::eye(order);
    let phi1 = ac.try_expm()?;

    // Pulse segment in [0, 1] -> state at t = 1 is exp(Ac*(1 - seg0_b)) * Gamma(seg0_b - t1)
    let seg0_b = t2.min(1.0);
    let (_, gamma0) = try_phi_gamma(&ac, &eye_n, seg0_b - t1)?;
    let x1_mat = if 1.0 - seg0_b > 1e-15 {
        ac.scale(1.0 - seg0_b).try_expm()?.mul(&gamma0)
    } else {
        gamma0
    };

    // Optional second segment in [1, t2] (when has_eld: 1 < t2 <= 2)
    let x2_mat = if has_eld {
        let (_, gamma1) = try_phi_gamma(&ac, &eye_n, t2 - 1.0)?;
        let seg1_contrib = if 2.0 - t2 > 1e-15 {
            ac.scale(2.0 - t2).try_expm()?.mul(&gamma1)
        } else {
            gamma1
        };
        phi1.mul(&x1_mat).add(&seg1_contrib)
    } else {
        phi1.mul(&x1_mat)
    };

    // Propagate X[k] for k = 1..=n_match via cheap matrix multiplies X[k] = Phi(1) * X[k-1]
    let mut x_seq: Vec<Matrix> = Vec::with_capacity(n_match);
    x_seq.push(x1_mat);
    if n_match >= 2 {
        x_seq.push(x2_mat);
    }
    for k in 2..n_match {
        let next = phi1.mul(&x_seq[k - 1]);
        x_seq.push(next);
    }

    let is_ff = matches!(form, CtTopology::FF | CtTopology::FFD | CtTopology::FFR);
    let n_vars = if has_eld { order + 1 } else { order };
    let mut basis = Matrix::zeros(n_match, n_vars);

    if !is_ff {
        // FB / FBD: Cc = [0, ..., 0, 1], Bc2 = [-a_0, ..., -a_{order-1}]^T
        // Output at sample k due to unit a_j is -X[k][order - 1, j]
        for k in 0..n_match {
            for j in 0..order {
                basis[(k, j)] = -x_seq[k][(order - 1, j)];
            }
        }
    } else {
        // FF / FFD / FFR: Bc2 = [-1, 0, ..., 0]^T, Cc = [a_0, ..., a_{order-1}]
        // Output at sample k due to unit a_j is -X[k][j, 0]
        for k in 0..n_match {
            for j in 0..order {
                basis[(k, j)] = -x_seq[k][(j, 0)];
            }
        }
    }

    // Direct quantizer feedback path active at left-limit k = 1 (pulse [0, 1], Dc2 = -eld_direct_gain)
    if has_eld {
        basis[(0, order)] = -1.0;
    }

    let (sol, rank, res_abs) = basis.lstsq_vec_info(&target);
    let target_norm = target.iter().map(|v| v * v).sum::<f64>().sqrt().max(1.0);
    let fit_residual = res_abs / target_norm;
    if rank < n_vars || !fit_residual.is_finite() || fit_residual > 1e-5 {
        return Err(format!(
            "realizeNTF_ct: loop impulse fit failed (rank {}/{}, relative residual {:.3e})",
            rank, n_vars, fit_residual
        ));
    }

    let coeffs = sol[..order].to_vec();
    let eld_direct_gain = if has_eld { sol[order] } else { 0.0 };

    let n_dac = if has_eld { 2 } else { 1 };
    let mut bc = Matrix::zeros(order, 1 + n_dac);
    let mut cc = Matrix::zeros(1, order);
    let mut dc = Matrix::zeros(1, 1 + n_dac);
    let mut tdac2 = vec![(t1, t2)];

    if !is_ff {
        bc[(0, 0)] = coeffs[0];
        for j in 0..order {
            bc[(j, 1)] = -coeffs[j];
        }
        cc[(0, order - 1)] = 1.0;
    } else {
        bc[(0, 0)] = 1.0;
        bc[(0, 1)] = -1.0;
        for j in 0..order {
            cc[(0, j)] = coeffs[j];
        }
    }

    if has_eld {
        // Under Schreier's left-limit sampling y[k] = y_c(k^-), a direct DAC pulse on [0, 1]
        // is active at k = 1^- (and NOT at k = 0^-), giving an exact z^-1 direct compensation tap!
        dc[(0, 2)] = -eld_direct_gain;
        tdac2.push((0.0, 1.0));
    }

    let abcd_c = assemble_abcd(&ac, &bc, &cc, &dc);
    let mapped = map_c_to_d(&abcd_c, &tdac2)?;
    let (achieved_ntf, achieved_stf) = try_calculate_tf(&mapped.abcd_d, 1.0)?;

    // Independent frequency-domain acceptance check across unit circle away from zeros/poles
    let mut ntf_max_err = 0.0_f64;
    let n_check = 256usize;
    for i in 0..n_check {
        let theta = PI * ((i as f64) + 0.37) / (n_check as f64);
        let z = C64::cis(theta);
        let h_t = ntf.eval_at(z);
        let h_a = achieved_ntf.eval_at(z);
        if !h_a.is_finite() {
            return Err("realizeNTF_ct: achieved NTF is non-finite on unit circle".to_string());
        }
        ntf_max_err = ntf_max_err.max((h_a - h_t).abs());
    }
    if ntf_max_err > 1e-4 {
        return Err(format!(
            "realizeNTF_ct: achieved DT-equivalent NTF does not match target (max error {:.3e}, target order {}, achieved order {})",
            ntf_max_err,
            order,
            achieved_ntf.order()
        ));
    }

    Ok(CtRealization {
        abcd_c,
        tdac2,
        abcd_d: mapped.abcd_d,
        coeffs,
        eld_direct_gain,
        form,
        fit_residual,
        ntf_max_err,
        achieved_ntf,
        achieved_stf,
    })
}

/// Output of `design_lcbp` (ideal CT resonator bandpass synthesis; does not perform physical LC parasitic/tank optimization like Schreier's `LCparam2tf`).
#[derive(Clone, Debug)]
pub struct LcbpDesign {
    pub abcd_c: Matrix,
    pub abcd_d: Matrix,
    pub ntf_target: Zpk,
    pub ntf_achieved: Zpk,
    pub stf_achieved: Zpk,
    pub tdac: Vec<(f64, f64)>,
    pub resonant_freqs: Vec<f64>,
    pub ntf_max_err: f64,
}

/// Ideal continuous-time LC resonator bandpass modulator synthesis (`2*n_tanks` order)
/// centered at normalized frequency `f0` with feedback DAC timing `tdac`.
pub fn design_lcbp(
    n_tanks: usize,
    osr: f64,
    opt: usize,
    h_inf: f64,
    f0: f64,
    tdac: (f64, f64),
    form: CtTopology,
) -> Result<LcbpDesign, String> {
    if n_tanks == 0 {
        return Err("designLCBP: n_tanks must be >= 1".to_string());
    }
    if !f0.is_finite() || !(0.05..0.45).contains(&f0) {
        return Err(format!(
            "designLCBP: bandpass center frequency f0 must be in (0.05, 0.45), got {}",
            f0
        ));
    }
    let order = 2 * n_tanks;
    let ntf_target = synthesize_ntf(order, osr, NtfOpt::from_int(opt), h_inf, f0)?;
    let ct = realize_ntf_ct(&ntf_target, form, tdac)?;

    let mut resonant_freqs: Vec<f64> = ntf_target
        .zeros
        .iter()
        .filter(|z| z.im > 0.0)
        .map(|z| z.arg() / (2.0 * PI))
        .collect();
    resonant_freqs.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));

    Ok(LcbpDesign {
        abcd_c: ct.abcd_c,
        abcd_d: ct.abcd_d,
        ntf_target,
        ntf_achieved: ct.achieved_ntf,
        stf_achieved: ct.achieved_stf,
        tdac: ct.tdac2,
        resonant_freqs,
        ntf_max_err: ct.ntf_max_err,
    })
}
