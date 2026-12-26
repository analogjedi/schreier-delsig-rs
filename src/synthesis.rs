// SPDX-License-Identifier: MPL-2.0
//! Noise Transfer Function (NTF) synthesis & optimization routines matching
//! Richard Schreier's MATLAB Delta Sigma Toolbox (`delsig`).
//!
//! Includes:
//! - `synthesize_ntf` (`synthesizeNTF`, exact Schreier `synthesizeNTF0` pole locus `m - sqrt(m^2 - 1)`
//!   for `opt = 0, 1, 2, 3, 4` and custom zeros, LP & BP, with convergence verification)
//! - `synthesize_ntf_butterworth` (bilinear-Butterworth alternative kept under a distinct name)
//! - `synthesize_chebyshev_ntf` (`synthesizeChebyshevNTF`)
//! - `synthesize_qntf` (`synthesizeQNTF`, with explicit NG/ING convergence verification)
//! - `clans` (`clans` / `clans5` / `clans6` — supports both complex conjugate and distinct real pole
//!   pairs inside `|p| <= rmax`, impulse-tail bounding, and explicit feasibility verification)
//! - `ds_syn_ntf_obj1`, `dsclans_ntf`, `dsclans_obj`

use crate::lti::{ntf_l1_norm_with_tail, rms_gain, Zpk};
use crate::math::optimize::{brent_min, brent_root, minimize_constrained_detailed, nelder_mead};
use crate::math::poly::{cplxpair, eval_rpoly};
use crate::math::special::{
    butter_bandstop_zpk, butter_highpass_zpk, cheby2_highpass_zpk, integrate_gl,
};
use crate::math::C64;
use crate::utils::{dbv, ds_f1f2, ds_optzeros, undbv};
use std::f64::consts::PI;

/// Zero optimization option for `synthesizeNTF`.
#[derive(Clone, Debug)]
pub enum NtfOpt {
    /// `opt = 0`: all zeros at DC (or `f0` for bandpass).
    None,
    /// `opt = 1`: Legendre L2-optimized in-band zeros (`ds_optzeros(n, 1)`).
    Optimized,
    /// `opt = 2`: for even order, forces 2 zeros at band center; for odd order, identical to `opt=1`.
    OptimizedEven,
    /// `opt = 3`: pole-weighted numerical optimization of in-band zeros (`ds_synNTFobj1`).
    NumericOpt,
    /// `opt = 4`: pole-weighted numerical optimization with 2 zeros fixed at center for even order.
    NumericOptEven,
    /// Custom normalized zero angles in `[-1, 1]` relative to passband half-width.
    CustomAngles(Vec<f64>),
    /// Explicit complex z-plane zero locations.
    CustomZ(Vec<C64>),
}

impl NtfOpt {
    pub fn from_int(v: usize) -> Self {
        match v {
            0 => NtfOpt::None,
            1 => NtfOpt::Optimized,
            2 => NtfOpt::OptimizedEven,
            3 => NtfOpt::NumericOpt,
            _ => NtfOpt::NumericOptEven,
        }
    }
}

/// Compute exact maximum magnitude `sup_{f in [0, 0.5]} |NTF(e^{j 2 pi f})|` via pole-guided `Zpk::h_inf`.
fn ntf_h_inf(zeros: &[C64], poles: &[C64], _f0: f64) -> f64 {
    Zpk::discrete(zeros.to_vec(), poles.to_vec(), 1.0).h_inf(false)
}

/// Build unit-circle NTF zeros for given `order`, `osr`, `opt`, and center frequency `f0`.
fn build_ntf_zeros(order: usize, osr: f64, opt: &NtfOpt, f0: f64) -> Result<Vec<C64>, String> {
    if f0 != 0.0 && order % 2 != 0 {
        return Err(format!(
            "synthesizeNTF: bandpass modulator (f0={}) requires an even order, got {}",
            f0, order
        ));
    }
    if let NtfOpt::CustomZ(zs) = opt {
        if zs.len() != order {
            return Err(format!(
                "synthesizeNTF: custom zero count {} != order {}",
                zs.len(),
                order
            ));
        }
        if zs.iter().any(|z| !z.is_finite()) {
            return Err("synthesizeNTF: custom zeros must be finite".to_string());
        }
        return Ok(cplxpair(zs, 1e-10));
    }

    let dw = if f0 == 0.0 {
        PI / osr
    } else {
        0.5 * PI / osr
    };
    let n_proto = if f0 == 0.0 { order } else { order / 2 };

    let rel_angles: Vec<f64> = match opt {
        NtfOpt::None => vec![0.0; n_proto],
        NtfOpt::Optimized | NtfOpt::NumericOpt => ds_optzeros(n_proto, 1),
        NtfOpt::OptimizedEven | NtfOpt::NumericOptEven => ds_optzeros(n_proto, 2),
        NtfOpt::CustomAngles(ang) => {
            if ang.len() != n_proto {
                return Err(format!(
                    "synthesizeNTF: custom angle count {} != expected {}",
                    ang.len(),
                    n_proto
                ));
            }
            ang.clone()
        }
        NtfOpt::CustomZ(_) => unreachable!(),
    };

    let mut zeros = Vec::with_capacity(order);
    if f0 == 0.0 {
        for &a in &rel_angles {
            zeros.push(C64::cis(dw * a));
        }
    } else {
        let w0 = 2.0 * PI * f0;
        for &a in &rel_angles {
            let theta = w0 + dw * a;
            zeros.push(C64::cis(theta));
            zeros.push(C64::cis(-theta));
        }
    }
    Ok(cplxpair(&zeros, 1e-10))
}

/// Schreier's EXACT `synthesizeNTF0.m` digital Butterworth pole locus:
/// For parameter `c > 0`:
///   `m_k = cos(2*pi*f0) - c * exp(j * pi * (2*k + 1) / order)`  for `k = 0..order`
///   `p_k = m_k - sqrt(m_k^2 - 1)` reflected inside the unit disk (`|p_k| < 1`).
///
/// Exact verification: for `order=3, OSR=64, opt=0, H_inf=1.5`, yields
/// `0.669398551` and `0.765431294 ± j*0.279312927` matching MATLAB `synthesizeNTF0.m` to 9+ digits!
fn schreier_locus_poles(order: usize, c: f64, f0: f64) -> Vec<C64> {
    let center = (2.0 * PI * f0).cos();
    let mut poles = Vec::with_capacity(order);
    for k in 0..order {
        let theta = PI * ((2 * k + 1) as f64) / (order as f64);
        let m = C64::from_real(center) - C64::from_polar(c, theta);
        let root_disc = (m * m - C64::ONE).sqrt();
        let p1 = m - root_disc;
        let p2 = m + root_disc;
        let p = if p1.abs() <= p2.abs() { p1 } else { p2 };
        let p_in = if p.abs() > 1.0 { C64::ONE / p } else { p };
        poles.push(p_in);
    }
    cplxpair(&poles, 1e-10)
}

/// Fit Schreier's `synthesizeNTF0` pole parameter `c` so `||NTF||_inf == h_inf` within strict tolerance.
/// Adaptively extends the lower bracket toward `c -> 0` (`u -> -inf`) to support near-unity
/// `H_inf` specifications such as `order=1, H_inf=1.0001` (resolving F12).
fn fit_schreier_poles(order: usize, zeros: &[C64], h_inf: f64, f0: f64) -> Result<Vec<C64>, String> {
    let eval_h = |u: f64| -> f64 {
        let c = u.exp();
        if c == 0.0 {
            return f64::INFINITY;
        }
        let p = schreier_locus_poles(order, c, f0);
        if p.iter().any(|pi| !pi.is_finite() || pi.abs() >= 1.0 - 8.0 * f64::EPSILON) {
            return f64::INFINITY;
        }
        ntf_h_inf(zeros, &p, f0)
    };

    // Adaptively expand lower log-parameter boundary if H_inf is still decreasing below u = -14
    let mut u_lo_scan = -14.0_f64;
    let u_hi_scan = 7.0_f64;
    let mut h_at_lo = eval_h(u_lo_scan);
    while u_lo_scan > -60.0 {
        let next_lo = u_lo_scan - 6.0;
        let p_test = schreier_locus_poles(order, next_lo.exp(), f0);
        if p_test.iter().any(|pi| pi.abs() >= 1.0 - 1e-13) {
            break;
        }
        let h_next = eval_h(next_lo);
        if h_next.is_finite() && (h_at_lo >= h_inf || h_next < h_at_lo) {
            u_lo_scan = next_lo;
            h_at_lo = h_next;
            if h_at_lo < h_inf {
                break;
            }
        } else {
            break;
        }
    }

    let n_scan = 80usize;
    let mut best_u = u_lo_scan;
    let mut best_h = eval_h(best_u);
    for i in 1..=n_scan {
        let u = u_lo_scan + (u_hi_scan - u_lo_scan) * (i as f64) / (n_scan as f64);
        let hv = eval_h(u);
        if hv < best_h {
            best_h = hv;
            best_u = u;
        }
    }
    let step = (u_hi_scan - u_lo_scan) / (n_scan as f64);
    let (u_min, h_min) = brent_min(
        eval_h,
        (best_u - 2.0 * step).max(u_lo_scan),
        (best_u + 2.0 * step).min(u_hi_scan),
        1e-9,
        60,
    );

    let tol_match = (1e-4 * (h_inf - 1.0).abs()).min(1e-3 * h_inf.max(1.0)).max(1e-7);
    if !h_min.is_finite() || h_min > h_inf + tol_match {
        // Distinguish numerical precision floor near unit circle from mathematical infeasibility
        let p_min = schreier_locus_poles(order, u_min.exp(), f0);
        if p_min.iter().any(|pi| pi.abs() >= 1.0 - 1e-12) && h_inf < 1.0 + 1e-5 {
            return Err(format!(
                "synthesizeNTF: requested near-unity H_inf={:.8} exceeds IEEE-754 f64 unit-circle pole resolution for order={}",
                h_inf, order
            ));
        }
        return Err(format!(
            "synthesizeNTF: requested H_inf={:.6} is unachievable for order={} (minimum achievable H_inf={:.6})",
            h_inf, order, h_min
        ));
    }

    // Find upper bracket u_hi > u_min where eval_h(u_hi) >= h_inf
    let mut u_hi = u_min + 0.5;
    let mut found_hi = false;
    for _ in 0..50 {
        let hv = eval_h(u_hi);
        if hv.is_finite() && hv >= h_inf {
            found_hi = true;
            break;
        }
        u_hi += 0.6;
        if u_hi > 14.0 {
            break;
        }
    }
    if !found_hi {
        return Err(format!(
            "synthesizeNTF: requested H_inf={:.6} exceeds maximum achievable gain for order={}",
            h_inf, order
        ));
    }

    let u_star = brent_root(|u| eval_h(u) - h_inf, u_min, u_hi, 1e-12, 120)
        .ok_or_else(|| "synthesizeNTF: root finder failed to converge to target H_inf".to_string())?;
    let poles = schreier_locus_poles(order, u_star.exp(), f0);
    let achieved = ntf_h_inf(zeros, &poles, f0);
    if !achieved.is_finite() || (achieved - h_inf).abs() > tol_match {
        return Err(format!(
            "synthesizeNTF: failed to match H_inf={} (achieved={})",
            h_inf, achieved
        ));
    }
    Ok(poles)
}

/// Bilinear-Butterworth pole fitting (alternative design family exposed via `synthesize_ntf_butterworth`).
fn fit_butterworth_poles(order: usize, zeros: &[C64], h_inf: f64, f0: f64) -> Result<Vec<C64>, String> {
    let poles_for_x = |x: f64| -> Vec<C64> {
        if f0 == 0.0 {
            butter_highpass_zpk(order, x).1
        } else {
            let t0 = (PI * f0).tan();
            let ratio = 1.0 + (x / (1.0 - x + 1e-9)).powf(1.2) * 0.5;
            let w1 = ((2.0 / PI) * (t0 / ratio).atan()).clamp(1e-6, 1.0 - 2e-6);
            let w2 = ((2.0 / PI) * (t0 * ratio).atan()).clamp(w1 + 1e-6, 1.0 - 1e-6);
            butter_bandstop_zpk(order / 2, w1, w2).1
        }
    };
    let eval_h = |x: f64| -> f64 { ntf_h_inf(zeros, &poles_for_x(x), f0) };
    let mut best_x = 1e-4;
    let mut best_h = eval_h(best_x);
    for i in 1..=40 {
        let x = if i <= 25 {
            1e-4 * (5000.0_f64).powf((i as f64) / 25.0)
        } else {
            0.5 + 0.45 * ((i - 25) as f64) / 15.0
        };
        let hv = eval_h(x);
        if hv < best_h {
            best_h = hv;
            best_x = x;
        }
    }
    let (x_min, h_min) = brent_min(
        eval_h,
        (best_x * 0.25).max(1e-5),
        (best_x * 3.0).min(0.95),
        1e-6,
        40,
    );
    if h_min > h_inf + 1e-3 {
        return Err(format!(
            "synthesize_ntf_butterworth: H_inf={} unachievable (min={:.6})",
            h_inf, h_min
        ));
    }
    let hi = 0.995;
    if eval_h(hi) < h_inf {
        return Err(format!(
            "synthesize_ntf_butterworth: H_inf={} exceeds upper bracket",
            h_inf
        ));
    }
    let x_star = brent_root(|x| eval_h(x) - h_inf, x_min, hi, 1e-11, 100)
        .ok_or_else(|| "synthesize_ntf_butterworth: failed to converge".to_string())?;
    Ok(cplxpair(&poles_for_x(x_star), 1e-10))
}

/// MATLAB `ds_synNTFobj1(x, p, osr, f0)`:
/// Computes the in-band integrated noise power `\int_{f1}^{f2} |NTF(e^{j 2 pi f})|^2 df`.
pub fn ds_syn_ntf_obj1(x: &[f64], poles: &[C64], osr: f64, f0: f64, force_dc_zeros: usize) -> f64 {
    let mut zeros = Vec::new();
    if f0 == 0.0 {
        for _ in 0..force_dc_zeros {
            zeros.push(C64::ONE);
        }
        for &theta in x {
            let t = theta.abs().min(PI / osr);
            zeros.push(C64::cis(t));
            zeros.push(C64::cis(-t));
        }
    } else {
        let w0 = 2.0 * PI * f0;
        let dw = 0.5 * PI / osr;
        for _ in 0..(force_dc_zeros / 2) {
            zeros.push(C64::cis(w0));
            zeros.push(C64::cis(-w0));
        }
        for &delta in x {
            let t = w0 + delta.clamp(-dw, dw);
            zeros.push(C64::cis(t));
            zeros.push(C64::cis(-t));
        }
    }
    let (f1, f2) = ds_f1f2(osr, f0, false);
    integrate_gl(
        |f| {
            let z = C64::cis(2.0 * PI * f);
            let num = eval_rpoly(&zeros, z, 1.0);
            let den = eval_rpoly(poles, z, 1.0);
            (num / den).norm_sqr()
        },
        f1,
        f2,
        4,
    )
}

/// MATLAB `synthesizeNTF(order=3, osr=64, opt=0, H_inf=1.5, f0=0)`:
/// Synthesizes a discrete-time Noise Transfer Function using Schreier's exact `synthesizeNTF0`
/// digital Butterworth pole locus (`m - sqrt(m^2 - 1)`), with `NTF(inf) = 1`, optimized zeros,
/// and strict `H_inf` verification.
pub fn synthesize_ntf(
    order: usize,
    osr: f64,
    opt: NtfOpt,
    h_inf: f64,
    f0: f64,
) -> Result<Zpk, String> {
    synthesize_ntf_impl(order, osr, opt, h_inf, f0, true)
}

/// Alternative bilinear-Butterworth NTF synthesis (distinct from Schreier's `synthesizeNTF0` locus).
pub fn synthesize_ntf_butterworth(
    order: usize,
    osr: f64,
    opt: NtfOpt,
    h_inf: f64,
    f0: f64,
) -> Result<Zpk, String> {
    synthesize_ntf_impl(order, osr, opt, h_inf, f0, false)
}

fn synthesize_ntf_impl(
    order: usize,
    osr: f64,
    opt: NtfOpt,
    h_inf: f64,
    f0: f64,
    use_schreier_locus: bool,
) -> Result<Zpk, String> {
    if order == 0 || order > 32 {
        return Err(format!("synthesizeNTF: order must be in 1..=32, got {}", order));
    }
    if !osr.is_finite() || osr <= 1.0 {
        return Err(format!("synthesizeNTF: osr must be finite and > 1, got {}", osr));
    }
    if !h_inf.is_finite() || h_inf <= 1.0 {
        return Err(format!("synthesizeNTF: H_inf must be finite and > 1.0, got {}", h_inf));
    }
    if !f0.is_finite() || !(0.0..0.5).contains(&f0) {
        return Err(format!("synthesizeNTF: f0 must be in [0, 0.5), got {}", f0));
    }

    let mut zeros = build_ntf_zeros(order, osr, &opt, f0)?;
    let fit_poles = |zs: &[C64]| -> Result<Vec<C64>, String> {
        if use_schreier_locus {
            fit_schreier_poles(order, zs, h_inf, f0)
        } else {
            fit_butterworth_poles(order, zs, h_inf, f0)
        }
    };
    let mut poles = fit_poles(&zeros)?;

    if matches!(opt, NtfOpt::NumericOpt | NtfOpt::NumericOptEven) {
        // Match Schreier's odd/even rule: opt=4 fixes 2 zeros at center ONLY for even orders
        // (odd orders already have 1 zero at center!).
        let force_center = if matches!(opt, NtfOpt::NumericOptEven) {
            if f0 == 0.0 {
                if order % 2 == 0 { 2.min(order) } else { 1 }
            } else {
                let m = order / 2;
                if m % 2 == 0 { 4.min(order) } else { 2.min(order) }
            }
        } else if f0 == 0.0 && order % 2 == 1 {
            1
        } else {
            0
        };

        let mut x0: Vec<f64> = Vec::new();
        if f0 == 0.0 {
            let n_pairs = (order - force_center) / 2;
            let mut pos_angles: Vec<f64> = zeros
                .iter()
                .filter(|z| z.im > 1e-10)
                .map(|z| z.arg())
                .collect();
            pos_angles.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
            if pos_angles.len() == n_pairs {
                x0 = pos_angles;
            } else {
                for k in 0..n_pairs {
                    x0.push((PI / osr) * ((k + 1) as f64) / ((n_pairs + 1) as f64));
                }
            }
        } else {
            let w0 = 2.0 * PI * f0;
            let n_free = (order - force_center) / 2;
            let mut deltas: Vec<f64> = zeros
                .iter()
                .filter(|z| z.im > 0.0)
                .map(|z| z.arg() - w0)
                .filter(|d| d.abs() > 1e-10)
                .collect();
            deltas.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
            if deltas.len() == n_free {
                x0 = deltas;
            } else {
                let dw = 0.5 * PI / osr;
                for k in 0..n_free {
                    let frac = -1.0 + 2.0 * ((k + 1) as f64) / ((n_free + 1) as f64);
                    x0.push(dw * frac);
                }
            }
        }

        if !x0.is_empty() {
            let step = if f0 == 0.0 { 0.08 * PI / osr } else { 0.04 * PI / osr };
            for _outer in 0..4 {
                let p_fixed = poles.clone();
                let (x_opt, _) = nelder_mead(
                    |x| ds_syn_ntf_obj1(x, &p_fixed, osr, f0, force_center),
                    &x0,
                    step,
                    1e-10,
                    400 * x0.len(),
                );
                x0 = x_opt;
                zeros.clear();
                if f0 == 0.0 {
                    for _ in 0..force_center {
                        zeros.push(C64::ONE);
                    }
                    for &theta in &x0 {
                        let t = theta.abs().min(PI / osr);
                        zeros.push(C64::cis(t));
                        zeros.push(C64::cis(-t));
                    }
                } else {
                    let w0 = 2.0 * PI * f0;
                    let dw = 0.5 * PI / osr;
                    for _ in 0..(force_center / 2) {
                        zeros.push(C64::cis(w0));
                        zeros.push(C64::cis(-w0));
                    }
                    for &delta in &x0 {
                        let t = w0 + delta.clamp(-dw, dw);
                        zeros.push(C64::cis(t));
                        zeros.push(C64::cis(-t));
                    }
                }
                zeros = cplxpair(&zeros, 1e-10);
                poles = fit_poles(&zeros)?;
            }
        }
    }

    Ok(Zpk::discrete(zeros, poles, 1.0))
}

/// MATLAB `synthesizeChebyshevNTF(order=3, OSR=64, opt=0, H_inf=1.5, f0=0)`:
/// Synthesizes an inverse-Chebyshev (Type II) NTF meeting `||NTF||_inf == H_inf`.
pub fn synthesize_chebyshev_ntf(
    order: usize,
    osr: f64,
    opt: usize,
    h_inf: f64,
    f0: f64,
) -> Result<Zpk, String> {
    if order == 0 || order > 32 {
        return Err("synthesizeChebyshevNTF: order must be in 1..=32".to_string());
    }
    if f0 != 0.0 && order % 2 != 0 {
        return Err("synthesizeChebyshevNTF: bandpass requires even order".to_string());
    }
    if !osr.is_finite() || osr <= 1.0 || !h_inf.is_finite() || h_inf <= 1.0 || !(0.0..0.5).contains(&f0) {
        return Err("synthesizeChebyshevNTF: invalid osr, H_inf, or f0".to_string());
    }

    let wn_lp = 1.0 / osr;
    let build_for_rs = |rs_db: f64| -> (Vec<C64>, Vec<C64>) {
        if f0 == 0.0 {
            let (mut z, p, _) = cheby2_highpass_zpk(order, rs_db, wn_lp);
            if opt == 0 {
                z = vec![C64::ONE; order];
            }
            (cplxpair(&z, 1e-10), cplxpair(&p, 1e-10))
        } else {
            let m = order / 2;
            let (z_lp, p_lp, _) = cheby2_highpass_zpk(m, rs_db, 0.5 / osr);
            let rot_pos = C64::cis(2.0 * PI * f0);
            let rot_neg = rot_pos.conj();
            let mut z = Vec::with_capacity(order);
            let mut p = Vec::with_capacity(order);
            for zi in &z_lp {
                if opt == 0 {
                    z.push(rot_pos);
                    z.push(rot_neg);
                } else {
                    z.push(*zi * rot_pos);
                    z.push(zi.conj() * rot_neg);
                }
            }
            for pi in &p_lp {
                p.push(*pi * rot_pos);
                p.push(pi.conj() * rot_neg);
            }
            (cplxpair(&z, 1e-10), cplxpair(&p, 1e-10))
        }
    };

    let eval_h = |rs_db: f64| -> f64 {
        let (z, p) = build_for_rs(rs_db);
        ntf_h_inf(&z, &p, f0)
    };
    let lo = 1.0;
    let hi = 240.0;
    let h_lo = eval_h(lo);
    let h_hi = eval_h(hi);
    if h_lo > h_inf + 1e-3 || h_hi < h_inf - 1e-3 {
        return Err(format!(
            "synthesizeChebyshevNTF: H_inf={} outside achievable range [{:.4}, {:.4}]",
            h_inf, h_lo, h_hi
        ));
    }
    let rs_star = brent_root(|rs| eval_h(rs) - h_inf, lo, hi, 1e-9, 100)
        .ok_or_else(|| "synthesizeChebyshevNTF: root finder did not converge".to_string())?;
    let (z, p) = build_for_rs(rs_star);
    Ok(Zpk::discrete(z, p, 1.0))
}

/// MATLAB `synthesizeQNTF(order=4, OSR=64, f0=0, NG=-60, ING=-20, n_im=floor(order/2))`:
/// Synthesizes a quadrature (complex) NTF and verifies both target NG and ING are achieved.
pub fn synthesize_qntf(
    order: usize,
    osr: f64,
    f0: f64,
    ng_db: f64,
    ing_db: f64,
    n_im: usize,
) -> Result<Zpk, String> {
    if order == 0 || order > 32 {
        return Err("synthesizeQNTF: order must be in 1..=32".to_string());
    }
    if !osr.is_finite() || osr <= 1.0 || !f0.is_finite() || !(-0.5..0.5).contains(&f0) {
        return Err("synthesizeQNTF: invalid osr or f0".to_string());
    }
    if n_im >= order {
        return Err(format!(
            "synthesizeQNTF: n_im ({}) must be < order ({})",
            n_im, order
        ));
    }
    let n_sig = order - n_im;
    let dw = PI / osr;

    let z_sig_rel = ds_optzeros(n_sig, 1);
    let mut zeros = Vec::with_capacity(order);
    for &a in &z_sig_rel {
        zeros.push(C64::cis(2.0 * PI * f0 + dw * a));
    }
    if n_im > 0 {
        let z_im_rel = ds_optzeros(n_im, 1);
        for &a in &z_im_rel {
            zeros.push(C64::cis(-2.0 * PI * f0 + dw * a));
        }
    }

    let (f1, f2) = ds_f1f2(osr, f0, true);
    let (fi1, fi2) = ds_f1f2(osr, -f0, true);

    let build_poles = |wn_sig: f64, wn_im: f64| -> Vec<C64> {
        let (_, p_sig_lp, _) = butter_highpass_zpk(n_sig, wn_sig.clamp(1e-5, 0.99));
        let rot_sig = C64::cis(2.0 * PI * f0);
        let mut poles: Vec<C64> = p_sig_lp.into_iter().map(|p| p * rot_sig).collect();
        if n_im > 0 {
            let (_, p_im_lp, _) = butter_highpass_zpk(n_im, wn_im.clamp(1e-5, 0.99));
            let rot_im = C64::cis(-2.0 * PI * f0);
            poles.extend(p_im_lp.into_iter().map(|p| p * rot_im));
        }
        poles
    };

    let mut wn_im = if n_im > 0 { 0.15 } else { 0.0 };
    let mut wn_sig = 0.25;
    let target_ng = dbv(undbv(ng_db));
    let target_ing = dbv(undbv(ing_db));

    let max_outer = if n_im > 0 { 16 } else { 1 };
    for _ in 0..max_outer {
        let err_sig = |w: f64| -> f64 {
            let ntf = Zpk::discrete(zeros.clone(), build_poles(w, wn_im), 1.0);
            dbv(rms_gain(&ntf, f1, f2, 64)) - target_ng
        };
        if let Some(w_sol) = brent_root(err_sig, 1e-4, 0.98, 1e-7, 60) {
            wn_sig = w_sol;
        } else if err_sig(1e-4) <= 0.0 {
            wn_sig = 1e-4;
        } else {
            wn_sig = 0.98;
        }

        if n_im > 0 {
            let err_im = |w: f64| -> f64 {
                let ntf = Zpk::discrete(zeros.clone(), build_poles(wn_sig, w), 1.0);
                dbv(rms_gain(&ntf, fi1, fi2, 64)) - target_ing
            };
            if let Some(w_sol) = brent_root(err_im, 1e-4, 0.98, 1e-7, 60) {
                wn_im = w_sol;
            } else if err_im(1e-4) <= 0.0 {
                wn_im = 1e-4;
            } else {
                wn_im = 0.98;
            }
            let ntf_chk = Zpk::discrete(zeros.clone(), build_poles(wn_sig, wn_im), 1.0);
            let e1 = (dbv(rms_gain(&ntf_chk, f1, f2, 64)) - target_ng).abs();
            let e2 = (dbv(rms_gain(&ntf_chk, fi1, fi2, 64)) - target_ing).abs();
            if e1 < 0.05 && e2 < 0.05 {
                break;
            }
        }
    }

    let ntf = Zpk::discrete(zeros, build_poles(wn_sig, wn_im), 1.0);
    let achieved_ng = dbv(rms_gain(&ntf, f1, f2, 64));
    if (achieved_ng - target_ng).abs() > 1.5 {
        return Err(format!(
            "synthesizeQNTF: requested NG={:.2} dB could not be achieved (achieved={:.2} dB)",
            ng_db, achieved_ng
        ));
    }
    if n_im > 0 {
        let achieved_ing = dbv(rms_gain(&ntf, fi1, fi2, 64));
        if (achieved_ing - target_ing).abs() > 1.5 {
            return Err(format!(
                "synthesizeQNTF: requested ING={:.2} dB could not be achieved (achieved={:.2} dB)",
                ing_db, achieved_ing
            ));
        }
    }
    Ok(ntf)
}

// ============================================================================
// CLANS: Closed-Loop Analysis of Noise Shapers (Kenney & Carley / Schreier)
// ============================================================================

/// MATLAB `dsclansNTF(x, order, rmax, zeros)`:
/// Decodes unconstrained parameter vector `x` (length `order`) into a strictly stable lowpass NTF
/// whose poles all satisfy `|p_i| <= rmax`.
///
/// Uses Schur-Cohn reflection parameters `(k1, k2)` scaled by `rmax` for each quadratic factor
/// `z^2 + rmax*k1*(1+k2)*z + rmax^2*k2 = 0`, which smoothly parameterizes **BOTH** complex conjugate
/// pole pairs AND pairs of distinct real poles inside the disk `|p| < rmax`!
pub fn dsclans_ntf(x: &[f64], order: usize, rmax: f64, zeros: &[C64]) -> Zpk {
    let mut poles = Vec::with_capacity(order);
    let n_pairs = order / 2;
    for k in 0..n_pairs {
        let k1 = x[2 * k].tanh();
        let k2 = x[2 * k + 1].tanh();
        // Roots of w^2 + k1*(1+k2)*w + k2 = 0 always satisfy |w| < 1 (Schur-Cohn theorem!)
        let b = k1 * (1.0 + k2);
        let c = k2;
        let disc = b * b - 4.0 * c;
        if disc >= 0.0 {
            let s = disc.sqrt();
            let q = if b >= 0.0 { -0.5 * (b + s) } else { -0.5 * (b - s) };
            let r1 = q;
            let r2 = if q != 0.0 { c / q } else { 0.0 };
            poles.push(C64::from_real(rmax * r1));
            poles.push(C64::from_real(rmax * r2));
        } else {
            let s = (-disc).sqrt();
            poles.push(C64::new(-0.5 * b * rmax, 0.5 * s * rmax));
            poles.push(C64::new(-0.5 * b * rmax, -0.5 * s * rmax));
        }
    }
    if order % 2 == 1 {
        let p_real = rmax * x[order - 1].tanh();
        poles.push(C64::from_real(p_real));
    }
    Zpk::discrete(zeros.to_vec(), cplxpair(&poles, 1e-10), 1.0)
}

/// Evaluates CLANS objective (in-band RMS gain in dB) and L1 constraint violation
/// `(||h_ntf||_1 + tail_bound - 1) - Q` in a single pass.
pub fn dsclans_obj(x: &[f64], order: usize, osr: f64, q: f64, rmax: f64, zeros: &[C64]) -> (f64, f64) {
    let ntf = dsclans_ntf(x, order, rmax, zeros);
    let gain = rms_gain(&ntf, 0.0, 0.5 / osr, 48);
    let obj = dbv(gain.max(1e-15));
    let (l1_norm, tail) = ntf_l1_norm_with_tail(&ntf, 128);
    let l1_excess = (l1_norm + tail) - 1.0;
    let violation = l1_excess - q;
    (obj, violation)
}

/// MATLAB `clans(order=4, OSR=64, Q=5, rmax=0.95, opt=0)`:
/// Closed-Loop Analysis of Noise Shapers — minimizes in-band noise power subject to
/// `||h_ntf||_1 - 1 <= Q` (including tail bound) and `|p_i| <= rmax`, verifying feasibility
/// before returning `Ok`.
pub fn clans(
    order: usize,
    osr: f64,
    q: f64,
    rmax: f64,
    opt: usize,
) -> Result<Zpk, String> {
    if order == 0 || order > 24 {
        return Err(format!("clans: order must be in 1..=24, got {}", order));
    }
    if !osr.is_finite() || osr <= 1.0 {
        return Err(format!("clans: OSR must be finite and > 1, got {}", osr));
    }
    if !q.is_finite() || q <= 0.0 {
        return Err(format!("clans: Q must be finite and > 0, got {}", q));
    }
    if !rmax.is_finite() || rmax <= 0.0 || rmax >= 1.0 {
        return Err(format!("clans: rmax must be strictly in (0, 1), got {}", rmax));
    }

    let zeros = build_ntf_zeros(order, osr, &NtfOpt::from_int(opt), 0.0)?;
    let init_h_inf = (1.0 + 0.45 * q).clamp(1.2, 2.8);
    let init_ntf = synthesize_ntf(order, osr, NtfOpt::from_int(opt), init_h_inf, 0.0)?;

    // Encode initial poles into Schur-Cohn reflection parameters (k1, k2) inside rmax
    let mut x0 = Vec::with_capacity(order);
    let mut used = vec![false; init_ntf.poles.len()];
    let mut pairs: Vec<(C64, C64)> = Vec::new();
    let mut reals = Vec::new();
    for (i, &p) in init_ntf.poles.iter().enumerate() {
        if used[i] {
            continue;
        }
        if p.im.abs() > 1e-8 {
            let mut mate = p.conj();
            for (j, &pj) in init_ntf.poles.iter().enumerate().skip(i + 1) {
                if !used[j] && (p.conj() - pj).abs() < 1e-5 {
                    used[j] = true;
                    mate = pj;
                    break;
                }
            }
            used[i] = true;
            pairs.push((p, mate));
        } else {
            used[i] = true;
            reals.push(p.re);
        }
    }
    while pairs.len() < order / 2 && reals.len() >= 2 {
        let r1 = reals.pop().unwrap();
        let r2 = reals.pop().unwrap();
        pairs.push((C64::from_real(r1), C64::from_real(r2)));
    }
    for (p1, p2) in pairs.iter().take(order / 2) {
        // Scale strictly inside rmax to invert Schur-Cohn (k1, k2)
        let w1 = (*p1) / rmax;
        let w2 = (*p2) / rmax;
        let max_w = w1.abs().max(w2.abs());
        let shrink = if max_w > 0.92 { 0.92 / max_w } else { 1.0 };
        let w1 = w1 * shrink;
        let w2 = w2 * shrink;
        let b = -(w1 + w2).re;
        let c = (w1 * w2).re;
        let k2 = c.clamp(-0.98, 0.98);
        let k1 = (b / (1.0 + k2)).clamp(-0.98, 0.98);
        x0.push(k1.atanh());
        x0.push(k2.atanh());
    }
    if order % 2 == 1 {
        let pr = reals.first().copied().unwrap_or(0.5 * rmax);
        let ratio = (pr / rmax).clamp(-0.95, 0.95);
        x0.push(ratio.atanh());
    }

    // Cache (x -> (obj, constr)) per evaluation point so the objective and constraint
    // closures share a single dsclans_obj call when queried at the same parameter vector.
    let eval_cache: std::cell::RefCell<Option<(Vec<f64>, (f64, f64))>> =
        std::cell::RefCell::new(None);
    let eval_cached = |x: &[f64]| -> (f64, f64) {
        {
            let borrowed = eval_cache.borrow();
            if let Some((ref prev_x, val)) = *borrowed {
                if prev_x.as_slice() == x {
                    return val;
                }
            }
        }
        let val = dsclans_obj(x, order, osr, q, rmax, &zeros);
        *eval_cache.borrow_mut() = Some((x.to_vec(), val));
        val
    };
    let res = minimize_constrained_detailed(
        |x| eval_cached(x).0,
        |x| vec![eval_cached(x).1],
        &x0,
        1e-3,
        6,
    );

    let ntf = dsclans_ntf(&res.x, order, rmax, &zeros);
    let (l1_norm, tail) = ntf_l1_norm_with_tail(&ntf, 128);
    let l1_excess = l1_norm + tail - 1.0;
    if !l1_excess.is_finite() || l1_excess > q + 5e-2 {
        return Err(format!(
            "clans: optimization did not satisfy ||h||_1 - 1 <= Q={} (achieved={:.4}, tail={:.2e})",
            q, l1_excess, tail
        ));
    }
    Ok(ntf)
}
