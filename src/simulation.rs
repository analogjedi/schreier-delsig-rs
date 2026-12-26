// SPDX-License-Identifier: MPL-2.0
//! High-performance time-domain Delta-Sigma Modulator simulators and SNR predictors
//! matching Richard Schreier's MATLAB Delta Sigma Toolbox (`delsig`).
//!
//! Features:
//! - Post-update state recording `xn[state][t] = x[t+1]` matching Schreier's `simulateDSM.m`
//! - Zero-allocation stack-buffered inner loops + precomputed `Radix2Plan` and per-worker FFT
//!   buffers for high-throughput parallel SNR sweeps
//! - Fallible validated entry points (`try_simulate_*`, `try_predict_snr`) rejecting invalid
//!   dimensions, `D2 != 0` algebraic loops, bad `x0`, and out-of-range `f0`/`osr`
//! - Exact direct-band Gauss-Legendre integration + Schreier lowpass DC (`f0 == 0`) and
//!   bandpass sine (`f0 != 0`) branches in `predictSNR`

use crate::lti::{try_partition_abcd, try_partition_abcd_complex, Zpk};
use crate::math::fft::Radix2Plan;
use crate::math::poly::cplxpair;
use crate::math::special::{erf, erfinv, gauss_legendre};
use crate::math::{C64, CMatrix, Matrix};
use crate::utils::{calculate_snr, dbp, ds_f1f2, ds_quantize_scalar, peak_snr, undbv};
use std::f64::consts::PI;

/// Maximum recorded state-history elements (`order * n_samples`) to prevent multi-GB OOMs (F04).
pub const MAX_STATE_HISTORY_ELEMS: usize = 16_000_000;
/// Maximum uniform quantizer levels supported in simulation sweeps (R3-02).
pub const MAX_SIM_NLEV: usize = 65_536;
/// Hard 128 MiB sweep + pipeline-retained workspace budget for parallel `simulateSNR` / `simulateQSNR` (R5-03).
pub const SWEEP_WORKSPACE_BUDGET_BYTES: usize = 128 * 1024 * 1024;

/// Validate that a discrete-time `Zpk` represents a real-coefficient discrete-time transfer function:
/// - discrete-time (`ts != 0.0`), finite real gain `k` (`|Im(k)| <= 1e-8 * max(1, |Re(k)|)`),
/// - all zeros and poles finite and strictly paired in complex-conjugate pairs (resolving F13).
pub fn validate_real_zpk(tf: &Zpk, ctx: &str) -> Result<(), String> {
    if !tf.is_discrete() {
        return Err(format!("{}: expected discrete-time ZPK (ts != 0), got ts={}", ctx, tf.ts));
    }
    if !tf.k.is_finite() {
        return Err(format!("{}: transfer gain k is non-finite", ctx));
    }
    if tf.k.im.abs() > 1e-8 * tf.k.re.abs().max(1.0) {
        return Err(format!(
            "{}: complex gain k={} invalid for real system (use quadrature simulator)",
            ctx, tf.k
        ));
    }
    for (label, roots) in [("zero", &tf.zeros), ("pole", &tf.poles)] {
        if roots.iter().any(|r| !r.is_finite()) {
            return Err(format!("{}: contains non-finite {}", ctx, label));
        }
        let paired = cplxpair(roots, 1e-7);
        let mut i = 0;
        while i < paired.len() {
            let r = paired[i];
            if r.im.abs() > 1e-7 {
                let scale = r.abs().max(1.0);
                if i + 1 >= paired.len() || (paired[i + 1] - r.conj()).abs() > 1e-5 * scale {
                    return Err(format!(
                        "{}: complex {} {} lacks complex-conjugate partner for real-valued system",
                        ctx, label, r
                    ));
                }
                i += 2;
            } else {
                i += 1;
            }
        }
    }
    Ok(())
}

/// Prepared real second-order-section (SOS) + optional 1st-order cascade representation of any
/// monic causal real NTF `H(z)` of arbitrary order (including general non-unit-circle zeros and
/// orders `> 8` up to `32+` without polynomial expansion loss!).
///
/// State coordinates: `[x_{0,0}, x_{0,1}, ..., x_{S-1,0}, x_{S-1,1}, (x_first)]` in transposed
/// biquad cascade basis of `H(z) - 1`.
#[derive(Clone, Debug)]
pub struct PreparedRealNtfSos {
    pub order: usize,
    /// `(b1 - a1, b2 - a2, a1, a2)` for each 2nd-order section `(z^2 + b1 z + b2)/(z^2 + a1 z + a2)`.
    pub biquads: Vec<(f64, f64, f64, f64)>,
    /// `(b1 - a1, a1)` for trailing 1st-order section `(z + b1)/(z + a1)` when `order` is odd.
    pub first_order: Option<(f64, f64)>,
}

impl PreparedRealNtfSos {
    pub fn from_ntf(ntf: &Zpk, ctx: &str) -> Result<Self, String> {
        validate_real_zpk(ntf, ctx)?;
        if (ntf.k.re - 1.0).abs() > 1e-6 {
            return Err(format!("{}: monic causal NTF requires k = 1, got {}", ctx, ntf.k));
        }
        if ntf.zeros.len() != ntf.poles.len() {
            return Err(format!(
                "{}: NTF zeros ({}) and poles ({}) lengths must match",
                ctx,
                ntf.zeros.len(),
                ntf.poles.len()
            ));
        }
        let order = ntf.order();
        if order == 0 {
            return Ok(Self {
                order: 0,
                biquads: Vec::new(),
                first_order: None,
            });
        }

        let split_factors = |roots: &[C64]| -> (Vec<(f64, f64)>, Vec<f64>) {
            let paired = cplxpair(roots, 1e-7);
            let mut quads = Vec::new();
            let mut lins = Vec::new();
            let mut i = 0;
            while i < paired.len() {
                let r = paired[i];
                if r.im.abs() > 1e-7 {
                    quads.push((-2.0 * r.re, r.norm_sqr()));
                    i += 2;
                } else {
                    lins.push(-r.re);
                    i += 1;
                }
            }
            // Pair real linear factors `(z + c1)(z + c2) = z^2 + (c1+c2)z + c1*c2` until 0 or 1 remains
            while lins.len() >= 2 {
                let c2 = lins.pop().unwrap();
                let c1 = lins.pop().unwrap();
                quads.push((c1 + c2, c1 * c2));
            }
            (quads, lins)
        };

        let (z_quads, z_lins) = split_factors(&ntf.zeros);
        let (p_quads, p_lins) = split_factors(&ntf.poles);
        debug_assert_eq!(z_quads.len(), order / 2);
        debug_assert_eq!(p_quads.len(), order / 2);
        debug_assert_eq!(z_lins.len(), order % 2);
        debug_assert_eq!(p_lins.len(), order % 2);

        let mut biquads = Vec::with_capacity(order / 2);
        for ((b1, b2), (a1, a2)) in z_quads.into_iter().zip(p_quads.into_iter()) {
            biquads.push((b1 - a1, b2 - a2, a1, a2));
        }
        let first_order = if order % 2 == 1 {
            let b1 = z_lins[0];
            let a1 = p_lins[0];
            Some((b1 - a1, a1))
        } else {
            None
        };
        Ok(Self {
            order,
            biquads,
            first_order,
        })
    }
}

/// Result of `simulateDSM` (single-quantizer).
#[derive(Clone, Debug)]
pub struct DsmSimResult {
    /// Quantizer output sequence `v[0..N]`.
    pub v: Vec<f64>,
    /// Post-update internal state trajectory `xn[state][t] = x[t+1]` (`order x N`) when recorded.
    pub xn: Vec<Vec<f64>>,
    /// Maximum absolute magnitude attained by each state `xmax[0..order]`.
    pub xmax: Vec<f64>,
    /// Quantizer input sequence `y[0..N]`.
    pub y: Vec<f64>,
    /// Final state vector at sample `N`.
    pub x_final: Vec<f64>,
}

/// Multi-quantizer simulation result (for MASH or multi-loop `ABCD` matrices).
#[derive(Clone, Debug)]
pub struct MultiDsmSimResult {
    /// `v[quantizer][sample]` (`nq x N`).
    pub v: Vec<Vec<f64>>,
    /// Post-update state trajectory `xn[state][sample]` (`order x N`).
    pub xn: Vec<Vec<f64>>,
    /// `xmax[state]` (`order`).
    pub xmax: Vec<f64>,
    /// `y[quantizer][sample]` (`nq x N`).
    pub y: Vec<Vec<f64>>,
}

/// Modulator specification accepted by `simulateSNR` and `simulateDSM`.
#[derive(Clone, Debug)]
pub enum ModulatorSpec {
    Abcd(Matrix),
    Ntf(Zpk),
}

/// Fast zero-allocation inner loop for single-quantizer `simulateDSM(u, ABCD, nlev, x0)`
/// specialized for `order <= 16` using stack buffers.
/// Records post-update states `xn[i][t] = x[t+1]` matching Schreier's `simulateDSM.m`.
fn simulate_dsm_abcd_fast_stack(
    u: &[f64],
    a: &Matrix,
    b1: &[f64],
    b2: &[f64],
    c: &[f64],
    d1: f64,
    nlev: usize,
    x0: Option<&[f64]>,
    record_states: bool,
) -> DsmSimResult {
    let order = a.rows;
    let n_samp = u.len();
    debug_assert!(order <= 16);

    let mut x = [0.0_f64; 16];
    let mut x_next = [0.0_f64; 16];
    let mut xmax = [0.0_f64; 16];
    if let Some(init) = x0 {
        for i in 0..order {
            x[i] = init[i];
            xmax[i] = init[i].abs();
        }
    }

    let mut a_flat = [0.0_f64; 256];
    for i in 0..order {
        for j in 0..order {
            a_flat[i * order + j] = a[(i, j)];
        }
    }
    let mut b1_s = [0.0_f64; 16];
    let mut b2_s = [0.0_f64; 16];
    let mut c_s = [0.0_f64; 16];
    for i in 0..order {
        b1_s[i] = b1[i];
        b2_s[i] = b2[i];
        c_s[i] = c[i];
    }

    let mut v = Vec::with_capacity(n_samp);
    let mut y = Vec::with_capacity(n_samp);
    let mut xn = if record_states {
        vec![Vec::with_capacity(n_samp); order]
    } else {
        Vec::new()
    };

    for &ut in u {
        let mut yt = d1 * ut;
        for j in 0..order {
            yt += c_s[j] * x[j];
        }
        let vt = ds_quantize_scalar(yt, nlev);
        y.push(yt);
        v.push(vt);

        for i in 0..order {
            let row_off = i * order;
            let mut acc = b1_s[i] * ut + b2_s[i] * vt;
            for j in 0..order {
                acc += a_flat[row_off + j] * x[j];
            }
            x_next[i] = acc;
            let ax = acc.abs();
            if ax > xmax[i] {
                xmax[i] = ax;
            }
        }
        x[..order].copy_from_slice(&x_next[..order]);

        // Schreier convention: record updated state x[t+1]
        if record_states {
            for i in 0..order {
                xn[i].push(x[i]);
            }
        }
    }

    DsmSimResult {
        v,
        xn,
        xmax: xmax[..order].to_vec(),
        y,
        x_final: x[..order].to_vec(),
    }
}

/// Fallible, validated MATLAB `simulateDSM(u, ABCD, nlev=2, x0=zeros(order,1))`.
/// Rejects malformed `ABCD`, nonzero `D2` algebraic loops, invalid `nlev`, non-finite `u`, or mismatched `x0`.
pub fn try_simulate_dsm_abcd_opts(
    u: &[f64],
    abcd: &Matrix,
    nlev: usize,
    x0: Option<&[f64]>,
    record_states: bool,
) -> Result<DsmSimResult, String> {
    if !(2..=MAX_SIM_NLEV).contains(&nlev) {
        return Err(format!(
            "simulateDSM: nlev must be in 2..={}, got {}",
            MAX_SIM_NLEV, nlev
        ));
    }
    if !u.iter().all(|v| v.is_finite()) {
        return Err("simulateDSM: input signal u contains non-finite values".to_string());
    }
    let (a, b, c, d) = try_partition_abcd(abcd, 2)?;
    let order = a.rows;
    if order == 0 || c.rows != 1 || d.rows != 1 || d.cols != 2 {
        return Err(format!(
            "simulateDSM: expected single-quantizer (n+1)x(n+2) ABCD with n>=1, got {}x{}",
            abcd.rows, abcd.cols
        ));
    }
    if d[(0, 1)].abs() > 1e-12 {
        return Err(format!(
            "simulateDSM: nonzero quantizer direct feedthrough D2 = {} creates an unsupported algebraic loop",
            d[(0, 1)]
        ));
    }
    if let Some(init) = x0 {
        if init.len() != order {
            return Err(format!(
                "simulateDSM: x0 length {} must match ABCD state order {}",
                init.len(),
                order
            ));
        }
        if !init.iter().all(|v| v.is_finite()) {
            return Err("simulateDSM: x0 contains non-finite entries".to_string());
        }
    }

    if record_states {
        let ok_mem = order
            .checked_mul(u.len())
            .is_some_and(|elems| elems <= MAX_STATE_HISTORY_ELEMS);
        if !ok_mem {
            return Err(format!(
                "simulateDSM: recorded state matrix {}x{} exceeds memory budget ({} elements); pass record_states=false",
                order,
                u.len(),
                MAX_STATE_HISTORY_ELEMS
            ));
        }
    }

    let b1 = b.col(0);
    let b2 = b.col(1);
    let c_row = c.row(0);
    let d1 = d[(0, 0)];

    if order <= 16 {
        return Ok(simulate_dsm_abcd_fast_stack(
            u,
            &a,
            &b1,
            &b2,
            c_row,
            d1,
            nlev,
            x0,
            record_states,
        ));
    }

    let n_samp = u.len();
    let mut x = vec![0.0; order];
    let mut x_next = vec![0.0; order];
    let mut xmax = vec![0.0; order];
    if let Some(init) = x0 {
        for i in 0..order {
            x[i] = init[i];
            xmax[i] = init[i].abs();
        }
    }
    let mut v = Vec::with_capacity(n_samp);
    let mut y = Vec::with_capacity(n_samp);
    let mut xn = if record_states {
        vec![Vec::with_capacity(n_samp); order]
    } else {
        Vec::new()
    };

    for &ut in u {
        let mut yt = d1 * ut;
        for j in 0..order {
            yt += c_row[j] * x[j];
        }
        let vt = ds_quantize_scalar(yt, nlev);
        y.push(yt);
        v.push(vt);
        for i in 0..order {
            let mut acc = b1[i] * ut + b2[i] * vt;
            for j in 0..order {
                acc += a[(i, j)] * x[j];
            }
            x_next[i] = acc;
            let ax = acc.abs();
            if ax > xmax[i] {
                xmax[i] = ax;
            }
        }
        x.copy_from_slice(&x_next);
        if record_states {
            for i in 0..order {
                xn[i].push(x[i]);
            }
        }
    }

    Ok(DsmSimResult {
        v,
        xn,
        xmax,
        y,
        x_final: x,
    })
}

pub fn simulate_dsm_abcd(
    u: &[f64],
    abcd: &Matrix,
    nlev: usize,
    x0: Option<&[f64]>,
) -> DsmSimResult {
    try_simulate_dsm_abcd_opts(u, abcd, nlev, x0, true).expect("simulateDSM(ABCD) failed")
}

pub fn simulate_dsm_abcd_opts(
    u: &[f64],
    abcd: &Matrix,
    nlev: usize,
    x0: Option<&[f64]>,
    record_states: bool,
) -> DsmSimResult {
    try_simulate_dsm_abcd_opts(u, abcd, nlev, x0, record_states)
        .expect("simulateDSM(ABCD) failed")
}

/// Fallible multi-quantizer `simulateDSM(u, ABCD, nlevs, x0)` for MASH / multi-loop systems.
/// Rejects invalid dimensions, upper-triangular/diagonal algebraic quantizer loops `D2[q, k>=q] != 0`,
/// and mismatched `x0` / `u` lengths. Records post-update states `xn[i][t] = x[t+1]`.
pub fn try_simulate_dsm_multi(
    u: &[Vec<f64>],
    abcd: &Matrix,
    nlevs: &[usize],
    x0: Option<&[f64]>,
) -> Result<MultiDsmSimResult, String> {
    let nu = u.len();
    let nq = nlevs.len();
    if nq == 0 {
        return Err("simulateDSM(multi): nlevs must be non-empty".to_string());
    }
    if nlevs.iter().any(|&l| l < 2) {
        return Err("simulateDSM(multi): every nlev must be >= 2".to_string());
    }
    let n_samp = if nu > 0 { u[0].len() } else { 0 };
    if u.iter().any(|row| row.len() != n_samp || !row.iter().all(|v| v.is_finite())) {
        return Err("simulateDSM(multi): input rows must have equal length and finite values".to_string());
    }
    let (a, b, c, d) = try_partition_abcd(abcd, nu + nq)?;
    let order = a.rows;
    if c.rows != nq || d.rows != nq || d.cols != nu + nq {
        return Err(format!(
            "simulateDSM(multi): expected (n+{})x(n+{}) ABCD, got {}x{}",
            nq,
            nu + nq,
            abcd.rows,
            abcd.cols
        ));
    }
    // Check strictly lower-triangular D2 (causal MASH cascade only; no self/future algebraic loops)
    for q in 0..nq {
        for k in q..nq {
            if d[(q, nu + k)].abs() > 1e-12 {
                return Err(format!(
                    "simulateDSM(multi): unsupported non-causal direct quantizer coupling D2[{}, {}] = {}",
                    q,
                    k,
                    d[(q, nu + k)]
                ));
            }
        }
    }
    if let Some(init) = x0 {
        if init.len() != order || !init.iter().all(|v| v.is_finite()) {
            return Err("simulateDSM(multi): invalid x0 length or non-finite values".to_string());
        }
    }

    let mut x = vec![0.0; order];
    let mut x_next = vec![0.0; order];
    let mut xmax = vec![0.0; order];
    if let Some(init) = x0 {
        for i in 0..order {
            x[i] = init[i];
            xmax[i] = init[i].abs();
        }
    }

    let mut v = vec![Vec::with_capacity(n_samp); nq];
    let mut y = vec![Vec::with_capacity(n_samp); nq];
    let mut xn = vec![Vec::with_capacity(n_samp); order];
    let mut vt_cur = vec![0.0; nq];

    for t in 0..n_samp {
        for q in 0..nq {
            let mut yq = 0.0;
            for j in 0..order {
                yq += c[(q, j)] * x[j];
            }
            for k in 0..nu {
                yq += d[(q, k)] * u[k][t];
            }
            for k in 0..q {
                yq += d[(q, nu + k)] * vt_cur[k];
            }
            let vq = ds_quantize_scalar(yq, nlevs[q]);
            vt_cur[q] = vq;
            y[q].push(yq);
            v[q].push(vq);
        }
        for i in 0..order {
            let mut acc = 0.0;
            for j in 0..order {
                acc += a[(i, j)] * x[j];
            }
            for k in 0..nu {
                acc += b[(i, k)] * u[k][t];
            }
            for q in 0..nq {
                acc += b[(i, nu + q)] * vt_cur[q];
            }
            x_next[i] = acc;
            xmax[i] = xmax[i].max(acc.abs());
        }
        x.copy_from_slice(&x_next);
        for i in 0..order {
            xn[i].push(x[i]);
        }
    }

    Ok(MultiDsmSimResult { v, xn, xmax, y })
}

pub fn simulate_dsm_multi(
    u: &[Vec<f64>],
    abcd: &Matrix,
    nlevs: &[usize],
    x0: Option<&[f64]>,
) -> MultiDsmSimResult {
    try_simulate_dsm_multi(u, abcd, nlevs, x0).expect("simulateDSM(multi) failed")
}

/// Fallible MATLAB `simulateDSM(u, ntf, nlev=2, x0=None)`:
/// Numerically stable paired real second-order-section (SOS) cascade simulation of ANY monic,
/// causal, real-valued discrete-time NTF (`order = 0..=32+`, including general off-circle zeros
/// such as `(z - 0.5)^9 / z^9`, without requiring `CRFB` realizability or high-order polynomial
/// expansion!). Strictly rejects non-conjugate complex NTFs (resolving F13).
///
/// State coordinates: `[x_{0,0}, x_{0,1}, ..., x_{S-1,0}, x_{S-1,1}, (x_first)]` in the transposed
/// SOS cascade realization of `H(z) - 1`, recording post-update `xn[i][t] = x[t+1]`.
pub fn try_simulate_dsm_ntf_opts(
    u: &[f64],
    ntf: &Zpk,
    nlev: usize,
    x0: Option<&[f64]>,
    record_states: bool,
) -> Result<DsmSimResult, String> {
    if !(2..=MAX_SIM_NLEV).contains(&nlev) {
        return Err(format!(
            "simulateDSM(NTF): nlev must be in 2..={}, got {}",
            MAX_SIM_NLEV, nlev
        ));
    }
    if !u.iter().all(|v| v.is_finite()) {
        return Err("simulateDSM(NTF): input u contains non-finite entries".to_string());
    }
    let sos = PreparedRealNtfSos::from_ntf(ntf, "simulateDSM(NTF)")?;
    let order = sos.order;
    let n_samp = u.len();
    if let Some(init) = x0 {
        if init.len() != order || !init.iter().all(|v| v.is_finite()) {
            return Err(format!(
                "simulateDSM(NTF): x0 length {} must equal NTF order {}",
                init.len(),
                order
            ));
        }
    }
    if record_states {
        let ok_mem = order
            .checked_mul(n_samp)
            .is_some_and(|elems| elems <= MAX_STATE_HISTORY_ELEMS);
        if !ok_mem {
            return Err(format!(
                "simulateDSM(NTF): recorded state matrix {}x{} exceeds memory budget ({} elements); pass record_states=false",
                order, n_samp, MAX_STATE_HISTORY_ELEMS
            ));
        }
    }

    if order == 0 {
        let v: Vec<f64> = u.iter().map(|&ut| ds_quantize_scalar(ut, nlev)).collect();
        return Ok(DsmSimResult {
            v,
            xn: Vec::new(),
            xmax: Vec::new(),
            y: u.to_vec(),
            x_final: Vec::new(),
        });
    }

    simulate_prepared_ntf_sos(u, &sos, nlev, x0, record_states)
}

fn simulate_prepared_ntf_sos(
    u: &[f64],
    sos: &PreparedRealNtfSos,
    nlev: usize,
    x0: Option<&[f64]>,
    record_states: bool,
) -> Result<DsmSimResult, String> {
    let order = sos.order;
    let n_samp = u.len();
    let n_biq = sos.biquads.len();

    let mut x = vec![0.0_f64; order];
    let mut xmax = vec![0.0_f64; order];
    if let Some(init) = x0 {
        x.copy_from_slice(init);
        for i in 0..order {
            xmax[i] = init[i].abs();
        }
    }

    let mut v = Vec::with_capacity(n_samp);
    let mut y = Vec::with_capacity(n_samp);
    let mut xn = if record_states {
        vec![Vec::with_capacity(n_samp); order]
    } else {
        Vec::new()
    };

    for &ut in u {
        let mut w_pred = 0.0_f64;
        for s in 0..n_biq {
            w_pred += x[2 * s];
        }
        if let Some((db1, _)) = sos.first_order {
            w_pred += db1 * x[order - 1];
        }

        let yt = ut + w_pred;
        let vt = ds_quantize_scalar(yt, nlev);
        let mut sig = vt - yt;
        y.push(yt);
        v.push(vt);

        for (s, &(db1, db2, a1, a2)) in sos.biquads.iter().enumerate() {
            let x0_s = x[2 * s];
            let x1_s = x[2 * s + 1];
            let out = sig + x0_s;
            let nx0 = x1_s + db1 * sig - a1 * x0_s;
            let nx1 = db2 * sig - a2 * x0_s;
            x[2 * s] = nx0;
            x[2 * s + 1] = nx1;
            let ax0 = nx0.abs();
            let ax1 = nx1.abs();
            if ax0 > xmax[2 * s] {
                xmax[2 * s] = ax0;
            }
            if ax1 > xmax[2 * s + 1] {
                xmax[2 * s + 1] = ax1;
            }
            sig = out;
        }
        if let Some((_, a1)) = sos.first_order {
            let xf = x[order - 1];
            let nxf = -a1 * xf + sig;
            x[order - 1] = nxf;
            let axf = nxf.abs();
            if axf > xmax[order - 1] {
                xmax[order - 1] = axf;
            }
        }

        if record_states {
            for i in 0..order {
                xn[i].push(x[i]);
            }
        }
    }

    Ok(DsmSimResult {
        v,
        xn,
        xmax,
        y,
        x_final: x,
    })
}

pub fn simulate_dsm_ntf(
    u: &[f64],
    ntf: &Zpk,
    nlev: usize,
    x0: Option<&[f64]>,
) -> DsmSimResult {
    try_simulate_dsm_ntf_opts(u, ntf, nlev, x0, true).expect("simulateDSM(NTF) failed")
}

pub fn simulate_dsm_ntf_opts(
    u: &[f64],
    ntf: &Zpk,
    nlev: usize,
    x0: Option<&[f64]>,
    record_states: bool,
) -> DsmSimResult {
    try_simulate_dsm_ntf_opts(u, ntf, nlev, x0, record_states).expect("simulateDSM(NTF) failed")
}

pub fn try_simulate_dsm(
    u: &[f64],
    spec: &ModulatorSpec,
    nlev: usize,
    x0: Option<&[f64]>,
    record_states: bool,
) -> Result<DsmSimResult, String> {
    match spec {
        ModulatorSpec::Abcd(abcd) => try_simulate_dsm_abcd_opts(u, abcd, nlev, x0, record_states),
        ModulatorSpec::Ntf(ntf) => try_simulate_dsm_ntf_opts(u, ntf, nlev, x0, record_states),
    }
}

pub fn simulate_dsm(
    u: &[f64],
    spec: &ModulatorSpec,
    nlev: usize,
    x0: Option<&[f64]>,
    record_states: bool,
) -> DsmSimResult {
    try_simulate_dsm(u, spec, nlev, x0, record_states).expect("simulateDSM failed")
}

// ============================================================================
// Quadrature (Complex) DSM Simulation: simulateQDSM
// ============================================================================

/// Result of `simulateQDSM`.
#[derive(Clone, Debug)]
pub struct QdsmSimResult {
    pub v: Vec<C64>,
    pub xn: Vec<Vec<C64>>,
    pub xmax: Vec<f64>,
    pub y: Vec<C64>,
    pub x_final: Vec<C64>,
}

/// Quadrature modulator specification.
#[derive(Clone, Debug)]
pub enum QModulatorSpec {
    Abcd(CMatrix),
    Ntf(Zpk),
}

/// Fallible MATLAB `simulateQDSM(u, ABCDq, nlev=2, x0=None)`.
pub fn try_simulate_qdsm_abcd(
    u: &[C64],
    abcd_q: &CMatrix,
    nlev: usize,
    x0: Option<&[C64]>,
    record_states: bool,
) -> Result<QdsmSimResult, String> {
    if !(2..=MAX_SIM_NLEV).contains(&nlev) {
        return Err(format!(
            "simulateQDSM: nlev must be in 2..={}, got {}",
            MAX_SIM_NLEV, nlev
        ));
    }
    if !u.iter().all(|z| z.is_finite()) {
        return Err("simulateQDSM: input u contains non-finite entries".to_string());
    }
    let (a, b, c, d) = try_partition_abcd_complex(abcd_q, 2)?;
    let order = a.rows;
    if order == 0 || c.rows != 1 || d.rows != 1 || d.cols != 2 {
        return Err(format!(
            "simulateQDSM: expected (n+1)x(n+2) complex ABCD with n>=1, got {}x{}",
            abcd_q.rows, abcd_q.cols
        ));
    }
    if d[(0, 1)].abs() > 1e-12 {
        return Err("simulateQDSM: nonzero D2 algebraic loop is unsupported".to_string());
    }
    if let Some(init) = x0 {
        if init.len() != order || !init.iter().all(|z| z.is_finite()) {
            return Err("simulateQDSM: invalid x0 length or non-finite values".to_string());
        }
    }

    let n_samp = u.len();
    let mut x = vec![C64::ZERO; order];
    let mut x_next = vec![C64::ZERO; order];
    let mut xmax = vec![0.0_f64; order];
    if let Some(init) = x0 {
        for i in 0..order {
            x[i] = init[i];
            xmax[i] = init[i].abs();
        }
    }

    let b1: Vec<C64> = (0..order).map(|i| b[(i, 0)]).collect();
    let b2: Vec<C64> = (0..order).map(|i| b[(i, 1)]).collect();
    let c_row: Vec<C64> = (0..order).map(|j| c[(0, j)]).collect();
    let d1 = d[(0, 0)];

    let mut v = Vec::with_capacity(n_samp);
    let mut y = Vec::with_capacity(n_samp);
    let mut xn = if record_states {
        vec![Vec::with_capacity(n_samp); order]
    } else {
        Vec::new()
    };

    for &ut in u {
        let mut yt = d1 * ut;
        for j in 0..order {
            yt += c_row[j] * x[j];
        }
        let vt = C64::new(
            ds_quantize_scalar(yt.re, nlev),
            ds_quantize_scalar(yt.im, nlev),
        );
        y.push(yt);
        v.push(vt);
        for i in 0..order {
            let mut acc = b1[i] * ut + b2[i] * vt;
            for j in 0..order {
                acc += a[(i, j)] * x[j];
            }
            x_next[i] = acc;
            let ax = acc.abs();
            if ax > xmax[i] {
                xmax[i] = ax;
            }
        }
        x.copy_from_slice(&x_next);
        if record_states {
            for i in 0..order {
                xn[i].push(x[i]);
            }
        }
    }

    Ok(QdsmSimResult {
        v,
        xn,
        xmax,
        y,
        x_final: x,
    })
}

pub fn simulate_qdsm_abcd(
    u: &[C64],
    abcd_q: &CMatrix,
    nlev: usize,
    x0: Option<&[C64]>,
    record_states: bool,
) -> QdsmSimResult {
    try_simulate_qdsm_abcd(u, abcd_q, nlev, x0, record_states).expect("simulateQDSM(ABCD) failed")
}

/// Fallible MATLAB `simulateQDSM(u, ntf, nlev=2, x0=None)`:
/// Handles `order == 0` safely (no indexing panic!) and validates monic NTF & `x0`.
pub fn try_simulate_qdsm_ntf(
    u: &[C64],
    ntf: &Zpk,
    nlev: usize,
    x0: Option<&[C64]>,
    record_states: bool,
) -> Result<QdsmSimResult, String> {
    if !(2..=MAX_SIM_NLEV).contains(&nlev) {
        return Err(format!(
            "simulateQDSM(NTF): nlev must be in 2..={}, got {}",
            MAX_SIM_NLEV, nlev
        ));
    }
    if !u.iter().all(|z| z.is_finite()) {
        return Err("simulateQDSM(NTF): input u contains non-finite entries".to_string());
    }
    if !ntf.k.is_finite() || (ntf.k - C64::ONE).abs() > 1e-6 {
        return Err(format!(
            "simulateQDSM(NTF): monic causal NTF requires k = 1, got {}",
            ntf.k
        ));
    }
    if ntf.zeros.len() != ntf.poles.len() {
        return Err(format!(
            "simulateQDSM(NTF): NTF zeros ({}) and poles ({}) counts must match",
            ntf.zeros.len(),
            ntf.poles.len()
        ));
    }
    if !ntf.zeros.iter().all(|z| z.is_finite()) || !ntf.poles.iter().all(|p| p.is_finite()) {
        return Err("simulateQDSM(NTF): NTF contains non-finite zeros or poles".to_string());
    }
    let order = ntf.order();
    let n_samp = u.len();
    if let Some(init) = x0 {
        if init.len() != order || !init.iter().all(|z| z.is_finite()) {
            return Err("simulateQDSM(NTF): invalid x0 length or non-finite values".to_string());
        }
    }
    if record_states {
        let ok_mem = order
            .checked_mul(n_samp)
            .is_some_and(|elems| elems <= MAX_STATE_HISTORY_ELEMS);
        if !ok_mem {
            return Err(format!(
                "simulateQDSM(NTF): recorded state matrix {}x{} exceeds memory budget ({} elements)",
                order, n_samp, MAX_STATE_HISTORY_ELEMS
            ));
        }
    }
    if order == 0 {
        let v: Vec<C64> = u
            .iter()
            .map(|&ut| {
                C64::new(
                    ds_quantize_scalar(ut.re, nlev),
                    ds_quantize_scalar(ut.im, nlev),
                )
            })
            .collect();
        return Ok(QdsmSimResult {
            v,
            xn: Vec::new(),
            xmax: Vec::new(),
            y: u.to_vec(),
            x_final: Vec::new(),
        });
    }

    // 1st-order complex cascade S_i(z) = (z - z_i)/(z - p_i) = 1 + (p_i - z_i)/(z - p_i)
    // (accurate up to order 32+ without Direct-Form polynomial expansion roundoff!)
    let dz: Vec<C64> = (0..order).map(|i| ntf.poles[i] - ntf.zeros[i]).collect();
    let mut s = vec![C64::ZERO; order];
    let mut xmax = vec![0.0_f64; order];
    if let Some(init) = x0 {
        for i in 0..order {
            s[i] = init[i];
            xmax[i] = init[i].abs();
        }
    }

    let mut v = Vec::with_capacity(n_samp);
    let mut y = Vec::with_capacity(n_samp);
    let mut xn = if record_states {
        vec![Vec::with_capacity(n_samp); order]
    } else {
        Vec::new()
    };

    for &ut in u {
        let mut w_pred = C64::ZERO;
        for i in 0..order {
            w_pred += dz[i] * s[i];
        }
        let yt = ut + w_pred;
        let vt = C64::new(
            ds_quantize_scalar(yt.re, nlev),
            ds_quantize_scalar(yt.im, nlev),
        );
        let e = vt - yt;
        y.push(yt);
        v.push(vt);
        let mut sig = e;
        for i in 0..order {
            let s_cur = s[i];
            let out = sig + dz[i] * s_cur;
            let ns = ntf.poles[i] * s_cur + sig;
            s[i] = ns;
            let ans = ns.abs();
            if ans > xmax[i] {
                xmax[i] = ans;
            }
            sig = out;
        }
        if record_states {
            for i in 0..order {
                xn[i].push(s[i]);
            }
        }
    }
    Ok(QdsmSimResult {
        v,
        xn,
        xmax,
        y,
        x_final: s,
    })
}

pub fn simulate_qdsm_ntf(
    u: &[C64],
    ntf: &Zpk,
    nlev: usize,
    x0: Option<&[C64]>,
    record_states: bool,
) -> QdsmSimResult {
    try_simulate_qdsm_ntf(u, ntf, nlev, x0, record_states).expect("simulateQDSM(NTF) failed")
}

// ============================================================================
// Parallelized SNR Sweeps: simulateSNR & simulateQSNR
// ============================================================================

/// Result of `simulateSNR` / `simulateQSNR`.
#[derive(Clone, Debug)]
pub struct SnrSweepResult {
    pub snr: Vec<f64>,
    pub amp: Vec<f64>,
    pub peak_snr: f64,
    pub peak_amp: f64,
    pub test_freq: f64,
    pub n_fft: usize,
}

/// Default amplitude sweep matching Schreier's `simulateSNR` (`[-120:10:-20, -15, -10:1:0]`).
pub fn default_snr_amps() -> Vec<f64> {
    let mut amps = Vec::new();
    let mut a = -120.0;
    while a <= -20.0 {
        amps.push(a);
        a += 10.0;
    }
    amps.push(-15.0);
    let mut a2 = -10.0;
    while a2 <= 0.0 {
        amps.push(a2);
        a2 += 1.0;
    }
    amps
}

/// Fallible, validated MATLAB `simulateSNR(arg, osr, amp=None, f0=0, nlev=2, f=None, k=13)`:
/// Uses a precomputed `Radix2Plan` and per-worker reusable simulation & FFT buffers (P2-6).
pub fn try_simulate_snr(
    spec: &ModulatorSpec,
    osr: f64,
    amp_opt: Option<&[f64]>,
    f0: f64,
    nlev: usize,
    f_opt: Option<f64>,
    k: usize,
) -> Result<SnrSweepResult, String> {
    try_simulate_snr_with_mem_hint(spec, osr, amp_opt, f0, nlev, f_opt, k, 0)
}

/// `try_simulate_snr` with an explicit hint of already-retained live bytes in the caller
/// (e.g. live retained `pipeline` outputs, R4-06) so worker concurrency stays within the
/// 128 MiB sweep + pipeline workspace budget.
#[allow(clippy::too_many_arguments)]
pub fn try_simulate_snr_with_mem_hint(
    spec: &ModulatorSpec,
    osr: f64,
    amp_opt: Option<&[f64]>,
    f0: f64,
    nlev: usize,
    f_opt: Option<f64>,
    k: usize,
    retained_bytes_hint: usize,
) -> Result<SnrSweepResult, String> {
    if !osr.is_finite() || osr <= 1.0 {
        return Err(format!("simulateSNR: osr must be finite and > 1, got {}", osr));
    }
    if !f0.is_finite() || f0 < 0.0 || f0 >= 0.5 {
        return Err(format!("simulateSNR: f0 must be in [0, 0.5), got {}", f0));
    }
    if !(2..=MAX_SIM_NLEV).contains(&nlev) {
        return Err(format!(
            "simulateSNR: nlev must be in 2..={}, got {}",
            MAX_SIM_NLEV, nlev
        ));
    }
    if !(6..=20).contains(&k) {
        return Err(format!("simulateSNR: k must be in 6..=20, got {}", k));
    }
    let amps: Vec<f64> = match amp_opt {
        Some(a) if !a.is_empty() => {
            if !a.iter().all(|v| v.is_finite()) {
                return Err("simulateSNR: amp contains non-finite values".to_string());
            }
            a.to_vec()
        }
        _ => default_snr_amps(),
    };
    if let Some(fu) = f_opt {
        if !fu.is_finite() || fu <= 0.0 || fu >= 0.5 {
            return Err(format!("simulateSNR: test frequency f must be in (0, 0.5), got {}", fu));
        }
    }

    // Pre-extract compact modulator parameters ONCE so BOTH `Abcd` and `Sos` stream directly into
    // `fft_buf` with ZERO `tone`, `win`, `u_buf`, `v_buf`, `sim.v`, or `sim.y` heap allocations
    // (cutting per-worker workspace to a single `fft_buf` of `n_fft * 16` bytes; resolving R5-03!).
    enum PreparedRealSpec {
        Abcd {
            order: usize,
            a: Matrix,
            b1: Vec<f64>,
            b2: Vec<f64>,
            c_row: Vec<f64>,
            d1: f64,
        },
        Sos(PreparedRealNtfSos),
    }
    let prepared = match spec {
        ModulatorSpec::Abcd(abcd) => {
            let _ = try_simulate_dsm_abcd_opts(&[0.0], abcd, nlev, None, false)?;
            let (a, b, c, d) = try_partition_abcd(abcd, 2)?;
            let order = a.rows;
            PreparedRealSpec::Abcd {
                order,
                b1: (0..order).map(|i| b[(i, 0)]).collect(),
                b2: (0..order).map(|i| b[(i, 1)]).collect(),
                c_row: (0..order).map(|j| c[(0, j)]).collect(),
                d1: d[(0, 0)],
                a,
            }
        }
        ModulatorSpec::Ntf(ntf) => {
            PreparedRealSpec::Sos(PreparedRealNtfSos::from_ntf(ntf, "simulateSNR")?)
        }
    };

    let n_fft = 1usize << k;
    let (f1, f2) = ds_f1f2(osr, f0, false);
    if f1 < 0.0 || f2 > 0.5 || f2 <= f1 {
        return Err(format!(
            "simulateSNR: invalid signal band [{}, {}] for osr={}, f0={}",
            f1, f2, osr, f0
        ));
    }
    let f1_bin = ((f1 * (n_fft as f64)).round() as usize).max(1);
    let f2_bin = ((f2 * (n_fft as f64)).round() as usize).min(n_fft / 2 - 1);
    if f2_bin <= f1_bin + 3 {
        return Err(format!(
            "simulateSNR: FFT size 2^{}={} too small for OSR={} (in-band bins {}..={}; increase k)",
            k, n_fft, osr, f1_bin, f2_bin
        ));
    }

    let test_bin = if let Some(f_user) = f_opt {
        let b = (f_user * (n_fft as f64)).round() as usize;
        b.clamp(f1_bin + 2, f2_bin - 2)
    } else if f0 == 0.0 {
        let raw = ((f2_bin as f64) / 3.0).round() as usize;
        let b = raw.max(5);
        let odd_b = if b % 2 == 0 { b + 1 } else { b };
        odd_b.clamp(f1_bin + 2, f2_bin - 2)
    } else {
        let mid = (f1_bin + f2_bin) / 2;
        let raw = mid + ((f2_bin - f1_bin) / 6).max(2);
        let b = if raw % 2 == 0 { raw + 1 } else { raw };
        b.clamp(f1_bin + 2, f2_bin - 2)
    };
    let test_freq = (test_bin as f64) / (n_fft as f64);

    // Enforce hard 128 MiB sweep + pipeline-retained workspace budget BEFORE allocating `Radix2Plan`
    // or any worker `fft_buf` — rejecting cleanly if even 1 worker cannot fit (resolving R5-03!).
    let shared_live_bytes = ((n_fft / 2) * 16)
        .saturating_add(28 * 1024 * 1024)
        .saturating_add(retained_bytes_hint);
    let bytes_per_worker = (n_fft * 16).saturating_add(2 * 1024 * 1024);
    if shared_live_bytes.saturating_add(bytes_per_worker) > SWEEP_WORKSPACE_BUDGET_BYTES {
        return Err(format!(
            "simulateSNR: required workspace ({:.2} MiB shared/retained + {:.2} MiB for 1 worker = {:.2} MiB) exceeds 128.00 MiB sweep workspace budget; reduce k or prune retained pipeline outputs with return_outputs",
            (shared_live_bytes as f64) / (1024.0 * 1024.0),
            (bytes_per_worker as f64) / (1024.0 * 1024.0),
            (shared_live_bytes.saturating_add(bytes_per_worker) as f64) / (1024.0 * 1024.0),
        ));
    }
    let worker_budget_bytes = SWEEP_WORKSPACE_BUDGET_BYTES - shared_live_bytes;
    let max_mem_workers = (worker_budget_bytes / bytes_per_worker).min(16);
    #[cfg(not(target_arch = "wasm32"))]
    let n_threads = std::thread::available_parallelism()
        .map(|p| p.get())
        .unwrap_or(1)
        .min(max_mem_workers)
        .min(amps.len().max(1));
    #[cfg(target_arch = "wasm32")]
    let n_threads = 1usize;

    let n_settle = 100usize;
    let n_total = n_fft + n_settle;
    let plan = Radix2Plan::new(n_fft);
    let fs_amp = (nlev - 1) as f64;
    let sig_idx_in_band = test_bin - f1_bin;
    let omega_tone = 2.0 * PI * test_freq;
    let rot_tone = C64::cis(omega_tone);
    let omega_win = 2.0 * PI / (n_fft as f64);
    let rot_win = C64::cis(omega_win);

    let mut snr_results = vec![f64::NAN; amps.len()];

    let run_one = |prep: &PreparedRealSpec, amp_lin: f64, fft_buf: &mut [C64]| -> f64 {
        let mut ph_tone = C64::ONE;
        let mut ph_win = C64::ONE;
        let ok_sim = match prep {
            PreparedRealSpec::Abcd {
                order,
                a,
                b1,
                b2,
                c_row,
                d1,
            } => {
                let ord = *order;
                let mut x = vec![0.0_f64; ord];
                let mut x_next = vec![0.0_f64; ord];
                let mut stable = true;
                for t in 0..n_total {
                    if (t & 63) == 0 {
                        ph_tone = C64::cis(omega_tone * (t as f64));
                    }
                    let ut = amp_lin * ph_tone.im;
                    ph_tone *= rot_tone;

                    let mut yt = *d1 * ut;
                    for j in 0..ord {
                        yt += c_row[j] * x[j];
                    }
                    if !yt.is_finite() || yt.abs() > 1e6 {
                        stable = false;
                        break;
                    }
                    let vt = ds_quantize_scalar(yt, nlev);
                    if t >= n_settle {
                        let idx = t - n_settle;
                        if (idx & 63) == 0 {
                            ph_win = C64::cis(omega_win * (idx as f64));
                        }
                        let w = 0.5 * (1.0 - ph_win.re);
                        ph_win *= rot_win;
                        fft_buf[idx] = C64::from_real(vt * w);
                    }
                    for i in 0..ord {
                        let a_row = a.row(i);
                        let mut nx = b1[i] * ut + b2[i] * vt;
                        for j in 0..ord {
                            nx += a_row[j] * x[j];
                        }
                        if !nx.is_finite() || nx.abs() > 1e6 {
                            stable = false;
                            break;
                        }
                        x_next[i] = nx;
                    }
                    if !stable {
                        break;
                    }
                    std::mem::swap(&mut x, &mut x_next);
                }
                stable
            }
            PreparedRealSpec::Sos(sos) => {
                // Zero-allocation in-place SOS stream directly into fft_buf!
                let ord = sos.order;
                if ord == 0 {
                    for t in 0..n_total {
                        if (t & 63) == 0 {
                            ph_tone = C64::cis(omega_tone * (t as f64));
                        }
                        let ut = amp_lin * ph_tone.im;
                        ph_tone *= rot_tone;
                        let vt = ds_quantize_scalar(ut, nlev);
                        if t >= n_settle {
                            let idx = t - n_settle;
                            if (idx & 63) == 0 {
                                ph_win = C64::cis(omega_win * (idx as f64));
                            }
                            let w = 0.5 * (1.0 - ph_win.re);
                            ph_win *= rot_win;
                            fft_buf[idx] = C64::from_real(vt * w);
                        }
                    }
                    true
                } else {
                    let mut x = [0.0_f64; 64];
                    let n_biq = sos.biquads.len();
                    let mut stable = true;
                    for t in 0..n_total {
                        if (t & 63) == 0 {
                            ph_tone = C64::cis(omega_tone * (t as f64));
                        }
                        let ut = amp_lin * ph_tone.im;
                        ph_tone *= rot_tone;

                        let mut w_pred = 0.0_f64;
                        for s in 0..n_biq {
                            w_pred += x[2 * s];
                        }
                        if let Some((db1, _)) = sos.first_order {
                            w_pred += db1 * x[ord - 1];
                        }
                        let yt = ut + w_pred;
                        if !yt.is_finite() || yt.abs() > 1e6 {
                            stable = false;
                            break;
                        }
                        let vt = ds_quantize_scalar(yt, nlev);
                        if t >= n_settle {
                            let idx = t - n_settle;
                            if (idx & 63) == 0 {
                                ph_win = C64::cis(omega_win * (idx as f64));
                            }
                            let w = 0.5 * (1.0 - ph_win.re);
                            ph_win *= rot_win;
                            fft_buf[idx] = C64::from_real(vt * w);
                        }
                        let mut sig = vt - yt;
                        for (s, &(db1, db2, a1, a2)) in sos.biquads.iter().enumerate() {
                            let x0_s = x[2 * s];
                            let x1_s = x[2 * s + 1];
                            let out = sig + x0_s;
                            let nx0 = x1_s + db1 * sig - a1 * x0_s;
                            let nx1 = db2 * sig - a2 * x0_s;
                            if !nx0.is_finite() || !nx1.is_finite() || nx0.abs() > 1e6 || nx1.abs() > 1e6 {
                                stable = false;
                                break;
                            }
                            x[2 * s] = nx0;
                            x[2 * s + 1] = nx1;
                            sig = out;
                        }
                        if !stable {
                            break;
                        }
                        if let Some((_, a1)) = sos.first_order {
                            let nxf = -a1 * x[ord - 1] + sig;
                            if !nxf.is_finite() || nxf.abs() > 1e6 {
                                stable = false;
                                break;
                            }
                            x[ord - 1] = nxf;
                        }
                    }
                    stable
                }
            }
        };
        if !ok_sim {
            return f64::NAN;
        }
        plan.fft_inplace(fft_buf, false);
        calculate_snr(&fft_buf[f1_bin..=f2_bin], sig_idx_in_band, 1)
    };

    if n_threads <= 1 || amps.len() <= 2 {
        let mut fft_buf = vec![C64::ZERO; n_fft];
        for (idx, &a_db) in amps.iter().enumerate() {
            snr_results[idx] = run_one(&prepared, fs_amp * undbv(a_db), &mut fft_buf);
        }
    } else {
        #[cfg(not(target_arch = "wasm32"))]
        {
            let chunk_size = (amps.len() + n_threads - 1) / n_threads;
            let prep_ref = &prepared;
            let run_ref = &run_one;
            std::thread::scope(|s| {
                let mut handles = Vec::new();
                for (chunk_idx, chunk_amps) in amps.chunks(chunk_size).enumerate() {
                    let start_idx = chunk_idx * chunk_size;
                    handles.push(s.spawn(move || {
                        let mut fft_buf = vec![C64::ZERO; n_fft];
                        let mut local = Vec::with_capacity(chunk_amps.len());
                        for &a_db in chunk_amps {
                            local.push(run_ref(prep_ref, fs_amp * undbv(a_db), &mut fft_buf));
                        }
                        (start_idx, local)
                    }));
                }
                for h in handles {
                    if let Ok((start_idx, local)) = h.join() {
                        for (offset, val) in local.into_iter().enumerate() {
                            snr_results[start_idx + offset] = val;
                        }
                    }
                }
            });
        }
    }

    let (peak_s, peak_a) = peak_snr(&snr_results, &amps);
    Ok(SnrSweepResult {
        snr: snr_results,
        amp: amps,
        peak_snr: peak_s,
        peak_amp: peak_a,
        test_freq,
        n_fft,
    })
}

pub fn simulate_snr(
    spec: &ModulatorSpec,
    osr: f64,
    amp_opt: Option<&[f64]>,
    f0: f64,
    nlev: usize,
    f_opt: Option<f64>,
    k: usize,
) -> SnrSweepResult {
    try_simulate_snr(spec, osr, amp_opt, f0, nlev, f_opt, k).expect("simulateSNR failed")
}

/// Fallible, validated MATLAB `simulateQSNR(arg, osr, amp=None, f0=0, nlev=2, f=None, k=13)`:
/// Quadrature/complex SNR sweep using cached `Radix2Plan` and reusable buffers.
pub fn try_simulate_qsnr(
    spec: &QModulatorSpec,
    osr: f64,
    amp_opt: Option<&[f64]>,
    f0: f64,
    nlev: usize,
    f_opt: Option<f64>,
    k: usize,
) -> Result<SnrSweepResult, String> {
    try_simulate_qsnr_with_mem_hint(spec, osr, amp_opt, f0, nlev, f_opt, k, 0)
}

/// `try_simulate_qsnr` with an explicit hint of already-retained live bytes in the caller
/// (e.g. retained `pipeline` outputs, resolving R4-06) so worker concurrency scales down
/// when large prior pipeline outputs remain resident in memory.
#[allow(clippy::too_many_arguments)]
pub fn try_simulate_qsnr_with_mem_hint(
    spec: &QModulatorSpec,
    osr: f64,
    amp_opt: Option<&[f64]>,
    f0: f64,
    nlev: usize,
    f_opt: Option<f64>,
    k: usize,
    retained_bytes_hint: usize,
) -> Result<SnrSweepResult, String> {
    if !osr.is_finite() || osr <= 1.0 {
        return Err(format!("simulateQSNR: osr must be finite and > 1, got {}", osr));
    }
    if !f0.is_finite() || f0 <= -0.5 || f0 >= 0.5 {
        return Err(format!("simulateQSNR: f0 must be in (-0.5, 0.5), got {}", f0));
    }
    if !(2..=MAX_SIM_NLEV).contains(&nlev) {
        return Err(format!(
            "simulateQSNR: nlev must be in 2..={}, got {}",
            MAX_SIM_NLEV, nlev
        ));
    }
    if !(6..=20).contains(&k) {
        return Err(format!("simulateQSNR: k must be in 6..=20, got {}", k));
    }
    let amps: Vec<f64> = match amp_opt {
        Some(a) if !a.is_empty() => {
            if !a.iter().all(|v| v.is_finite()) {
                return Err("simulateQSNR: amp contains non-finite values".to_string());
            }
            a.to_vec()
        }
        _ => default_snr_amps(),
    };

    // Validate spec upfront (handles zero-order NTF cleanly without panic!)
    match spec {
        QModulatorSpec::Abcd(abcd_q) => {
            let _ = try_simulate_qdsm_abcd(&[C64::ZERO], abcd_q, nlev, None, false)?;
        }
        QModulatorSpec::Ntf(ntf) => {
            let _ = try_simulate_qdsm_ntf(&[C64::ZERO], ntf, nlev, None, false)?;
        }
    }

    let n_fft = 1usize << k;
    let (f1, f2) = ds_f1f2(osr, f0, true);
    let f1_signed = (f1 * (n_fft as f64)).round() as isize;
    let f2_signed = (f2 * (n_fft as f64)).round() as isize;
    if f2_signed <= f1_signed + 3 {
        return Err(format!(
            "simulateQSNR: FFT size 2^{}={} too small for OSR={} (band bins {}..={})",
            k, n_fft, osr, f1_signed, f2_signed
        ));
    }
    let test_signed = if let Some(f_user) = f_opt {
        if !f_user.is_finite() || f_user <= -0.5 || f_user >= 0.5 {
            return Err(format!("simulateQSNR: f must be in (-0.5, 0.5), got {}", f_user));
        }
        ((f_user * (n_fft as f64)).round() as isize).clamp(f1_signed + 2, f2_signed - 2)
    } else {
        let mid = (f1_signed + f2_signed) / 2;
        let off = ((f2_signed - f1_signed) / 6).max(2);
        let cand = mid + off;
        let odd_c = if cand % 2 == 0 { cand + 1 } else { cand };
        odd_c.clamp(f1_signed + 2, f2_signed - 2)
    };
    let test_freq = (test_signed as f64) / (n_fft as f64);
    let n_band = (f2_signed - f1_signed + 1) as usize;

    // Enforce hard 128 MiB sweep + pipeline-retained workspace budget BEFORE allocating `Radix2Plan`,
    // `band_bins`, or any worker `fft_buf` — rejecting cleanly if even 1 worker cannot fit (resolving R5-03!).
    let shared_live_bytes = ((n_fft / 2) * 16)
        .saturating_add(n_band * 8)
        .saturating_add(28 * 1024 * 1024)
        .saturating_add(retained_bytes_hint);
    let bytes_per_worker = (n_fft * 16)
        .saturating_add(n_band * 16)
        .saturating_add(2 * 1024 * 1024);
    if shared_live_bytes.saturating_add(bytes_per_worker) > SWEEP_WORKSPACE_BUDGET_BYTES {
        return Err(format!(
            "simulateQSNR: required workspace ({:.2} MiB shared/retained + {:.2} MiB for 1 worker = {:.2} MiB) exceeds 128.00 MiB sweep workspace budget; reduce k or prune retained pipeline outputs with return_outputs",
            (shared_live_bytes as f64) / (1024.0 * 1024.0),
            (bytes_per_worker as f64) / (1024.0 * 1024.0),
            (shared_live_bytes.saturating_add(bytes_per_worker) as f64) / (1024.0 * 1024.0),
        ));
    }
    let worker_budget_bytes = SWEEP_WORKSPACE_BUDGET_BYTES - shared_live_bytes;
    let max_mem_workers = (worker_budget_bytes / bytes_per_worker).min(16);
    #[cfg(not(target_arch = "wasm32"))]
    let n_threads = std::thread::available_parallelism()
        .map(|p| p.get())
        .unwrap_or(1)
        .min(max_mem_workers)
        .min(amps.len().max(1));
    #[cfg(target_arch = "wasm32")]
    let n_threads = 1usize;

    let n_settle = 100usize;
    let n_total = n_fft + n_settle;
    let plan = Radix2Plan::new(n_fft);
    let fs_amp = (nlev - 1) as f64;

    let wrap_bin = |b: isize| -> usize { b.rem_euclid(n_fft as isize) as usize };
    let band_bins: Vec<usize> = (f1_signed..=f2_signed).map(wrap_bin).collect();
    let sig_idx = (test_signed - f1_signed) as usize;

    // Pre-extract compact quadrature step parameters once so workers stream directly into `fft_buf`
    // with ZERO `tone`, `win`, `u_buf`, `v`, or `y` heap allocations (cutting live worker memory from
    // ~72 bytes/sample to 16 bytes/sample `fft_buf` + `inband`, resolving R3-08)!
    enum PreparedQdsm {
        Abcd {
            order: usize,
            a: CMatrix,
            b1: Vec<C64>,
            b2: Vec<C64>,
            c_row: Vec<C64>,
            d1: C64,
        },
        Cascade {
            order: usize,
            poles: Vec<C64>,
            dz: Vec<C64>,
        },
    }
    let prepared_q = match spec {
        QModulatorSpec::Abcd(abcd_q) => {
            let (a, b, c, d) = try_partition_abcd_complex(abcd_q, 2)?;
            let order = a.rows;
            PreparedQdsm::Abcd {
                order,
                b1: (0..order).map(|i| b[(i, 0)]).collect(),
                b2: (0..order).map(|i| b[(i, 1)]).collect(),
                c_row: (0..order).map(|j| c[(0, j)]).collect(),
                d1: d[(0, 0)],
                a,
            }
        }
        QModulatorSpec::Ntf(ntf) => {
            let order = ntf.order();
            let dz: Vec<C64> = (0..order).map(|i| ntf.poles[i] - ntf.zeros[i]).collect();
            PreparedQdsm::Cascade {
                order,
                poles: ntf.poles.clone(),
                dz,
            }
        }
    };

    let mut snr_results = vec![f64::NAN; amps.len()];

    let omega_tone = 2.0 * PI * test_freq;
    let rot_tone = C64::cis(omega_tone);
    let omega_win = 2.0 * PI / (n_fft as f64);
    let rot_win = C64::cis(omega_win);

    let eval_q_point = |a_db: f64, fft_buf: &mut [C64], inband: &mut [C64]| -> f64 {
        let amp_lin = fs_amp * undbv(a_db);
        let mut ph_tone = C64::ONE;
        let mut ph_win = C64::ONE;

        match &prepared_q {
            PreparedQdsm::Abcd {
                order,
                a,
                b1,
                b2,
                c_row,
                d1,
            } => {
                let ord = *order;
                let mut x = vec![C64::ZERO; ord];
                let mut x_next = vec![C64::ZERO; ord];
                for t in 0..n_total {
                    if (t & 63) == 0 {
                        ph_tone = C64::cis(omega_tone * (t as f64));
                    }
                    let ut = ph_tone * amp_lin;
                    ph_tone *= rot_tone;

                    let mut yt = *d1 * ut;
                    for j in 0..ord {
                        yt += c_row[j] * x[j];
                    }
                    if !yt.is_finite() || yt.abs() > 1e6 {
                        return f64::NAN;
                    }
                    let vt = C64::new(
                        ds_quantize_scalar(yt.re, nlev),
                        ds_quantize_scalar(yt.im, nlev),
                    );
                    if t >= n_settle {
                        let idx = t - n_settle;
                        if (idx & 63) == 0 {
                            ph_win = C64::cis(omega_win * (idx as f64));
                        }
                        let wi = 0.5 * (1.0 - ph_win.re);
                        ph_win *= rot_win;
                        fft_buf[idx] = vt * wi;
                    }
                    for i in 0..ord {
                        let mut acc = b1[i] * ut + b2[i] * vt;
                        for j in 0..ord {
                            acc += a[(i, j)] * x[j];
                        }
                        if !acc.is_finite() || acc.abs() > 1e6 {
                            return f64::NAN;
                        }
                        x_next[i] = acc;
                    }
                    x.copy_from_slice(&x_next);
                }
            }
            PreparedQdsm::Cascade { order, poles, dz } => {
                let ord = *order;
                let mut s = vec![C64::ZERO; ord];
                for t in 0..n_total {
                    if (t & 63) == 0 {
                        ph_tone = C64::cis(omega_tone * (t as f64));
                    }
                    let ut = ph_tone * amp_lin;
                    ph_tone *= rot_tone;

                    let mut w_pred = C64::ZERO;
                    for i in 0..ord {
                        w_pred += dz[i] * s[i];
                    }
                    let yt = ut + w_pred;
                    if !yt.is_finite() || yt.abs() > 1e6 {
                        return f64::NAN;
                    }
                    let vt = C64::new(
                        ds_quantize_scalar(yt.re, nlev),
                        ds_quantize_scalar(yt.im, nlev),
                    );
                    if t >= n_settle {
                        let idx = t - n_settle;
                        if (idx & 63) == 0 {
                            ph_win = C64::cis(omega_win * (idx as f64));
                        }
                        let wi = 0.5 * (1.0 - ph_win.re);
                        ph_win *= rot_win;
                        fft_buf[idx] = vt * wi;
                    }
                    let mut sig = vt - yt;
                    for i in 0..ord {
                        let s_cur = s[i];
                        let out = sig + dz[i] * s_cur;
                        let ns = poles[i] * s_cur + sig;
                        if !ns.is_finite() || ns.abs() > 1e6 {
                            return f64::NAN;
                        }
                        s[i] = ns;
                        sig = out;
                    }
                }
            }
        }

        plan.fft_inplace(fft_buf, false);
        for (dst, &b) in inband.iter_mut().zip(band_bins.iter()) {
            *dst = fft_buf[b];
        }
        calculate_snr(inband, sig_idx, 1)
    };

    if n_threads <= 1 || amps.len() <= 2 {
        let mut fft_buf = vec![C64::ZERO; n_fft];
        let mut inband = vec![C64::ZERO; band_bins.len()];
        for (idx, &a_db) in amps.iter().enumerate() {
            snr_results[idx] = eval_q_point(a_db, &mut fft_buf, &mut inband);
        }
    } else {
        #[cfg(not(target_arch = "wasm32"))]
        {
            let chunk_size = (amps.len() + n_threads - 1) / n_threads;
            let eval_ref = &eval_q_point;
            let nb = band_bins.len();
            std::thread::scope(|s| {
                let mut handles = Vec::new();
                for (chunk_idx, chunk_amps) in amps.chunks(chunk_size).enumerate() {
                    let start_idx = chunk_idx * chunk_size;
                    handles.push(s.spawn(move || {
                        let mut fft_buf = vec![C64::ZERO; n_fft];
                        let mut inband = vec![C64::ZERO; nb];
                        let mut local = Vec::with_capacity(chunk_amps.len());
                        for &a_db in chunk_amps {
                            local.push(eval_ref(a_db, &mut fft_buf, &mut inband));
                        }
                        (start_idx, local)
                    }));
                }
                for h in handles {
                    if let Ok((start_idx, local)) = h.join() {
                        for (offset, val) in local.into_iter().enumerate() {
                            snr_results[start_idx + offset] = val;
                        }
                    }
                }
            });
        }
    }

    let (peak_s, peak_a) = peak_snr(&snr_results, &amps);
    Ok(SnrSweepResult {
        snr: snr_results,
        amp: amps,
        peak_snr: peak_s,
        peak_amp: peak_a,
        test_freq,
        n_fft,
    })
}

pub fn simulate_qsnr(
    spec: &QModulatorSpec,
    osr: f64,
    amp_opt: Option<&[f64]>,
    f0: f64,
    nlev: usize,
    f_opt: Option<f64>,
    k: usize,
) -> SnrSweepResult {
    try_simulate_qsnr(spec, osr, amp_opt, f0, nlev, f_opt, k).expect("simulateQSNR failed")
}

// ============================================================================
// Analytical Describing-Function SNR Predictor: predictSNR (Ardalan & Paulos)
// ============================================================================

/// Result of `predictSNR`.
#[derive(Clone, Debug)]
pub struct PredictSnrResult {
    pub snr: Vec<f64>,
    pub amp: Vec<f64>,
    pub k0: Vec<f64>,
    pub k1: Vec<f64>,
    pub sigma_e2: Vec<f64>,
    pub peak_snr: f64,
    pub peak_amp: f64,
}

/// Evaluate scaled modified Bessel `exp(-x) * I_0(x)` to ~1e-15 via periodic quadrature.
fn exp_neg_i0(x: f64) -> f64 {
    let n = 64usize;
    let mut sum = 0.0;
    for i in 0..n {
        let t = PI * ((i as f64) + 0.5) / (n as f64);
        sum += (-x * (1.0 - t.cos())).exp();
    }
    sum / (n as f64)
}

/// Ardalan-Paulos describing-function integrals for sinusoidal input (bandpass branch `f0 != 0`).
fn ardalan_paulos_sine(m: f64) -> (f64, f64) {
    let n = 64usize;
    let mut a_out = 0.0;
    for i in 0..n {
        let t = PI * ((i as f64) + 0.5) / (n as f64);
        let st = t.sin();
        a_out += st * erf(m * st);
    }
    a_out *= 2.0 / (n as f64);
    let k1_sigma = (2.0 / PI).sqrt() * exp_neg_i0(0.5 * m * m);
    (a_out, k1_sigma)
}

/// Build precomputed Gauss-Legendre integration nodes and weights on `[a, b]` using `panels`
/// 16-point panels, together with pre-evaluated `NTF(e^{j 2 pi f})` values.
fn build_gl_ntf_nodes(ntf: &Zpk, a: f64, b: f64, panels: usize) -> Vec<(f64, C64)> {
    if b <= a {
        return Vec::new();
    }
    let (nodes, weights) = gauss_legendre(16);
    let panels = panels.max(1);
    let h = (b - a) / (panels as f64);
    let mut out = Vec::with_capacity(panels * 16);
    for p in 0..panels {
        let x0 = a + (p as f64) * h;
        let mid = x0 + 0.5 * h;
        let half = 0.5 * h;
        for (&xi, &wi) in nodes.iter().zip(weights.iter()) {
            let f = mid + half * xi;
            let w_df = 2.0 * half * wi; // factor 2 accounts for symmetric negative frequencies [-0.5, 0]
            out.push((w_df, ntf.eval_at(C64::cis(2.0 * PI * f))));
        }
    }
    out
}

/// Fallible, validated MATLAB `predictSNR(ntf, OSR=64, amp=None, f0=0)`:
/// Predicts SQNR vs. sinusoidal amplitude for a **binary** delta-sigma modulator using
/// the Ardalan & Paulos describing-function method:
/// - Integrates `|NTF_k(e^{j 2 pi f})|^2` **directly over `[f1, f2]`** via composite Gauss-Legendre
///   quadrature (accurate even at extreme OSR like `OSR = 10000`, never missing the band!).
/// - Preserves Schreier's distinct **lowpass DC branch (`f0 == 0`)** (`erfinv(u)`, `1 - u^2`)
///   and **bandpass sinusoidal branch (`f0 != 0`)**.
pub fn try_predict_snr(
    ntf: &Zpk,
    osr: f64,
    amp_opt: Option<&[f64]>,
    f0: f64,
) -> Result<PredictSnrResult, String> {
    if !osr.is_finite() || osr <= 1.0 {
        return Err(format!("predictSNR: osr must be finite and > 1, got {}", osr));
    }
    if !f0.is_finite() || f0 < 0.0 || f0 >= 0.5 {
        return Err(format!("predictSNR: f0 must be in [0, 0.5), got {}", f0));
    }
    if ntf.order() == 0 || !ntf.k.is_finite() {
        return Err("predictSNR: NTF must be valid with order >= 1".to_string());
    }
    validate_real_zpk(ntf, "predictSNR")?;
    let amps: Vec<f64> = match amp_opt {
        Some(a) if !a.is_empty() => {
            if !a.iter().all(|v| v.is_finite()) {
                return Err("predictSNR: amp contains non-finite values".to_string());
            }
            a.to_vec()
        }
        _ => default_snr_amps(),
    };

    let (f1, f2) = ds_f1f2(osr, f0, false);
    if f1 < 0.0 || f2 > 0.5 || f2 <= f1 {
        return Err(format!(
            "predictSNR: invalid signal band [{}, {}] for osr={}, f0={}",
            f1, f2, osr, f0
        ));
    }

    // Partition [0, 0.5] exactly into [0, f1] U [f1, f2] U [f2, 0.5] so the signal band is ALWAYS
    // resolved to ~1e-13 regardless of OSR (even OSR = 10,000 or 100,000!).
    let inband_nodes = build_gl_ntf_nodes(ntf, f1, f2, 4);
    let mut outband_nodes = Vec::new();
    if f1 > 0.0 {
        outband_nodes.extend(build_gl_ntf_nodes(ntf, 0.0, f1, 8));
    }
    if f2 < 0.5 {
        // Split near band edge [f2, min(0.5, f2*8)] + rest to resolve sharp transition poles
        let f_mid = (f2 + 8.0 * (f2 - f1)).min(0.5);
        if f_mid > f2 + 1e-12 && f_mid < 0.5 - 1e-12 {
            outband_nodes.extend(build_gl_ntf_nodes(ntf, f2, f_mid, 6));
            outband_nodes.extend(build_gl_ntf_nodes(ntf, f_mid, 0.5, 16));
        } else {
            outband_nodes.extend(build_gl_ntf_nodes(ntf, f2, 0.5, 16));
        }
    }

    let tf = ntf.to_tf();
    let eval_ntf_k = |k: f64| -> Option<(f64, f64)> {
        if !k.is_finite() || k <= 1e-6 {
            return None;
        }
        let deg = tf.den.len().max(tf.num.len());
        let mut den_k = vec![0.0; deg];
        let off_d = deg - tf.den.len();
        let off_n = deg - tf.num.len();
        for i in 0..tf.den.len() {
            den_k[off_d + i] += k * tf.den[i];
        }
        for i in 0..tf.num.len() {
            den_k[off_n + i] += (1.0 - k) * tf.num[i];
        }
        let poles_k = crate::math::poly::poly_roots_real(&den_k);
        if poles_k.iter().any(|p| !p.is_finite() || p.abs() >= 1.0 - 1e-7) {
            return None;
        }

        let mut inband_sq = 0.0;
        for &(w, h) in &inband_nodes {
            let hk = h / (C64::from_real(k) + h * (1.0 - k));
            let m2 = hk.norm_sqr();
            if !m2.is_finite() {
                return None;
            }
            inband_sq += w * m2;
        }
        let mut outband_sq = 0.0;
        for &(w, h) in &outband_nodes {
            let hk = h / (C64::from_real(k) + h * (1.0 - k));
            let m2 = hk.norm_sqr();
            if !m2.is_finite() {
                return None;
            }
            outband_sq += w * m2;
        }
        let total_sq = inband_sq + outband_sq;
        if total_sq.is_finite() && total_sq >= 1.0 - 1e-9 && inband_sq.is_finite() && inband_sq > 0.0 {
            Some((total_sq.max(1.0), inband_sq))
        } else {
            None
        }
    };

    // Pre-tabulate stable (k, norm2_sq, inband_sq) curve over wide k range [1e-3, 25.0]
    let mut k_table: Vec<(f64, f64, f64)> = Vec::new();
    let n_k = 500usize;
    let k_min = 1e-3_f64;
    let k_max = 25.0_f64;
    let ratio = k_max / k_min;
    for i in 0..=n_k {
        let frac = (i as f64) / (n_k as f64);
        let k = k_min * ratio.powf(frac);
        if let Some((n2, ib2)) = eval_ntf_k(k) {
            k_table.push((k, n2, ib2));
        }
    }

    let is_lowpass = f0 == 0.0;
    let mut snr_out = Vec::with_capacity(amps.len());
    let mut k0_out = Vec::with_capacity(amps.len());
    let mut k1_out = Vec::with_capacity(amps.len());
    let mut se2_out = Vec::with_capacity(amps.len());

    for &a_db in &amps {
        let a_lin = undbv(a_db);
        let p_sig = 0.5 * a_lin * a_lin;

        // Compute (target_n2, p_noise_tot, k1_sig, m_param) matching Schreier's exact `predictSNR.m`
        // DC lowpass branch (`f0 == 0`: `u = 10^(amp/20)` directly in `erfinv(u)` and `1 - u^2`, while
        // reported signal power is `p_sig = u^2 / 2`, resolving F08) and bandpass sinusoidal branch (`f0 != 0`).
        let params: Option<(f64, f64, f64, f64)> = if is_lowpass {
            let u_dc = a_lin;
            if u_dc >= 1.0 - 1e-9 {
                None
            } else {
                let x = erfinv(u_dc);
                let k1_sig = (2.0 / PI).sqrt() * (-x * x).exp();
                let p_noise_tot = 1.0 - u_dc * u_dc;
                let r = (k1_sig * k1_sig) / p_noise_tot;
                if r >= 1.0 - 1e-9 || !r.is_finite() {
                    None
                } else {
                    Some((1.0 / (1.0 - r), p_noise_tot, k1_sig, x))
                }
            }
        } else {
            // Bandpass sinusoidal branch (Ardalan & Paulos): A_out(m) = a_lin, Var(v_n) = 1 - a_lin^2/2
            if a_lin >= 4.0 / PI - 1e-4 {
                None
            } else {
                let m_opt = if a_lin <= 1e-12 {
                    Some(0.0)
                } else {
                    crate::math::optimize::brent_root(
                        |m| ardalan_paulos_sine(m).0 - a_lin,
                        0.0,
                        30.0,
                        1e-11,
                        80,
                    )
                };
                m_opt.and_then(|m| {
                    let (_, k1_sig) = ardalan_paulos_sine(m);
                    let p_noise_tot = 1.0 - p_sig;
                    if p_noise_tot <= 1e-12 {
                        return None;
                    }
                    let r = (k1_sig * k1_sig) / p_noise_tot;
                    if r >= 1.0 - 1e-9 || !r.is_finite() {
                        None
                    } else {
                        Some((1.0 / (1.0 - r), p_noise_tot, k1_sig, m))
                    }
                })
            }
        };

        let Some((target_n2, p_noise_tot, k1_sig, m_val)) = params else {
            snr_out.push(f64::NAN);
            k0_out.push(f64::NAN);
            k1_out.push(f64::NAN);
            se2_out.push(f64::NAN);
            continue;
        };

        // Search stable k_table from high k downward for crossing norm2_sq(k) == target_n2,
        // then refine precisely via Brent root finding on the bracket!
        let mut found: Option<(f64, f64, f64)> = None;
        for w in k_table.windows(2).rev() {
            let (ka, n2a, _) = w[0];
            let (kb, n2b, _) = w[1];
            if (n2a - target_n2) * (n2b - target_n2) <= 0.0 {
                let k_refined = crate::math::optimize::brent_root(
                    |k| eval_ntf_k(k).map(|(n2, _)| n2 - target_n2).unwrap_or(f64::NAN),
                    ka,
                    kb,
                    1e-12,
                    60,
                );
                let k_star = k_refined.unwrap_or_else(|| {
                    let frac = if (n2b - n2a).abs() > 1e-15 {
                        ((target_n2 - n2a) / (n2b - n2a)).clamp(0.0, 1.0)
                    } else {
                        0.5
                    };
                    ka + frac * (kb - ka)
                });
                if let Some((n2_exact, ib2_exact)) = eval_ntf_k(k_star) {
                    if (n2_exact - target_n2).abs() <= 1e-2 * target_n2.max(1.0) {
                        found = Some((k_star, n2_exact, ib2_exact));
                    }
                }
                break;
            }
        }

        if let Some((k1_val, n2_val, ib2_val)) = found {
            let sigma_e2 = p_noise_tot / n2_val;
            let p_inband = sigma_e2 * ib2_val;
            if p_inband > 0.0 && p_inband.is_finite() {
                let snr_db = dbp(p_sig / p_inband);
                let sigma_y = k1_sig / k1_val;
                let k0_val = if m_val > 1e-12 {
                    a_lin / (std::f64::consts::SQRT_2 * m_val * sigma_y)
                } else {
                    k1_val
                };
                snr_out.push(snr_db);
                k0_out.push(k0_val);
                k1_out.push(k1_val);
                se2_out.push(sigma_e2);
            } else {
                snr_out.push(f64::NAN);
                k0_out.push(f64::NAN);
                k1_out.push(f64::NAN);
                se2_out.push(f64::NAN);
            }
        } else {
            snr_out.push(f64::NAN);
            k0_out.push(f64::NAN);
            k1_out.push(f64::NAN);
            se2_out.push(f64::NAN);
        }
    }

    let (peak_s, peak_a) = peak_snr(&snr_out, &amps);
    Ok(PredictSnrResult {
        snr: snr_out,
        amp: amps,
        k0: k0_out,
        k1: k1_out,
        sigma_e2: se2_out,
        peak_snr: peak_s,
        peak_amp: peak_a,
    })
}

pub fn predict_snr(
    ntf: &Zpk,
    osr: f64,
    amp_opt: Option<&[f64]>,
    f0: f64,
) -> PredictSnrResult {
    try_predict_snr(ntf, osr, amp_opt, f0).expect("predictSNR failed")
}
