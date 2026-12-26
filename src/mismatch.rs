// SPDX-License-Identifier: MPL-2.0
//! Dynamic Element Matching (DEM) & Mismatch-Shaping DAC simulators matching
//! Richard Schreier's MATLAB Delta Sigma Toolbox (`delsig`).
//!
//! Includes:
//! - `esl_select` (`ESLselect`) — vector-based element selection logic (unit & weighted)
//! - `try_simulate_ms` / `simulate_ms` (`simulateMS`) — Schreier's modern **bipolar-code**
//!   mismatch-shaping DAC (`v in [-W, +W]` with `(v + W) % 2 == 0`, supporting nominal element
//!   weights `dw` and separate physical analog mismatch weights `elem_vals`)
//! - `try_simulate_esl` / `simulate_esl` (`simulateESL`) — legacy **unipolar-count**
//!   Element Selection Logic (`v in 0..=M`)
//! - `try_simulate_qesl` / `simulate_qesl` (`simulateQESL`) — quadrature/complex ESL
//! - `try_simulate_mxs` / `simulate_mxs` — custom simultaneous mismatch + transition-error shaping
//!   extension (distinct from Schreier's `simulateTSMS` / `simulateBiDWA`)

use crate::lti::Zpk;
use crate::math::poly::poly_from_roots_real;
use crate::math::special::Rng;
use crate::math::C64;

/// In-place unit-weight selection using a pre-allocated index workspace (zero heap allocation
/// inside hot time-domain loops!). Selects `v` elements with largest `sy`, breaking ties by
/// ascending index (matching Schreier's `selectElement`).
fn select_unit_into(sy: &[f64], v: usize, idx_buf: &mut [usize], out_sel: &mut [i8]) {
    let m = sy.len();
    out_sel.fill(0);
    if v == 0 || m == 0 {
        return;
    }
    if v >= m {
        out_sel.fill(1);
        return;
    }
    for (i, slot) in idx_buf.iter_mut().enumerate().take(m) {
        *slot = i;
    }
    // Partial selection via select_nth_unstable_by is O(m) average vs O(m log m),
    // with exact tie-breaking by ascending index matching Schreier's deterministic sort!
    idx_buf[..m].select_nth_unstable_by(v - 1, |&a, &b| {
        sy[b]
            .partial_cmp(&sy[a])
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| a.cmp(&b))
    });
    for &i in &idx_buf[..v] {
        out_sel[i] = 1;
    }
}

/// Exact weighted element selection maximizing `sum_e sv[e] * sy[e]` subject to
/// Maximum allowed `M * total_nominal_weight` table cells for exact weighted 0/1 knapsack DP (F04).
pub const MAX_WEIGHTED_DP_CELLS: usize = 262_144;
/// Maximum allowed `M * n_samples` recorded selection entries (`16 MiB` of `i8`) when `record_selections = true` (F04/F18).
pub const MAX_SELECTION_HISTORY_ELEMS: usize = 16_000_000;

/// Reusable contiguous workspace for exact weighted element selection (zero per-sample heap allocations! F18).
struct WeightedDpWorkspace {
    dp: Vec<f64>,
    take: Vec<u8>,
}

impl WeightedDpWorkspace {
    fn new(m: usize, max_w: usize) -> Result<Self, String> {
        let cols = max_w.checked_add(1).ok_or("selectElement: total weight overflow")?;
        let cells = m.checked_mul(cols).ok_or("selectElement: DP table size overflow")?;
        if cells > MAX_WEIGHTED_DP_CELLS {
            return Err(format!(
                "selectElement: weighted DP table M * (W + 1) = {} exceeds budget {}",
                cells, MAX_WEIGHTED_DP_CELLS
            ));
        }
        Ok(Self {
            dp: vec![f64::NEG_INFINITY; cols],
            take: vec![0u8; cells],
        })
    }
}

/// `sum_e sv[e] * dw[e] == target_w`, returning `Err` if `target_w` is unattainable by `dw`.
fn select_weighted_into(
    sy: &[f64],
    dw: &[usize],
    target_w: usize,
    total_w: usize,
    ws: &mut WeightedDpWorkspace,
    out_sel: &mut [i8],
) -> Result<(), String> {
    let m = sy.len();
    out_sel.fill(0);
    if target_w == 0 {
        return Ok(());
    }
    if target_w == total_w {
        out_sel.fill(1);
        return Ok(());
    }
    if target_w > total_w {
        return Err(format!(
            "selectElement: requested weight {} exceeds total DAC weight {}",
            target_w, total_w
        ));
    }

    let stride = target_w + 1;
    ws.dp[..stride].fill(f64::NEG_INFINITY);
    ws.take[..(m * stride)].fill(0);
    ws.dp[0] = 0.0;
    for e in 0..m {
        let w = dw[e];
        let val = sy[e];
        if w > target_w {
            continue;
        }
        let row_off = e * stride;
        for cap in (w..=target_w).rev() {
            let cand = ws.dp[cap - w] + val;
            if cand > ws.dp[cap] {
                ws.dp[cap] = cand;
                ws.take[row_off + cap] = 1;
            }
        }
    }
    if !ws.dp[target_w].is_finite() {
        return Err(format!(
            "selectElement: code weight {} is unattainable with nominal element weights {:?}",
            target_w, dw
        ));
    }
    let mut rem = target_w;
    for e in (0..m).rev() {
        if ws.take[e * stride + rem] != 0 {
            out_sel[e] = 1;
            rem -= dw[e];
        }
    }
    Ok(())
}

/// MATLAB `ESLselect(sy, v)`:
/// Selects `v` (out of `M = sy.len()`) unit-weight DAC elements having the largest desired usage `sy`,
/// returning a binary selection vector of length `M` (`1` = selected, `0` = unselected).
pub fn esl_select(sy: &[f64], v: usize) -> Vec<i8> {
    let m = sy.len();
    let mut idx = vec![0usize; m];
    let mut sel = vec![0i8; m];
    select_unit_into(sy, v, &mut idx, &mut sel);
    sel
}

/// Result of `simulateMS` / `simulateESL`.
#[derive(Clone, Debug)]
pub struct MsSimResult {
    /// Element selection matrix `sv[element][sample]` (`M x N`, entries in `{0, 1}`).
    pub sv: Vec<Vec<i8>>,
    /// Final filter states `sx[order][element]`.
    pub sx: Vec<Vec<f64>>,
    /// RMS selection error `sigma_se`.
    pub sigma_se: f64,
    /// Maximum filter state magnitude `max_sx`.
    pub max_sx: f64,
    /// Maximum desired-usage vector spread `max_sy`.
    pub max_sy: f64,
    /// Resulting analog DAC output sequence `y_dac[0..N]`.
    pub y_dac: Vec<f64>,
}

/// Default first-order mismatch transfer function `MTF(z) = 1 - z^{-1}` (DWA).
pub fn default_dwa_mtf() -> Zpk {
    Zpk::discrete(vec![C64::ONE], vec![C64::ZERO], 1.0)
}

/// Extract DF2T coefficients `(a_c, c_c)` for real-valued loop filter `H(z) = MTF(z) - 1`,
/// validating strict real-system conjugacy and monic gain (resolving F13).
fn extract_mtf_df2t(mtf: &Zpk) -> Result<(usize, Vec<f64>, Vec<f64>), String> {
    crate::simulation::validate_real_zpk(mtf, "MTF")?;
    if !mtf.k.is_finite() || (mtf.k - C64::ONE).abs() > 1e-6 {
        return Err(format!("MTF must be monic (k = 1), got {}", mtf.k));
    }
    if mtf.zeros.len() != mtf.poles.len() {
        return Err(format!(
            "MTF zeros ({}) and poles ({}) counts must match",
            mtf.zeros.len(),
            mtf.poles.len()
        ));
    }
    let order = mtf.order().max(1);
    if order > 12 {
        return Err(format!(
            "MTF order {} exceeds supported mismatch-filter order limit 12",
            order
        ));
    }
    let b_poly = poly_from_roots_real(&mtf.zeros);
    let a_poly = poly_from_roots_real(&mtf.poles);
    let mut a_c = vec![0.0; order];
    let mut c_c = vec![0.0; order];
    for k in 0..order {
        let ak = if k + 1 < a_poly.len() { a_poly[k + 1] } else { 0.0 };
        let bk = if k + 1 < b_poly.len() { mtf.k.re * b_poly[k + 1] } else { 0.0 };
        a_c[k] = ak;
        c_c[k] = bk - ak;
    }
    Ok((order, a_c, c_c))
}

fn check_selection_budget(m: usize, n_samp: usize, record_selections: bool, ctx: &str) -> Result<(), String> {
    if record_selections {
        let ok = m
            .checked_mul(n_samp)
            .is_some_and(|elems| elems <= MAX_SELECTION_HISTORY_ELEMS);
        if !ok {
            return Err(format!(
                "{}: selection history {}x{} exceeds memory budget ({} entries); pass record_selections=false",
                ctx, m, n_samp, MAX_SELECTION_HISTORY_ELEMS
            ));
        }
    }
    Ok(())
}

/// Fallible MATLAB `simulateMS` with optional selection-matrix recording (`record_selections = false`
/// avoids `M x N` selection matrix allocation when only `y_dac` and error metrics are needed! F04/F18).
#[allow(clippy::too_many_arguments)]
pub fn try_simulate_ms_opts(
    v: &[i32],
    m: usize,
    mtf_opt: Option<&Zpk>,
    dither: f64,
    dw_nominal_opt: Option<&[usize]>,
    elem_vals_opt: Option<&[f64]>,
    sx0_opt: Option<&[Vec<f64>]>,
    seed: u64,
    record_selections: bool,
) -> Result<MsSimResult, String> {
    if m == 0 {
        return Err("simulateMS: M must be >= 1".to_string());
    }
    if !dither.is_finite() || dither < 0.0 {
        return Err(format!("simulateMS: dither must be finite and >= 0, got {}", dither));
    }
    check_selection_budget(m, v.len(), record_selections, "simulateMS")?;
    let default_mtf = default_dwa_mtf();
    let mtf = mtf_opt.unwrap_or(&default_mtf);
    let (order, a_c, c_c) = extract_mtf_df2t(mtf)?;

    let dw_nom: Vec<usize> = match dw_nominal_opt {
        Some(w) => {
            if w.len() != m {
                return Err(format!(
                    "simulateMS: nominal weights dw length {} must equal M = {}",
                    w.len(),
                    m
                ));
            }
            if w.iter().any(|&v| v == 0) {
                return Err("simulateMS: nominal weights dw must all be >= 1".to_string());
            }
            w.to_vec()
        }
        None => vec![1usize; m],
    };
    let all_unit = dw_nom.iter().all(|&w| w == 1);
    let total_w_usize: usize = dw_nom
        .iter()
        .try_fold(0usize, |acc, &w| acc.checked_add(w))
        .ok_or("simulateMS: nominal weight sum overflow")?;
    let total_w = total_w_usize as i64;
    let mut dp_ws = if !all_unit {
        let cells_per_sample = m
            .checked_mul(total_w_usize.saturating_add(1))
            .ok_or("simulateMS: weighted DP table size overflow")?;
        let total_dp_work = cells_per_sample
            .checked_mul(v.len())
            .ok_or("simulateMS: weighted DP aggregate work overflow")?;
        if total_dp_work > 32_000_000 {
            return Err(format!(
                "simulateMS: weighted DAC aggregate DP work M*(W+1)*N = {}*{}*{} = {} exceeds 32,000,000 budget",
                m,
                total_w_usize + 1,
                v.len(),
                total_dp_work
            ));
        }
        Some(WeightedDpWorkspace::new(m, total_w_usize)?)
    } else {
        None
    };

    let elem_vals: Vec<f64> = match elem_vals_opt {
        Some(w) => {
            if w.len() != m || !w.iter().all(|x| x.is_finite()) {
                return Err(format!(
                    "simulateMS: physical elem_vals must be finite and have length M = {}",
                    m
                ));
            }
            w.to_vec()
        }
        None => dw_nom.iter().map(|&w| w as f64).collect(),
    };

    let mut sx = vec![vec![0.0_f64; m]; order];
    if let Some(init) = sx0_opt {
        if init.len() != order || init.iter().any(|r| r.len() != m || !r.iter().all(|x| x.is_finite())) {
            return Err(format!(
                "simulateMS: sx0 must have shape {}x{} with finite values",
                order, m
            ));
        }
        for r in 0..order {
            sx[r].copy_from_slice(&init[r]);
        }
    }

    let n_samp = v.len();
    let mut sv = if record_selections {
        vec![vec![0i8; n_samp]; m]
    } else {
        Vec::new()
    };
    let mut y_dac = Vec::with_capacity(n_samp);
    let mut sy = vec![0.0_f64; m];
    let mut sy_dith = vec![0.0_f64; m];
    let mut se = vec![0.0_f64; m];
    let mut sel = vec![0i8; m];
    let mut idx_buf = vec![0usize; m];
    let mut rng = Rng::from_seed(seed);

    let mut sum_se2 = 0.0_f64;
    let mut max_sx = 0.0_f64;
    let mut max_sy = 0.0_f64;

    for (t, &vt_i32) in v.iter().enumerate() {
        let vt = vt_i32 as i64;
        if vt < -total_w || vt > total_w || (vt + total_w) % 2 != 0 {
            return Err(format!(
                "simulateMS: bipolar input v[{}] = {} is invalid for total weight W = {} (expected v in [-W, +W] with (v + W) even; use simulateESL for unipolar 0..=M counts)",
                t, vt_i32, total_w
            ));
        }
        let target_w = ((vt + total_w) / 2) as usize;

        let mut sy_min = f64::INFINITY;
        let mut sy_max = f64::NEG_INFINITY;
        for e in 0..m {
            let val = sx[0][e];
            sy[e] = val;
            if val < sy_min {
                sy_min = val;
            }
            if val > sy_max {
                sy_max = val;
            }
        }
        let spread = sy_max - sy_min;
        if spread > max_sy {
            max_sy = spread;
        }
        for e in 0..m {
            sy[e] -= sy_min;
            sy_dith[e] = if dither > 0.0 {
                sy[e] + dither * rng.uniform_bipolar()
            } else {
                sy[e]
            };
        }

        if all_unit {
            select_unit_into(&sy_dith, target_w, &mut idx_buf, &mut sel);
        } else {
            select_weighted_into(
                &sy_dith,
                &dw_nom,
                target_w,
                total_w_usize,
                dp_ws.as_mut().unwrap(),
                &mut sel,
            )?;
        }

        let mut dac_sum = 0.0;
        let mut se_mean = 0.0;
        for e in 0..m {
            let s = sel[e];
            if record_selections {
                sv[e][t] = s;
            }
            let bipolar = if s != 0 { 1.0 } else { -1.0 };
            dac_sum += bipolar * elem_vals[e];
            let err = (s as f64) - sy[e];
            se[e] = err;
            se_mean += err;
        }
        if !dac_sum.is_finite() {
            return Err("NumericalOverflow: simulateMS DAC output overflowed".to_string());
        }
        se_mean /= m as f64;
        y_dac.push(dac_sum);

        for e in 0..m {
            let se_diff = se[e] - se_mean;
            sum_se2 += se_diff * se_diff;
            let w = sy[e];
            for r in 0..order {
                let next_z = if r + 1 < order { sx[r + 1][e] } else { 0.0 };
                let val = c_c[r] * se_diff - a_c[r] * w + next_z;
                if !val.is_finite() {
                    return Err("NumericalOverflow: simulateMS filter state diverged".to_string());
                }
                sx[r][e] = val;
                let av = val.abs();
                if av > max_sx {
                    max_sx = av;
                }
            }
        }
    }

    let sigma_se = (sum_se2 / ((m * n_samp).max(1) as f64)).sqrt();
    Ok(MsSimResult {
        sv,
        sx,
        sigma_se,
        max_sx,
        max_sy,
        y_dac,
    })
}

#[allow(clippy::too_many_arguments)]
pub fn try_simulate_ms(
    v: &[i32],
    m: usize,
    mtf_opt: Option<&Zpk>,
    dither: f64,
    dw_nominal_opt: Option<&[usize]>,
    elem_vals_opt: Option<&[f64]>,
    sx0_opt: Option<&[Vec<f64>]>,
    seed: u64,
) -> Result<MsSimResult, String> {
    try_simulate_ms_opts(
        v,
        m,
        mtf_opt,
        dither,
        dw_nominal_opt,
        elem_vals_opt,
        sx0_opt,
        seed,
        true,
    )
}

/// Convenience wrapper for `try_simulate_ms` (bipolar input `v in {-M, -M+2, ..., +M}`,
/// optional physical mismatch weights `elem_vals_opt`).
pub fn simulate_ms(
    v: &[i32],
    m: usize,
    mtf_opt: Option<&Zpk>,
    dither: f64,
    elem_vals_opt: Option<&[f64]>,
    sx0_opt: Option<&[Vec<f64>]>,
    seed: u64,
) -> MsSimResult {
    try_simulate_ms(v, m, mtf_opt, dither, None, elem_vals_opt, sx0_opt, seed)
        .expect("simulateMS failed")
}

/// Fallible legacy MATLAB `simulateESL` with optional selection recording (`record_selections = false` omits `sv`).
pub fn try_simulate_esl_opts(
    v: &[i32],
    mtf_opt: Option<&Zpk>,
    m: usize,
    elem_vals_opt: Option<&[f64]>,
    sx0_opt: Option<&[Vec<f64>]>,
    record_selections: bool,
) -> Result<MsSimResult, String> {
    if m == 0 {
        return Err("simulateESL: M must be >= 1".to_string());
    }
    check_selection_budget(m, v.len(), record_selections, "simulateESL")?;
    let default_mtf = default_dwa_mtf();
    let mtf = mtf_opt.unwrap_or(&default_mtf);
    let (order, a_c, c_c) = extract_mtf_df2t(mtf)?;

    let elem_vals: Vec<f64> = match elem_vals_opt {
        Some(w) => {
            if w.len() != m || !w.iter().all(|x| x.is_finite()) {
                return Err(format!(
                    "simulateESL: elem_vals must be finite and have length M = {}",
                    m
                ));
            }
            w.to_vec()
        }
        None => vec![1.0; m],
    };

    let mut sx = vec![vec![0.0_f64; m]; order];
    if let Some(init) = sx0_opt {
        if init.len() != order || init.iter().any(|r| r.len() != m || !r.iter().all(|x| x.is_finite())) {
            return Err(format!(
                "simulateESL: sx0 must have shape {}x{} with finite values",
                order, m
            ));
        }
        for r in 0..order {
            sx[r].copy_from_slice(&init[r]);
        }
    }

    let n_samp = v.len();
    let mut sv = if record_selections {
        vec![vec![0i8; n_samp]; m]
    } else {
        Vec::new()
    };
    let mut y_dac = Vec::with_capacity(n_samp);
    let mut sy = vec![0.0_f64; m];
    let mut se = vec![0.0_f64; m];
    let mut sel = vec![0i8; m];
    let mut idx_buf = vec![0usize; m];

    let mut sum_se2 = 0.0_f64;
    let mut max_sx = 0.0_f64;
    let mut max_sy = 0.0_f64;

    for (t, &vt) in v.iter().enumerate() {
        if vt < 0 || (vt as usize) > m {
            return Err(format!(
                "simulateESL: unipolar count v[{}] = {} out of range 0..={} (use simulateMS for bipolar codes)",
                t, vt, m
            ));
        }
        let count = vt as usize;

        let mut sy_min = f64::INFINITY;
        let mut sy_max = f64::NEG_INFINITY;
        for e in 0..m {
            let val = sx[0][e];
            sy[e] = val;
            if val < sy_min {
                sy_min = val;
            }
            if val > sy_max {
                sy_max = val;
            }
        }
        let spread = sy_max - sy_min;
        if spread > max_sy {
            max_sy = spread;
        }
        for e in 0..m {
            sy[e] -= sy_min;
        }

        select_unit_into(&sy, count, &mut idx_buf, &mut sel);

        let mut dac_sum = 0.0;
        let mut se_mean = 0.0;
        for e in 0..m {
            let s = sel[e];
            if record_selections {
                sv[e][t] = s;
            }
            if s != 0 {
                dac_sum += elem_vals[e];
            }
            let err = (s as f64) - sy[e];
            se[e] = err;
            se_mean += err;
        }
        if !dac_sum.is_finite() {
            return Err("NumericalOverflow: simulateESL DAC output overflowed".to_string());
        }
        se_mean /= m as f64;
        y_dac.push(dac_sum);

        for e in 0..m {
            let se_diff = se[e] - se_mean;
            sum_se2 += se_diff * se_diff;
            let w = sy[e];
            for r in 0..order {
                let next_z = if r + 1 < order { sx[r + 1][e] } else { 0.0 };
                let val = c_c[r] * se_diff - a_c[r] * w + next_z;
                if !val.is_finite() {
                    return Err("NumericalOverflow: simulateESL filter state diverged".to_string());
                }
                sx[r][e] = val;
                let av = val.abs();
                if av > max_sx {
                    max_sx = av;
                }
            }
        }
    }

    let sigma_se = (sum_se2 / ((m * n_samp).max(1) as f64)).sqrt();
    Ok(MsSimResult {
        sv,
        sx,
        sigma_se,
        max_sx,
        max_sy,
        y_dac,
    })
}

pub fn try_simulate_esl(
    v: &[i32],
    mtf_opt: Option<&Zpk>,
    m: usize,
    elem_vals_opt: Option<&[f64]>,
    sx0_opt: Option<&[Vec<f64>]>,
) -> Result<MsSimResult, String> {
    try_simulate_esl_opts(v, mtf_opt, m, elem_vals_opt, sx0_opt, true)
}

pub fn simulate_esl(
    v: &[i32],
    mtf_opt: Option<&Zpk>,
    m: usize,
    elem_vals_opt: Option<&[f64]>,
    sx0_opt: Option<&[Vec<f64>]>,
) -> MsSimResult {
    try_simulate_esl(v, mtf_opt, m, elem_vals_opt, sx0_opt).expect("simulateESL failed")
}

/// Result of custom `simulate_mxs` (simultaneous mismatch + transition-error shaping extension).
#[derive(Clone, Debug)]
pub struct MxsSimResult {
    pub sv: Vec<Vec<i8>>,
    pub transition_count: usize,
    pub transitions_per_sample: f64,
    pub sigma_se: f64,
    pub y_dac_mismatch: Vec<f64>,
    pub y_dac_transition: Vec<f64>,
}

/// Custom simultaneous mismatch + transition-error shaping simulator (extension distinct from
/// Schreier's `simulateTSMS` / `simulateBiDWA`; accepts unipolar counts `v[t] in 0..=M`).
#[allow(clippy::too_many_arguments)]
pub fn try_simulate_mxs_opts(
    v: &[i32],
    m: usize,
    mtf_opt: Option<&Zpk>,
    ttf_opt: Option<&Zpk>,
    dither: f64,
    elem_vals_opt: Option<&[f64]>,
    transition_weight: f64,
    seed: u64,
    record_selections: bool,
) -> Result<MxsSimResult, String> {
    if m == 0 {
        return Err("simulateMXS: M must be >= 1".to_string());
    }
    if !dither.is_finite() || dither < 0.0 || !transition_weight.is_finite() {
        return Err("simulateMXS: dither and transition_weight must be finite".to_string());
    }
    check_selection_budget(m, v.len(), record_selections, "simulateMXS")?;
    let default_tf = default_dwa_mtf();
    let (ord_m, am, cm) = extract_mtf_df2t(mtf_opt.unwrap_or(&default_tf))?;
    let (ord_t, at, ct) = extract_mtf_df2t(ttf_opt.unwrap_or(&default_tf))?;

    let dw: Vec<f64> = match elem_vals_opt {
        Some(w) => {
            if w.len() != m || !w.iter().all(|x| x.is_finite()) {
                return Err(format!("simulateMXS: elem_vals length must equal M = {}", m));
            }
            w.to_vec()
        }
        None => vec![1.0; m],
    };

    let n_samp = v.len();
    let mut sx_m = vec![vec![0.0; m]; ord_m];
    let mut sx_t = vec![vec![0.0; m]; ord_t];
    let mut sv_prev = vec![0i8; m];
    let mut sv = if record_selections {
        vec![vec![0i8; n_samp]; m]
    } else {
        Vec::new()
    };
    let mut y_dac_mismatch = Vec::with_capacity(n_samp);
    let mut y_dac_transition = Vec::with_capacity(n_samp);

    let mut rng = Rng::from_seed(seed);
    let mut sum_se2 = 0.0_f64;
    let mut total_transitions = 0usize;

    let mut sy_m = vec![0.0; m];
    let mut sy_t = vec![0.0; m];
    let mut score = vec![0.0; m];
    let mut se_m = vec![0.0; m];
    let mut se_t = vec![0.0; m];
    let mut sel = vec![0i8; m];
    let mut idx_buf = vec![0usize; m];

    for (t, &vt) in v.iter().enumerate() {
        if vt < 0 || (vt as usize) > m {
            return Err(format!(
                "simulateMXS: unipolar count v[{}] = {} out of range 0..={}",
                t, vt, m
            ));
        }
        let min_m = sx_m[0].iter().copied().fold(f64::INFINITY, f64::min);
        let min_t = sx_t[0].iter().copied().fold(f64::INFINITY, f64::min);
        for e in 0..m {
            sy_m[e] = sx_m[0][e] - min_m;
            sy_t[e] = sx_t[0][e] - min_t;
            let trans_sign = if sv_prev[e] == 0 { 1.0 } else { -1.0 };
            let dith = if dither > 0.0 {
                dither * rng.uniform_bipolar()
            } else {
                0.0
            };
            score[e] = sy_m[e] + transition_weight * trans_sign * sy_t[e] + dith;
        }

        select_unit_into(&score, vt as usize, &mut idx_buf, &mut sel);

        let mut dac_m = 0.0;
        let mut dac_t = 0.0;
        let mut mean_se_m = 0.0;
        let mut mean_se_t = 0.0;

        for e in 0..m {
            if record_selections {
                sv[e][t] = sel[e];
            }
            let trans = if sel[e] != sv_prev[e] { 1 } else { 0 };
            total_transitions += trans;
            if sel[e] != 0 {
                dac_m += dw[e];
            }
            dac_t += (trans as f64) * (dw[e] - 1.0);
            se_m[e] = (sel[e] as f64) - sy_m[e];
            se_t[e] = (trans as f64) - sy_t[e];
            mean_se_m += se_m[e];
            mean_se_t += se_t[e];
        }
        mean_se_m /= m as f64;
        mean_se_t /= m as f64;
        y_dac_mismatch.push(dac_m);
        y_dac_transition.push(dac_m + dac_t);

        for e in 0..m {
            let em = se_m[e] - mean_se_m;
            let et = se_t[e] - mean_se_t;
            sum_se2 += em * em;
            for r in 0..ord_m {
                let nz = if r + 1 < ord_m { sx_m[r + 1][e] } else { 0.0 };
                sx_m[r][e] = cm[r] * em - am[r] * sy_m[e] + nz;
            }
            for r in 0..ord_t {
                let nz = if r + 1 < ord_t { sx_t[r + 1][e] } else { 0.0 };
                sx_t[r][e] = ct[r] * et - at[r] * sy_t[e] + nz;
            }
            sv_prev[e] = sel[e];
        }
    }

    Ok(MxsSimResult {
        sv,
        transition_count: total_transitions,
        transitions_per_sample: (total_transitions as f64) / (n_samp.max(1) as f64),
        sigma_se: (sum_se2 / ((m * n_samp).max(1) as f64)).sqrt(),
        y_dac_mismatch,
        y_dac_transition,
    })
}

#[allow(clippy::too_many_arguments)]
pub fn try_simulate_mxs(
    v: &[i32],
    m: usize,
    mtf_opt: Option<&Zpk>,
    ttf_opt: Option<&Zpk>,
    dither: f64,
    elem_vals_opt: Option<&[f64]>,
    transition_weight: f64,
    seed: u64,
) -> Result<MxsSimResult, String> {
    try_simulate_mxs_opts(
        v,
        m,
        mtf_opt,
        ttf_opt,
        dither,
        elem_vals_opt,
        transition_weight,
        seed,
        true,
    )
}

pub fn simulate_mxs(
    v: &[i32],
    m: usize,
    mtf_opt: Option<&Zpk>,
    ttf_opt: Option<&Zpk>,
    dither: f64,
    elem_vals_opt: Option<&[f64]>,
    transition_weight: f64,
    seed: u64,
) -> MxsSimResult {
    try_simulate_mxs(v, m, mtf_opt, ttf_opt, dither, elem_vals_opt, transition_weight, seed)
        .expect("simulateMXS failed")
}

/// Result of `simulateQESL` (quadrature element selection logic).
#[derive(Clone, Debug)]
pub struct QeslSimResult {
    pub y_dac: Vec<C64>,
    pub sv_re: Vec<Vec<i8>>,
    pub sv_im: Vec<Vec<i8>>,
    pub sigma_se: f64,
}

/// Fallible MATLAB `simulateQESL(v_re, v_im, M=16, mtf, dw_re=None, dw_im=None)`:
/// Quadrature Element Selection Logic (unipolar counts `0..=M`).
/// Strictly rejects unequal `v_re.len() != v_im.len()` and out-of-range counts.
pub fn try_simulate_qesl_opts(
    v_re: &[i32],
    v_im: &[i32],
    m: usize,
    mtf: &Zpk,
    dw_re_opt: Option<&[f64]>,
    dw_im_opt: Option<&[f64]>,
    record_selections: bool,
) -> Result<QeslSimResult, String> {
    if m == 0 {
        return Err("simulateQESL: M must be >= 1".to_string());
    }
    if v_re.len() != v_im.len() {
        return Err(format!(
            "simulateQESL: v_re length ({}) must equal v_im length ({})",
            v_re.len(),
            v_im.len()
        ));
    }
    check_selection_budget(m, v_re.len(), record_selections, "simulateQESL")?;
    if !mtf.k.is_finite() || (mtf.k - C64::ONE).abs() > 1e-6 {
        return Err(format!("simulateQESL: monic MTF (k = 1) required, got {}", mtf.k));
    }
    let n_samp = v_re.len();
    let order = mtf.order().max(1);
    if order > 12 {
        return Err(format!(
            "simulateQESL: MTF order {} exceeds supported order limit 12",
            order
        ));
    }
    let ctf = mtf.to_complex_tf();
    let mut a_c = vec![C64::ZERO; order];
    let mut c_c = vec![C64::ZERO; order];
    for k in 0..order {
        let ak = if k + 1 < ctf.den.len() { ctf.den[k + 1] } else { C64::ZERO };
        let bk = if k + 1 < ctf.num.len() { ctf.num[k + 1] } else { C64::ZERO };
        a_c[k] = ak;
        c_c[k] = bk - ak;
    }

    let dw_re = match dw_re_opt {
        Some(w) => {
            if w.len() != m || !w.iter().all(|x| x.is_finite()) {
                return Err(format!("simulateQESL: dw_re length must equal M = {}", m));
            }
            w.to_vec()
        }
        None => vec![1.0; m],
    };
    let dw_im = match dw_im_opt {
        Some(w) => {
            if w.len() != m || !w.iter().all(|x| x.is_finite()) {
                return Err(format!("simulateQESL: dw_im length must equal M = {}", m));
            }
            w.to_vec()
        }
        None => vec![1.0; m],
    };

    let mut sx = vec![vec![C64::ZERO; m]; order];
    let mut sv_re = if record_selections {
        vec![vec![0i8; n_samp]; m]
    } else {
        Vec::new()
    };
    let mut sv_im = if record_selections {
        vec![vec![0i8; n_samp]; m]
    } else {
        Vec::new()
    };
    let mut y_dac = Vec::with_capacity(n_samp);
    let mut sum_se2 = 0.0_f64;

    let mut sy_re = vec![0.0; m];
    let mut sy_im = vec![0.0; m];
    let mut sel_re = vec![0i8; m];
    let mut sel_im = vec![0i8; m];
    let mut idx_buf = vec![0usize; m];
    let mut se = vec![C64::ZERO; m];

    for t in 0..n_samp {
        if v_re[t] < 0 || (v_re[t] as usize) > m || v_im[t] < 0 || (v_im[t] as usize) > m {
            return Err(format!(
                "simulateQESL: sample {} count ({}, {}) out of range 0..={}",
                t, v_re[t], v_im[t], m
            ));
        }
        let mut min_re = f64::INFINITY;
        let mut min_im = f64::INFINITY;
        for e in 0..m {
            let z = sx[0][e];
            sy_re[e] = z.re;
            sy_im[e] = z.im;
            if z.re < min_re {
                min_re = z.re;
            }
            if z.im < min_im {
                min_im = z.im;
            }
        }
        for e in 0..m {
            sy_re[e] -= min_re;
            sy_im[e] -= min_im;
        }

        select_unit_into(&sy_re, v_re[t] as usize, &mut idx_buf, &mut sel_re);
        select_unit_into(&sy_im, v_im[t] as usize, &mut idx_buf, &mut sel_im);

        let mut dac_re = 0.0;
        let mut dac_im = 0.0;
        let mut mean_se = C64::ZERO;

        for e in 0..m {
            if record_selections {
                sv_re[e][t] = sel_re[e];
                sv_im[e][t] = sel_im[e];
            }
            if sel_re[e] != 0 {
                dac_re += dw_re[e];
            }
            if sel_im[e] != 0 {
                dac_im += dw_im[e];
            }
            let err = C64::new((sel_re[e] as f64) - sy_re[e], (sel_im[e] as f64) - sy_im[e]);
            se[e] = err;
            mean_se += err;
        }
        mean_se = mean_se / (m as f64);
        y_dac.push(C64::new(dac_re, dac_im));

        for e in 0..m {
            let err = se[e] - mean_se;
            sum_se2 += err.norm_sqr();
            let w = C64::new(sy_re[e], sy_im[e]);
            for r in 0..order {
                let nz = if r + 1 < order { sx[r + 1][e] } else { C64::ZERO };
                sx[r][e] = c_c[r] * err - a_c[r] * w + nz;
            }
        }
    }

    Ok(QeslSimResult {
        y_dac,
        sv_re,
        sv_im,
        sigma_se: (sum_se2 / ((m * n_samp).max(1) as f64)).sqrt(),
    })
}

pub fn try_simulate_qesl(
    v_re: &[i32],
    v_im: &[i32],
    m: usize,
    mtf: &Zpk,
    dw_re_opt: Option<&[f64]>,
    dw_im_opt: Option<&[f64]>,
) -> Result<QeslSimResult, String> {
    try_simulate_qesl_opts(v_re, v_im, m, mtf, dw_re_opt, dw_im_opt, true)
}

pub fn simulate_qesl(
    v_re: &[i32],
    v_im: &[i32],
    m: usize,
    mtf: &Zpk,
    dw_re_opt: Option<&[f64]>,
    dw_im_opt: Option<&[f64]>,
) -> QeslSimResult {
    try_simulate_qesl(v_re, v_im, m, mtf, dw_re_opt, dw_im_opt).expect("simulateQESL failed")
}
