// SPDX-License-Identifier: MPL-2.0
//! Modulator realization, architecture mapping, transfer-function extraction,
//! dynamic-range scaling, and quadrature-to-real conversion matching Richard Schreier's
//! MATLAB Delta Sigma Toolbox (`delsig`).
//!
//! Includes:
//! - `Topology` (`CRFB`, `CRFBD`, `CRFF`, `CRFFD`, `CIFB`, `CIFF`, `PFF`, `Stratos`)
//! - `try_stuff_abcd` / `stuff_abcd` (`stuffABCD`), `map_abcd` (`mapABCD`)
//! - `realize_ntf` (`realizeNTF`), `realize_qntf` (`realizeQNTF`)
//! - `try_calculate_tf` / `calculate_tf` (`calculateTF`),
//!   `try_calculate_qtf_complex` / `try_calculate_qtf_real` (`calculateQTF`)
//! - `scale_abcd` (`scaleABCD`), `map_q_to_r` (`mapQtoR`)

use crate::lti::{
    assemble_abcd, cancel_pz, ss_to_tf_siso, ss_to_tf_siso_complex, try_partition_abcd,
    try_partition_abcd_complex, Zpk,
};
use crate::math::poly::cplxpair;
use crate::math::{C64, CMatrix, Matrix};
use crate::simulation::try_simulate_dsm_abcd_opts;
use std::f64::consts::PI;

/// Supported discrete-time modulator architectures (matching Schreier's `delsig`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Topology {
    CRFB,
    CRFBD,
    CRFF,
    CRFFD,
    CIFB,
    CIFF,
    PFF,
    Stratos,
}

impl Topology {
    pub fn from_str(s: &str) -> Result<Self, String> {
        match s.trim().to_ascii_uppercase().as_str() {
            "CRFB" => Ok(Topology::CRFB),
            "CRFBD" => Ok(Topology::CRFBD),
            "CRFF" => Ok(Topology::CRFF),
            "CRFFD" => Ok(Topology::CRFFD),
            "CIFB" => Ok(Topology::CIFB),
            "CIFF" => Ok(Topology::CIFF),
            "PFF" => Ok(Topology::PFF),
            "STRATOS" => Ok(Topology::Stratos),
            other => Err(format!(
                "Unknown topology '{}'. Expected one of: CRFB, CRFBD, CRFF, CRFFD, CIFB, CIFF, PFF, Stratos",
                other
            )),
        }
    }

    pub fn as_str(&self) -> &'static str {
        match self {
            Topology::CRFB => "CRFB",
            Topology::CRFBD => "CRFBD",
            Topology::CRFF => "CRFF",
            Topology::CRFFD => "CRFFD",
            Topology::CIFB => "CIFB",
            Topology::CIFF => "CIFF",
            Topology::PFF => "PFF",
            Topology::Stratos => "Stratos",
        }
    }
}

/// Structural coefficients `(a, g, b, c)` returned by `realizeNTF` / `mapABCD`
/// and consumed by `stuffABCD`.
#[derive(Clone, Debug)]
pub struct ModulatorCoeffs {
    pub a: Vec<f64>,
    pub g: Vec<f64>,
    pub b: Vec<f64>,
    pub c: Vec<f64>,
    pub form: Topology,
    /// Relative least-squares fit residual (populated by `realize_ntf`).
    pub fit_residual: Option<f64>,
    /// Independently verified maximum `|NTF_abcd - NTF_requested|` across the independent band-aware grid.
    pub ntf_max_err: Option<f64>,
    /// Independently verified maximum `|NTF_abcd - NTF_topology_target|` against the topology-adjusted
    /// target (always `<= 1e-4` for accepted realizations, distinguishing numerical fit error from
    /// intentional `CIFB`/`CIFF` `Re(z) = 1` zero shifting; resolving R5-02).
    pub effective_ntf_max_err: Option<f64>,
    /// True iff `CIFB` or `CIFF` intentionally shifted complex zeros off the unit circle to `1 + j*Im(z)`.
    pub zeros_shifted: bool,
    /// Independently computed `NTF` from `calculateTF(stuffABCD(...))`.
    pub achieved_ntf: Option<Zpk>,
    /// Conditioning diagnostic: `max_i |a_i| / min_{a_i != 0} |a_i|` (loop-filter gain dynamic range).
    pub coeff_spread: Option<f64>,
    /// Accuracy tier against the **requested** `ntf`:
    /// `"tight_1e7"` (`ntf_max_err <= 1e-7`), `"standard_1e4"` (`1e-7 < ntf_max_err <= 1e-4`), or
    /// `"topology_shifted"` (`CIFB`/`CIFF` with `zeros_shifted && ntf_max_err > 1e-4`).
    pub accuracy_tier: Option<&'static str>,
    /// Numerical realization accuracy tier against the **topology-adjusted** target `effective_ntf`
    /// (`"tight_1e7"` for `effective_ntf_max_err <= 1e-7`, `"standard_1e4"` for `<= 1e-4`).
    pub effective_accuracy_tier: Option<&'static str>,
    /// Realization warnings (e.g., CIFB/CIFF zero real-part shift to 1).
    pub warnings: Vec<String>,
}

/// Strictly validate and normalize coefficient vector dimensions to match `order = a.len()`.
/// Rejects empty `a`, non-finite entries, and mismatched `g`/`b`/`c` vector lengths instead of
/// silently truncating or padding.
fn validate_and_expand_coeffs(
    a: &[f64],
    g: &[f64],
    b: &[f64],
    c: &[f64],
) -> Result<(Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>), String> {
    let order = a.len();
    if order == 0 {
        return Err("stuffABCD: coefficient vector 'a' must be non-empty (order >= 1)".to_string());
    }
    if !a.iter().all(|v| v.is_finite()) {
        return Err("stuffABCD: 'a' contains non-finite entries".to_string());
    }
    let n_res = order / 2;
    let gv = if g.is_empty() && n_res == 0 {
        Vec::new()
    } else if g.len() == n_res {
        if !g.iter().all(|v| v.is_finite()) {
            return Err("stuffABCD: 'g' contains non-finite entries".to_string());
        }
        g.to_vec()
    } else if g.is_empty() {
        // Explicit convenience: empty `g` permitted as all-zero resonators (matching Schreier `g = zeros(1, floor(n/2))`)
        vec![0.0; n_res]
    } else {
        return Err(format!(
            "stuffABCD: 'g' length {} must equal floor(order/2) = {}",
            g.len(),
            n_res
        ));
    };

    let bv = if b.len() == order + 1 {
        if !b.iter().all(|v| v.is_finite()) {
            return Err("stuffABCD: 'b' contains non-finite entries".to_string());
        }
        b.to_vec()
    } else if b.len() == 1 {
        if !b[0].is_finite() {
            return Err("stuffABCD: scalar 'b' is non-finite".to_string());
        }
        let mut v = vec![0.0; order + 1];
        v[0] = b[0];
        v
    } else {
        return Err(format!(
            "stuffABCD: 'b' length {} must be 1 or order+1 = {}",
            b.len(),
            order + 1
        ));
    };

    let cv = if c.is_empty() {
        vec![1.0; order]
    } else if c.len() == 1 {
        if !c[0].is_finite() {
            return Err("stuffABCD: scalar 'c' is non-finite".to_string());
        }
        vec![c[0]; order]
    } else if c.len() == order {
        if !c.iter().all(|v| v.is_finite()) {
            return Err("stuffABCD: 'c' contains non-finite entries".to_string());
        }
        c.to_vec()
    } else {
        return Err(format!(
            "stuffABCD: 'c' length {} must be 1 or order = {}",
            c.len(),
            order
        ));
    };

    Ok((a.to_vec(), gv, bv, cv))
}

#[inline]
fn add_row(mat: &mut Matrix, dst: usize, src: usize, scale: f64) {
    if scale == 0.0 {
        return;
    }
    for col in 0..mat.cols {
        mat[(dst, col)] += scale * mat[(src, col)];
    }
}

/// Compute Schreier's frequency-based `PFF` split `(n1, n2)` where Branch 1 is `0..n1`
/// (`|theta - theta0| <= 0.5`) and Branch 2 is `n1..order` (`|theta - theta0| > 0.5`).
///
/// Uses the similarity-invariant 2x2 resonator loop product `g[k] * c[odd + 2*k + 1]`
/// (`2*(1 - cos(theta_k))`, 1-based MATLAB `c(2+odd:2:n)`), which stays invariant under ANY
/// nonzero diagonal state scaling `T = diag(s_0, ..., s_{n-1})` (resolving R4-01!).
fn pff_schreier_split(order: usize, g: &[f64], c: &[f64]) -> Result<(usize, usize), String> {
    let odd = order % 2;
    let n_res = order / 2;
    if n_res == 0 {
        return Err("stuffABCD(PFF): PFF requires order >= 2 with two separated frequency bands".to_string());
    }
    // Allow up to 16 ULPs (`~3.55e-15`) of binary64 diagonal-scaling rounding slack around `[-1, 1]`
    const PFF_ACOS_ROUND_TOL: f64 = 16.0 * f64::EPSILON;
    let mut theta = Vec::with_capacity(n_res);
    for k in 0..n_res {
        let c_idx = odd + 2 * k + 1;
        let arg = 1.0 - 0.5 * g[k] * c[c_idx];
        if !arg.is_finite() || !(-1.0 - PFF_ACOS_ROUND_TOL..=1.0 + PFF_ACOS_ROUND_TOL).contains(&arg) {
            return Err(format!(
                "stuffABCD(PFF): resonator parameter 1 - g[{}]*c[{}]/2 = {} outside [-1, 1]",
                k, c_idx, arg
            ));
        }
        theta.push(arg.clamp(-1.0, 1.0).acos());
    }
    let theta0 = if odd == 1 { 0.0 } else { theta[0] };
    let far: Vec<bool> = theta.iter().map(|&t| (t - theta0).abs() > 0.5).collect();
    let n2 = 2 * far.iter().filter(|&&is_far| is_far).count();
    let n1 = order - n2;
    if n2 == 0 || n1 == 0 {
        return Err(
            "stuffABCD(PFF): PFF requires resonators in two frequency bands separated by > 0.5 rad (n1 > 0 and n2 > 0)"
                .to_string(),
        );
    }
    let g1_count = (n1 - odd) / 2;
    if far[..g1_count].iter().any(|&f| f) || far[g1_count..].iter().any(|&f| !f) {
        return Err(
            "stuffABCD(PFF): resonator gains g must be ordered with band-1 (|theta - theta0| <= 0.5) before band-2"
                .to_string(),
        );
    }
    Ok((n1, n2))
}

/// Fallible MATLAB `stuffABCD(a, g, b, c, form='CRFB')`:
/// Computes the exact state-space matrix `ABCD = [A, B; C, D]` matching Richard Schreier's
/// `stuffABCD.m` row-operation definitions across all 8 discrete-time topologies:
/// - `CRFB`, `CRFBD`, `CIFB`, `CRFF`, `CIFF`, `Stratos`, `PFF`: `(order + 1) x (order + 2)`
/// - `CRFFD`: `(order + 2) x (order + 3)` (explicit extra output-delay state)
pub fn try_stuff_abcd(
    a: &[f64],
    g: &[f64],
    b: &[f64],
    c: &[f64],
    form: Topology,
) -> Result<Matrix, String> {
    let (a, g, b, c) = validate_and_expand_coeffs(a, g, b, c)?;
    let n = a.len();
    let odd = n % 2;
    let n_res = n / 2;

    let mut abcd = Matrix::zeros(n + 1, n + 2);
    for i in 0..n {
        abcd[(i, i)] = 1.0;
    }
    for i in 0..=n {
        abcd[(i, n)] = b[i];
    }
    if matches!(form, Topology::CRFB | Topology::CRFBD | Topology::CIFB) {
        for i in 0..n {
            abcd[(i, n + 1)] = -a[i];
        }
    } else {
        abcd[(0, n + 1)] = -c[0];
    }

    match form {
        Topology::CRFB => {
            let mut i = 1 - odd;
            while i < n {
                abcd[(i + 1, i)] = c[i];
                i += 2;
            }
            for k in 0..n_res {
                abcd[(odd + 2 * k, odd + 2 * k + 1)] = -g[k];
            }
            let mut i = 1 + odd;
            while i < n {
                add_row(&mut abcd, i, i - 1, c[i - 1]);
                i += 2;
            }
        }

        Topology::CIFB => {
            for i in 0..n {
                abcd[(i + 1, i)] = c[i];
            }
            for k in 0..n_res {
                abcd[(odd + 2 * k, odd + 2 * k + 1)] = -g[k];
            }
        }

        Topology::CIFF | Topology::Stratos => {
            for i in 0..(n - 1) {
                abcd[(i + 1, i)] = c[i + 1];
            }
            for k in 0..n_res {
                let r = odd + 2 * k;
                if form == Topology::CIFF {
                    abcd[(r, r + 1)] = -g[k];
                } else {
                    add_row(&mut abcd, r, r + 1, -g[k]);
                }
            }
            for i in 0..n {
                abcd[(n, i)] = a[i];
            }
        }

        Topology::CRFBD => {
            abcd[(n, n - 1)] = c[n - 1];
            let mut i = odd;
            while i < n {
                abcd[(i + 1, i)] = c[i];
                i += 2;
            }
            for k in 0..n_res {
                let r = odd + 2 * k;
                add_row(&mut abcd, r, r + 1, -g[k]);
            }
            if n > 2 {
                let mut i = 2 - odd;
                while i < n {
                    add_row(&mut abcd, i, i - 1, c[i - 1]);
                    i += 2;
                }
            }
        }

        Topology::CRFF => {
            let mut i = 0;
            while i + 1 < n {
                abcd[(i + 1, i)] = c[i + 1];
                i += 2;
            }
            if odd == 1 {
                for k in 0..n_res {
                    abcd[(1 + 2 * k, 2 + 2 * k)] = -g[k];
                }
            } else {
                for k in 0..n_res {
                    add_row(&mut abcd, 2 * k, 2 * k + 1, -g[k]);
                }
            }
            let mut i = 2;
            while i < n {
                add_row(&mut abcd, i, i - 1, c[i]);
                i += 2;
            }
            let mut i = 0;
            while i < n {
                abcd[(n, i)] = a[i];
                i += 2;
            }
            let mut i = 1;
            while i < n {
                add_row(&mut abcd, n, i, a[i]);
                i += 2;
            }
        }

        Topology::CRFFD => {
            let mut i = 1;
            while i + 1 < n {
                abcd[(i + 1, i)] = c[i + 1];
                i += 2;
            }
            if odd == 1 {
                for k in 0..n_res {
                    add_row(&mut abcd, 1 + 2 * k, 2 + 2 * k, -g[k]);
                }
            } else {
                for k in 0..n_res {
                    abcd[(2 * k, 2 * k + 1)] = -g[k];
                }
            }
            let mut i = 1;
            while i < n {
                add_row(&mut abcd, i, i - 1, c[i]);
                i += 2;
            }
            let mut i = 1;
            while i < n {
                abcd[(n, i)] = a[i];
                i += 2;
            }
            let mut i = 0;
            while i < n {
                add_row(&mut abcd, n, i, a[i]);
                i += 2;
            }
            if !abcd.is_finite() {
                return Err("NumericalOverflow: stuffABCD(CRFFD) produced non-finite matrix entries".to_string());
            }
            // Augment with extra output-delay state x_n[k+1] = y_pre[k], y[k] = x_n[k]
            let mut aug = Matrix::zeros(n + 2, n + 3);
            for r in 0..=n {
                for col in 0..n {
                    aug[(r, col)] = abcd[(r, col)];
                }
                aug[(r, n)] = 0.0;
                aug[(r, n + 1)] = abcd[(r, n)];
                aug[(r, n + 2)] = abcd[(r, n + 1)];
            }
            aug[(n + 1, n)] = 1.0;
            return Ok(aug);
        }

        Topology::PFF => {
            let (n1, _n2) = pff_schreier_split(n, &g, &c)?;
            abcd[(n1, n + 1)] = -c[n1];
            for &(lo, hi) in &[(0usize, n1), (n1, n)] {
                let mut i = lo;
                while i + 1 < hi {
                    abcd[(i + 1, i)] = c[i + 1];
                    i += 2;
                }
                if lo == 0 && odd == 1 {
                    let mut i = 1;
                    while i + 1 < n1 {
                        abcd[(i, i + 1)] = -g[(i - 1) / 2];
                        i += 2;
                    }
                } else {
                    let mut i = lo;
                    while i < hi {
                        add_row(&mut abcd, i, i + 1, -g[(i - odd) / 2]);
                        i += 2;
                    }
                }
                let mut i = lo + 2;
                while i < hi {
                    add_row(&mut abcd, i, i - 1, c[i]);
                    i += 2;
                }
                let mut i = lo;
                while i < hi {
                    abcd[(n, i)] = a[i];
                    i += 2;
                }
                let mut i = lo + 1;
                while i < hi {
                    add_row(&mut abcd, n, i, a[i]);
                    i += 2;
                }
            }
        }
    }

    if !abcd.is_finite() {
        return Err(format!(
            "NumericalOverflow: stuffABCD({}) produced non-finite matrix entries",
            form.as_str()
        ));
    }

    Ok(abcd)
}

/// Convenience wrapper for `try_stuff_abcd` (panics only on invalid arguments).
pub fn stuff_abcd(a: &[f64], g: &[f64], b: &[f64], c: &[f64], form: Topology) -> Matrix {
    try_stuff_abcd(a, g, b, c, form).expect("stuffABCD invalid arguments")
}

/// MATLAB `mapABCD(ABCD, form='CRFB')`:
/// Exact inverse of `stuffABCD` — un-peels Schreier's `stuffABCD.m` row operations in reverse
/// order to extract structural coefficients `(a, g, b, c)` across all 8 topologies.
pub fn map_abcd(abcd: &Matrix, form: Topology) -> Result<ModulatorCoeffs, String> {
    if !abcd.is_finite() {
        return Err("mapABCD: ABCD contains non-finite entries".to_string());
    }
    if abcd.rows + 1 != abcd.cols {
        return Err(format!(
            "mapABCD: expected (n_states+1)x(n_states+2) matrix, got {}x{}",
            abcd.rows, abcd.cols
        ));
    }

    if form == Topology::CRFFD {
        if abcd.rows < 3 {
            return Err(format!(
                "mapABCD(CRFFD): expected (order+2)x(order+3) matrix with order>=1, got {}x{}",
                abcd.rows, abcd.cols
            ));
        }
        let n_st = abcd.rows - 1;
        let n = n_st - 1;
        let odd = n % 2;
        let n_res = n / 2;

        // Schreier mapABCD.m: `yscale = ABCD(order+2, order+1)` scales the output delay state `x_n`
        // (e.g. after dynamic-range scaling `scaleABCD`). Undo `yscale` on row `n` before reversing
        // the `add_row(n, i, a[i])` combinations so both `a` and `b[n]` preserve exact NTF/STF gain (R3-01)!
        let yscale = abcd[(n + 1, n)];
        if !yscale.is_finite() || yscale == 0.0 {
            return Err(format!(
                "mapABCD(CRFFD): output delay-state gain ABCD({}, {}) must be finite and nonzero, got {}",
                n + 1,
                n,
                yscale
            ));
        }

        // Un-augment (n+2)x(n+3) back to pre-delay (n+1)x(n+2) matrix `w`
        let mut w = Matrix::zeros(n + 1, n + 2);
        for r in 0..=n {
            for col in 0..n {
                w[(r, col)] = abcd[(r, col)];
            }
            w[(r, n)] = abcd[(r, n + 1)];
            w[(r, n + 1)] = abcd[(r, n + 2)];
        }
        for col in 0..w.cols {
            w[(n, col)] *= yscale;
        }

        let mut a = vec![0.0; n];
        let mut g = vec![0.0; n_res];
        let mut b = vec![0.0; n + 1];
        let mut c = vec![1.0; n];

        c[0] = -w[(0, n + 1)];
        for m in 1..n {
            c[m] = w[(m, m - 1)];
        }

        // Undo row n: `for i in (0..n).step_by(2) { add_row(n, i, a[i]) }`
        // Even columns of even rows had 1 on diagonal and 0 in all other even columns.
        let mut i = 0;
        while i < n {
            a[i] = w[(n, i)];
            add_row(&mut w, n, i, -a[i]);
            i += 2;
        }
        let mut i = 1;
        while i < n {
            a[i] = w[(n, i)];
            i += 2;
        }
        b[n] = w[(n, n)];

        // Undo `for i in (1..n).step_by(2) { add_row(i, i-1, c[i]) }`
        let mut i = 1;
        while i < n {
            add_row(&mut w, i, i - 1, -c[i]);
            i += 2;
        }

        // Extract g and undo resonator add_row (for odd order)
        if odd == 1 {
            for k in 0..n_res {
                let r = 1 + 2 * k;
                g[k] = -w[(r, r + 1)];
                add_row(&mut w, r, r + 1, g[k]);
            }
        } else {
            for k in 0..n_res {
                g[k] = -w[(2 * k, 2 * k + 1)];
            }
        }

        for m in 0..n {
            b[m] = w[(m, n)];
        }

        return Ok(ModulatorCoeffs {
            a,
            g,
            b,
            c,
            form,
            fit_residual: None,
            ntf_max_err: None,
            effective_ntf_max_err: None,
            zeros_shifted: false,
            achieved_ntf: None,
            coeff_spread: None,
            accuracy_tier: None,
            effective_accuracy_tier: None,
            warnings: Vec::new(),
        });
    }

    if abcd.rows < 2 {
        return Err(format!(
            "mapABCD: expected (order+1)x(order+2) with order>=1, got {}x{}",
            abcd.rows, abcd.cols
        ));
    }
    let n = abcd.rows - 1;
    let odd = n % 2;
    let n_res = n / 2;

    let mut w = abcd.clone();
    let mut a = vec![0.0; n];
    let mut g = vec![0.0; n_res];
    let mut b = vec![0.0; n + 1];
    let mut c = vec![1.0; n];

    match form {
        Topology::CRFB => {
            for m in 0..n {
                c[m] = w[(m + 1, m)];
            }
            let mut i = 1 + odd;
            while i < n {
                add_row(&mut w, i, i - 1, -c[i - 1]);
                i += 2;
            }
            for k in 0..n_res {
                g[k] = -w[(odd + 2 * k, odd + 2 * k + 1)];
            }
            for m in 0..=n {
                b[m] = w[(m, n)];
            }
            for m in 0..n {
                a[m] = -w[(m, n + 1)];
            }
        }

        Topology::CRFBD => {
            for m in 0..n {
                c[m] = w[(m + 1, m)];
            }
            if n > 2 {
                let mut i = 2 - odd;
                while i < n {
                    add_row(&mut w, i, i - 1, -c[i - 1]);
                    i += 2;
                }
            }
            for k in 0..n_res {
                let r = odd + 2 * k;
                g[k] = -w[(r, r + 1)];
                add_row(&mut w, r, r + 1, g[k]);
            }
            for m in 0..=n {
                b[m] = w[(m, n)];
            }
            for m in 0..n {
                a[m] = -w[(m, n + 1)];
            }
        }

        Topology::CIFB => {
            for m in 0..n {
                c[m] = w[(m + 1, m)];
            }
            for k in 0..n_res {
                g[k] = -w[(odd + 2 * k, odd + 2 * k + 1)];
            }
            for m in 0..=n {
                b[m] = w[(m, n)];
            }
            for m in 0..n {
                a[m] = -w[(m, n + 1)];
            }
        }

        Topology::CIFF | Topology::Stratos => {
            c[0] = -w[(0, n + 1)];
            for m in 0..(n - 1) {
                c[m + 1] = w[(m + 1, m)];
            }
            for k in 0..n_res {
                let r = odd + 2 * k;
                g[k] = -w[(r, r + 1)];
                if form == Topology::Stratos {
                    add_row(&mut w, r, r + 1, g[k]);
                }
            }
            for m in 0..=n {
                b[m] = w[(m, n)];
            }
            for m in 0..n {
                a[m] = w[(n, m)];
            }
        }

        Topology::CRFF => {
            c[0] = -w[(0, n + 1)];
            for m in 1..n {
                c[m] = w[(m, m - 1)];
            }
            let mut i = 1;
            while i < n {
                a[i] = w[(n, i)];
                add_row(&mut w, n, i, -a[i]);
                i += 2;
            }
            let mut i = 0;
            while i < n {
                a[i] = w[(n, i)];
                i += 2;
            }
            b[n] = w[(n, n)];

            let mut i = 2;
            while i < n {
                add_row(&mut w, i, i - 1, -c[i]);
                i += 2;
            }
            if odd == 1 {
                for k in 0..n_res {
                    g[k] = -w[(1 + 2 * k, 2 + 2 * k)];
                }
            } else {
                for k in 0..n_res {
                    let r = 2 * k;
                    g[k] = -w[(r, r + 1)];
                    add_row(&mut w, r, r + 1, g[k]);
                }
            }
            for m in 0..n {
                b[m] = w[(m, n)];
            }
        }

        Topology::PFF => {
            // Locate Branch 2 start n1 from B2 column (row > 0 with nonzero feedback entry)
            let mut n1_opt = None;
            for r in 1..n {
                if w[(r, n + 1)].abs() > 0.0 {
                    n1_opt = Some(r);
                    break;
                }
            }
            let n1 = n1_opt.ok_or_else(|| {
                "mapABCD(PFF): could not locate second parallel branch entry in B2 column".to_string()
            })?;
            if (n - n1) % 2 != 0 {
                return Err(format!(
                    "mapABCD(PFF): second branch length n - n1 = {} must be even",
                    n - n1
                ));
            }
            c[0] = -w[(0, n + 1)];
            c[n1] = -w[(n1, n + 1)];
            for &(lo, hi) in &[(0usize, n1), (n1, n)] {
                for m in (lo + 1)..hi {
                    c[m] = w[(m, m - 1)];
                }
                let mut i = lo + 1;
                while i < hi {
                    a[i] = w[(n, i)];
                    add_row(&mut w, n, i, -a[i]);
                    i += 2;
                }
                let mut i = lo;
                while i < hi {
                    a[i] = w[(n, i)];
                    i += 2;
                }
                let mut i = lo + 2;
                while i < hi {
                    add_row(&mut w, i, i - 1, -c[i]);
                    i += 2;
                }
                if lo == 0 && odd == 1 {
                    let mut i = 1;
                    while i + 1 < n1 {
                        g[(i - 1) / 2] = -w[(i, i + 1)];
                        i += 2;
                    }
                } else {
                    let mut i = lo;
                    while i < hi {
                        let gk = -w[(i, i + 1)];
                        g[(i - odd) / 2] = gk;
                        add_row(&mut w, i, i + 1, gk);
                        i += 2;
                    }
                }
            }
            for m in 0..=n {
                b[m] = w[(m, n)];
            }
        }

        Topology::CRFFD => unreachable!(),
    }

    Ok(ModulatorCoeffs {
        a,
        g,
        b,
        c,
        form,
        fit_residual: None,
        ntf_max_err: None,
        effective_ntf_max_err: None,
        zeros_shifted: false,
        achieved_ntf: None,
        coeff_spread: None,
        accuracy_tier: None,
        effective_accuracy_tier: None,
        warnings: Vec::new(),
    })
}

/// Extract and validate resonator gains `g[0..order/2]` from the NTF zeros according to `form`.
/// Returns `(g, zeros_shifted, warnings)`, keeping realizability tolerances (`1e-4`), human-readable
/// warning thresholds (`1e-4`), and the exact structural `CIFB`/`CIFF` `Re(z) -> 1` transformation
/// flag `zeros_shifted` (`|Re(z) - 1| > 16 * EPSILON`) cleanly separated (resolving R6-02!).
fn extract_and_validate_resonator_g(
    zeros: &[C64],
    form: Topology,
) -> Result<(Vec<f64>, bool, Vec<String>), String> {
    let order = zeros.len();
    let paired = cplxpair(zeros, 1e-7);
    let is_ci = matches!(form, Topology::CIFB | Topology::CIFF);

    let mut pairs: Vec<(C64, C64)> = Vec::new();
    let mut reals: Vec<f64> = Vec::new();
    let mut i = 0;
    while i < paired.len() {
        let z = paired[i];
        if !z.is_finite() {
            return Err("realizeNTF: NTF contains non-finite zeros".to_string());
        }
        if z.im.abs() > 1e-7 {
            if i + 1 >= paired.len() || (paired[i + 1] - z.conj()).abs() > 1e-5 {
                return Err(format!(
                    "realizeNTF: complex zero {} lacks conjugate partner (real DT topology requires real coefficients)",
                    z
                ));
            }
            pairs.push((z, paired[i + 1]));
            i += 2;
        } else {
            reals.push(z.re);
            i += 1;
        }
    }

    // For odd order, consume one real zero which MUST be at z = 1 (pure discrete integrator)
    if order % 2 == 1 {
        let pos_one = reals
            .iter()
            .position(|&r| (r - 1.0).abs() <= 1e-5);
        match pos_one {
            Some(idx) => {
                reals.remove(idx);
            }
            None => {
                return Err(format!(
                    "realizeNTF({}): odd-order real DT topology requires a real NTF zero at z = 1; got real zeros {:?}",
                    form.as_str(),
                    reals
                ));
            }
        }
    }

    // Remaining real zeros must come in realizable pairs (specifically z = 1 pairs for undamped resonators)
    if reals.len() % 2 != 0 {
        return Err("realizeNTF: unpaired real zero after odd-order extraction".to_string());
    }
    let mut g_dc = Vec::new();
    let mut g_res = Vec::new();
    let mut warnings = Vec::new();

    for chunk in reals.chunks_exact(2) {
        let (r1, r2) = (chunk[0], chunk[1]);
        if (r1 - 1.0).abs() <= 1e-5 && (r2 - 1.0).abs() <= 1e-5 {
            g_dc.push(0.0);
        } else if !is_ci && (r1 * r2 - 1.0).abs() <= 1e-5 {
            // Real reciprocal pair (r, 1/r): (z - r)(z - 1/r) = (z-1)^2 + (2 - r - 1/r)*z
            g_res.push(2.0 - r1 - r2);
        } else {
            return Err(format!(
                "realizeNTF({}): real zero pair ({}, {}) cannot be realized by lossless DT resonators (expected z = 1)",
                form.as_str(),
                r1,
                r2
            ));
        }
    }

    let mut zeros_shifted = false;
    let mut warn_shifted_ci = false;
    for (z1, z2) in pairs {
        if is_ci {
            // Schreier's CIFB/CIFF uses g = Im(z)^2 with resonator zeros at 1 +- j*sqrt(g).
            // Accept exact 1 +- j*Im(z) or standard unit-circle zeros (matching Schreier's realizeNTF.m).
            let on_unit_circle = (z1.abs() - 1.0).abs() <= 1e-4;
            let within_re_one_tol = (z1.re - 1.0).abs() <= 1e-4;
            if !on_unit_circle && !within_re_one_tol {
                return Err(format!(
                    "realizeNTF({}): complex zero pair ({}, {}) is neither on unit circle nor Re(z)=1",
                    form.as_str(),
                    z1,
                    z2
                ));
            }
            // Explicitly record whether CIFB/CIFF structurally moves `Re(z) -> 1.0` (e.g. unit-circle
            // zeros at high OSR 129..256 where `0 < 1 - Re(z) <= 1e-4` still shifts the passband notch; R6-02!)
            if (z1.re - 1.0).abs() > 16.0 * f64::EPSILON {
                zeros_shifted = true;
            }
            if !within_re_one_tol {
                warn_shifted_ci = true;
            }
            g_res.push(z1.im * z1.im);
        } else {
            // Lossless resonator denominator (z - 1)^2 + g*z = z^2 - (2 - g)*z + 1 has |z1|^2 = z1*z2 = 1.
            let prod = (z1 * z2).re;
            if (prod - 1.0).abs() > 1e-4 {
                return Err(format!(
                    "realizeNTF({}): complex zero pair ({}, {}) has |z|^2 = {:.6} != 1; lossless DT resonators require unit-circle zeros",
                    form.as_str(),
                    z1,
                    z2,
                    prod
                ));
            }
            g_res.push((C64::ONE - z1).norm_sqr());
        }
    }

    if warn_shifted_ci {
        warnings.push(format!(
            "{}: Schreier convention uses g = Im(z)^2, shifting complex resonator zero real parts to 1.0 (achieved NTF poles match target exactly)",
            form.as_str()
        ));
    }

    // Sort resonator gains in ascending order (smallest frequency / DC first, highest frequency last)
    // so Schreier's PFF frequency partition (`|theta - theta0| > 0.5`) sees Band 1 before Band 2.
    g_res.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let mut g = g_dc;
    g.extend(g_res);
    if g.len() != order / 2 {
        return Err(format!(
            "realizeNTF: extracted {} resonator gains for order {}",
            g.len(),
            order
        ));
    }
    Ok((g, zeros_shifted, warnings))
}

/// Select `m` well-conditioned complex test points `z_k` on the unit circle away from all poles/zeros,
/// including clustered frequency points near `z = 1` / resonator zeros for higher-order conditioning.
fn choose_test_points(avoid: &[C64], m: usize) -> Vec<C64> {
    let mut pts: Vec<C64> = Vec::with_capacity(m);
    // Extract sorted non-negative angles of `avoid` roots near the unit circle so we place
    // interleaved midpoints BETWEEN clustered passband zeros and across the transition knee
    // (mirroring Schreier's `realizeNTF.m` interleaved `zSet` construction!).
    let mut root_angles: Vec<f64> = avoid
        .iter()
        .filter(|z| z.is_finite() && (z.abs() - 1.0).abs() < 0.25)
        .map(|z| z.arg().abs())
        .collect();
    root_angles.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    root_angles.dedup_by(|a, b| (*a - *b).abs() < 1e-7);

    let mut cand_angles: Vec<f64> = Vec::with_capacity(m * 10);
    for win in root_angles.windows(2) {
        let mid = 0.5 * (win[0] + win[1]);
        if mid > 1e-5 && mid < PI - 1e-5 {
            cand_angles.push(mid);
        }
    }
    if let (Some(&th_lo), Some(&th_hi)) = (root_angles.first(), root_angles.last()) {
        let span = (th_hi - th_lo).max(2e-3);
        // Symmetric transition-knee points on BOTH sides of the passband (critical for high-f0 bandpass!)
        for &mult in &[0.08_f64, 0.20, 0.45, 0.90, 1.80, 3.50, 7.0] {
            let hi_cand = th_hi + span * mult;
            if hi_cand > 1e-4 && hi_cand < PI - 1e-4 {
                cand_angles.push(hi_cand);
            }
            let lo_cand = th_lo - span * mult;
            if lo_cand > 1e-4 && lo_cand < PI - 1e-4 {
                cand_angles.push(lo_cand);
            }
        }
    }
    for k in 1..=(m / 2).max(6) {
        let frac = (k as f64) / ((m / 2).max(6) as f64 + 1.0);
        cand_angles.push(0.002 * (500.0_f64).powf(frac));
    }
    let mut angle = 0.097;
    let step = PI / (m as f64 + 1.0);
    for tries in 0..(m * 25) {
        cand_angles.push(angle);
        angle += step * 0.73;
        if angle > PI - 0.03 {
            angle = 0.04 + 0.011 * (tries as f64);
        }
    }
    let min_avoid = 1e-4_f64;
    let min_pt_sep = 2e-4_f64;
    for theta in cand_angles {
        if pts.len() >= m {
            break;
        }
        let z = C64::cis(theta);
        let d_avoid = avoid
            .iter()
            .map(|&a| (z - a).abs())
            .fold(f64::INFINITY, f64::min);
        let d_pts = pts
            .iter()
            .map(|&p| (z - p).abs())
            .fold(f64::INFINITY, f64::min);
        if d_avoid > min_avoid && d_pts > min_pt_sep {
            pts.push(z);
        }
    }
    while pts.len() < m {
        let theta = 2.0 * PI * (pts.len() as f64) / (m as f64 + 1.0) + 0.31;
        pts.push(C64::from_polar(1.15, theta));
    }
    pts
}

/// Solve a `2*n_pts x cols` stacked real/imag frequency-matching linear least-squares system
/// `mat * x ≈ rhs` with per-frequency 2-row equilibration (eliminating `|det(z_m I - A_open)|^{-order}`
/// pole blowup near clustered passband zeros) and column 2-norm equilibration (balancing cascade
/// integrator dynamic range across orders up to `12..14`).
///
/// Returns `(x, numerical_rank, equilibrated_relative_residual)`.
fn solve_equilibrated_lstsq(mat: &Matrix, rhs: &[f64]) -> (Vec<f64>, usize, f64) {
    let rows = mat.rows;
    let cols = mat.cols;
    let mut m_eq = mat.clone();
    let mut r_eq = rhs.to_vec();

    // 1. Equilibrate each complex frequency equation (rows 2*m and 2*m + 1)
    let n_pairs = rows / 2;
    for m in 0..n_pairs {
        let r0 = 2 * m;
        let r1 = 2 * m + 1;
        let mut row_sq = r_eq[r0] * r_eq[r0] + r_eq[r1] * r_eq[r1];
        for j in 0..cols {
            row_sq += m_eq[(r0, j)] * m_eq[(r0, j)] + m_eq[(r1, j)] * m_eq[(r1, j)];
        }
        let scale = row_sq.sqrt();
        if scale.is_finite() && scale > 0.0 {
            let exp = crate::math::complex::ilogb_f64(scale);
            for j in 0..cols {
                m_eq[(r0, j)] = crate::math::complex::scalbn_f64(m_eq[(r0, j)], -exp);
                m_eq[(r1, j)] = crate::math::complex::scalbn_f64(m_eq[(r1, j)], -exp);
            }
            r_eq[r0] = crate::math::complex::scalbn_f64(r_eq[r0], -exp);
            r_eq[r1] = crate::math::complex::scalbn_f64(r_eq[r1], -exp);
        }
    }

    // 2. Equilibrate columns by radix-2 exponent of column 2-norm
    let mut col_exps = vec![0i32; cols];
    for j in 0..cols {
        let mut c_sq = 0.0_f64;
        for r in 0..rows {
            c_sq += m_eq[(r, j)] * m_eq[(r, j)];
        }
        let c_norm = c_sq.sqrt();
        if c_norm.is_finite() && c_norm > 0.0 {
            let exp = crate::math::complex::ilogb_f64(c_norm);
            col_exps[j] = exp;
            for r in 0..rows {
                m_eq[(r, j)] = crate::math::complex::scalbn_f64(m_eq[(r, j)], -exp);
            }
        }
    }

    let rhs_eq_norm = r_eq.iter().map(|v| v * v).sum::<f64>().sqrt().max(1.0);
    let (mut y, rank, res_eq) = m_eq.lstsq_vec_info(&r_eq);
    for j in 0..cols {
        y[j] = crate::math::complex::scalbn_f64(y[j], -col_exps[j]);
    }
    (y, rank, res_eq / rhs_eq_norm)
}

/// MATLAB `realizeNTF(ntf, form='CRFB', stf=None)`:
/// Converts a Noise Transfer Function `ntf` (and optional `stf`, default unity `STF(z) = 1`)
/// into structural coefficients `(a, g, b, c)` for the specified `form` topology.
///
/// Validates zero/pole realizability, checks least-squares residual, and independently verifies
/// `calculateTF(stuffABCD(a, g, b, c, form))` against `ntf`.
pub fn realize_ntf(
    ntf: &Zpk,
    form: Topology,
    stf: Option<&Zpk>,
) -> Result<ModulatorCoeffs, String> {
    let order = ntf.order();
    if order == 0 {
        return Err("realizeNTF: NTF order must be >= 1".to_string());
    }
    if ntf.zeros.len() != order {
        return Err(format!(
            "realizeNTF: NTF must have equal number of zeros ({}) and poles ({})",
            ntf.zeros.len(),
            order
        ));
    }
    if !ntf.k.is_finite() || (ntf.k - C64::ONE).abs() > 1e-6 {
        return Err(format!(
            "realizeNTF: realizable NTF requires monic gain k = 1 (NTF(inf) = 1), got {}",
            ntf.k
        ));
    }
    if !ntf.poles.iter().all(|p| p.is_finite()) {
        return Err("realizeNTF: NTF contains non-finite poles".to_string());
    }
    // Check poles are conjugate symmetric (real filter)
    let paired_p = cplxpair(&ntf.poles, 1e-7);
    let mut pi = 0;
    while pi < paired_p.len() {
        if paired_p[pi].im.abs() > 1e-7 {
            if pi + 1 >= paired_p.len() || (paired_p[pi + 1] - paired_p[pi].conj()).abs() > 1e-5 {
                return Err(format!(
                    "realizeNTF: complex pole {} lacks conjugate partner (use realizeQNTF for complex NTFs)",
                    paired_p[pi]
                ));
            }
            pi += 2;
        } else {
            pi += 1;
        }
    }

    let (g, zeros_shifted, warnings) = extract_and_validate_resonator_g(&ntf.zeros, form)?;
    let c = vec![1.0; order];

    // Check PFF frequency separation and branch distinctness
    let mut pff_n1 = 0usize;
    if form == Topology::PFF {
        let (n1, _n2) = pff_schreier_split(order, &g, &c)?;
        pff_n1 = n1;
        let odd = order % 2;
        let br1_g_end = (n1 - odd) / 2;
        for &g1 in &g[..br1_g_end] {
            for &g2 in &g[br1_g_end..] {
                if (g1 - g2).abs() < 1e-10 {
                    return Err(
                        "realizeNTF(PFF): parallel branches share an identical resonator frequency; use opt>=1 or CRFF"
                            .to_string(),
                    );
                }
            }
        }
    }

    // Build realized open-loop zeros (eigenvalues of open-loop A, excluding any CRFFD extra z=0 state)
    let zero_a = vec![0.0; order];
    let zero_b = vec![0.0; order + 1];
    let abcd_probe = try_stuff_abcd(&zero_a, &g, &zero_b, &c, form)?;
    let (a_open, _, c_open_mat, _) = try_partition_abcd(&abcd_probe, 2)?;
    let mut open_zeros = a_open.try_eigvals()?;
    if form == Topology::CRFFD {
        // Remove the single structural delay eigenvalue at z = 0
        if let Some(pos) = open_zeros.iter().position(|z| z.abs() < 1e-9) {
            open_zeros.remove(pos);
        }
    }
    let effective_ntf = Zpk::discrete(open_zeros, ntf.poles.clone(), 1.0);

    let mut avoid = ntf.zeros.clone();
    avoid.extend_from_slice(&effective_ntf.zeros);
    avoid.extend_from_slice(&ntf.poles);
    let n_pts = (3 * order).max(16);
    let z_pts = choose_test_points(&avoid, n_pts);

    // 1. Solve for `a[0..order]` from L1(z) = 1 - 1 / NTF_effective(z)
    // Precompute basis columns (B2_j, C_j, D2_j) once per j, and factor/solve (zm*I - A_open)^T ONCE
    // per test frequency zm when C is fixed (FB forms), avoiding O(order^4) redundant factorizations!
    let n_st = a_open.rows;
    let is_fb = matches!(form, Topology::CRFB | Topology::CRFBD | Topology::CIFB);
    let mut basis_b2: Vec<Vec<f64>> = Vec::with_capacity(order);
    let mut basis_c: Vec<Vec<f64>> = Vec::with_capacity(order);
    let mut basis_d2: Vec<f64> = Vec::with_capacity(order);
    let mut basis_a: Vec<Matrix> = Vec::with_capacity(order);
    let mut a_varies_with_a = false;
    for j in 0..order {
        let mut e_j = vec![0.0; order];
        e_j[j] = 1.0;
        let abcd_j = try_stuff_abcd(&e_j, &g, &zero_b, &c, form)?;
        let (aj, bj, cj, dj) = try_partition_abcd(&abcd_j, 2)?;
        if form == Topology::CRFFD {
            // In CRFFD, row `order` of A depends linearly on `a`!
            a_varies_with_a = true;
        }
        basis_a.push(aj);
        basis_b2.push(bj.col(1));
        basis_c.push(cj.row(0).to_vec());
        basis_d2.push(dj[(0, 1)]);
    }

    let mut t_mat = Matrix::zeros(2 * n_pts, order);
    let mut rhs = vec![0.0; 2 * n_pts];
    if !a_varies_with_a {
        // A_open is completely independent of `a[0..order]`!
        let b2_fixed = basis_b2[0].clone();
        let c_fixed = c_open_mat.row(0).to_vec();
        for (m, &zm) in z_pts.iter().enumerate() {
            if is_fb {
                // Solve (zm*I - A_open^T) w = c_fixed^T ONCE per zm, then val_j = w · B2_j + D2_j
                let mut zia_t = CMatrix::zeros(n_st, n_st);
                for r in 0..n_st {
                    for col in 0..n_st {
                        zia_t[(r, col)] = C64::from_real(-a_open[(col, r)]);
                    }
                    zia_t[(r, r)] += zm;
                }
                let cc: Vec<C64> = c_fixed.iter().map(|&v| C64::from_real(v)).collect();
                let w = zia_t.solve_vec(&cc).unwrap_or_else(|| zia_t.lstsq_vec(&cc));
                for j in 0..order {
                    let mut val = C64::from_real(basis_d2[j]);
                    for r in 0..n_st {
                        val += w[r] * basis_b2[j][r];
                    }
                    t_mat[(2 * m, j)] = val.re;
                    t_mat[(2 * m + 1, j)] = val.im;
                }
            } else {
                // FF forms: B2 is independent of `a`! Solve (zm*I - A_open) x = B2 ONCE per zm, then val_j = C_j · x + D2_j
                let mut zia = CMatrix::zeros(n_st, n_st);
                for r in 0..n_st {
                    for col in 0..n_st {
                        zia[(r, col)] = C64::from_real(-a_open[(r, col)]);
                    }
                    zia[(r, r)] += zm;
                }
                let bc: Vec<C64> = b2_fixed.iter().map(|&v| C64::from_real(v)).collect();
                let x = zia.solve_vec(&bc).unwrap_or_else(|| zia.lstsq_vec(&bc));
                for j in 0..order {
                    let mut val = C64::from_real(basis_d2[j]);
                    for r in 0..n_st {
                        val += x[r] * basis_c[j][r];
                    }
                    t_mat[(2 * m, j)] = val.re;
                    t_mat[(2 * m + 1, j)] = val.im;
                }
            }
        }
    } else {
        // CRFFD: states 0..order evolve independently of `a` (`A_sub`, `B2_sub`), and state `order` is delayed output!
        // Solve the `order x order` core `(zm*I - A_core) x_core = B2_core` ONCE per zm, then
        // x_n(zm) = (C_row_n(a_j) · x_core + B2_n(a_j)) / zm!
        let core_n = order;
        for (m, &zm) in z_pts.iter().enumerate() {
            let mut zia = CMatrix::zeros(core_n, core_n);
            for r in 0..core_n {
                for col in 0..core_n {
                    zia[(r, col)] = C64::from_real(-a_open[(r, col)]);
                }
                zia[(r, r)] += zm;
            }
            let bc: Vec<C64> = (0..core_n).map(|r| C64::from_real(basis_b2[0][r])).collect();
            let x_core = zia.solve_vec(&bc).unwrap_or_else(|| zia.lstsq_vec(&bc));
            for j in 0..order {
                let mut y_pre = C64::from_real(basis_b2[j][core_n]);
                for col in 0..core_n {
                    y_pre += x_core[col] * basis_a[j][(core_n, col)];
                }
                let val = y_pre / zm;
                t_mat[(2 * m, j)] = val.re;
                t_mat[(2 * m + 1, j)] = val.im;
            }
        }
    }

    for (m, &zm) in z_pts.iter().enumerate() {
        let l1 = C64::ONE - C64::ONE / effective_ntf.eval_at(zm);
        rhs[2 * m] = l1.re;
        rhs[2 * m + 1] = l1.im;
    }
    let (a, rank_a, rel_res_a) = solve_equilibrated_lstsq(&t_mat, &rhs);
    if rank_a < order || !rel_res_a.is_finite() || rel_res_a > 1e-5 {
        return Err(format!(
            "realizeNTF({}): loop-filter fit ill-conditioned in IEEE-754 f64 at order {} (rank {}/{}, relative residual {:.3e}; monolithic single-loop DT state-space conditioning envelope is typically order <= 12..14)",
            form.as_str(),
            order,
            rank_a,
            order,
            rel_res_a
        ));
    }

    // 2. Solve for `b[0..=order]` from L0(z) = STF(z) / NTF(z)
    // Note: CRFFD has structural 1-sample output delay (`D1 = 0`), so default allpass unity STF is `z^{-1}`!
    let default_crffd_stf = Zpk::discrete(Vec::new(), vec![C64::ZERO], 1.0);
    let stf_target: Option<&Zpk> = match (stf, form) {
        (Some(s), _) => Some(s),
        (None, Topology::CRFFD) => Some(&default_crffd_stf),
        (None, _) => None,
    };

    let b = if let Some(stf_zpk) = stf_target {
        let abcd_a = try_stuff_abcd(&a, &g, &zero_b, &c, form)?;
        let (a_b, _, c_b_mat, _) = try_partition_abcd(&abcd_a, 2)?;
        let c_b_row = c_b_mat.row(0).to_vec();
        let mut basis_b1: Vec<Vec<f64>> = Vec::with_capacity(order + 1);
        let mut basis_d1: Vec<f64> = Vec::with_capacity(order + 1);
        for j in 0..=order {
            let mut e_j = vec![0.0; order + 1];
            e_j[j] = 1.0;
            let abcd_j = try_stuff_abcd(&a, &g, &e_j, &c, form)?;
            let (_, bj, _, dj) = try_partition_abcd(&abcd_j, 2)?;
            basis_b1.push(bj.col(0));
            basis_d1.push(dj[(0, 0)]);
        }

        let mut s_mat = Matrix::zeros(2 * n_pts, order + 1);
        let mut rhs_b = vec![0.0; 2 * n_pts];
        for (m, &zm) in z_pts.iter().enumerate() {
            let mut zia_t = CMatrix::zeros(n_st, n_st);
            for r in 0..n_st {
                for col in 0..n_st {
                    zia_t[(r, col)] = C64::from_real(-a_b[(col, r)]);
                }
                zia_t[(r, r)] += zm;
            }
            let cc: Vec<C64> = c_b_row.iter().map(|&v| C64::from_real(v)).collect();
            let w = zia_t.solve_vec(&cc).unwrap_or_else(|| zia_t.lstsq_vec(&cc));
            for j in 0..=order {
                let mut val = C64::from_real(basis_d1[j]);
                for r in 0..n_st {
                    val += w[r] * basis_b1[j][r];
                }
                s_mat[(2 * m, j)] = val.re;
                s_mat[(2 * m + 1, j)] = val.im;
            }
        }
        for (m, &zm) in z_pts.iter().enumerate() {
            let l0 = stf_zpk.eval_at(zm) / effective_ntf.eval_at(zm);
            rhs_b[2 * m] = l0.re;
            rhs_b[2 * m + 1] = l0.im;
        }
        let (bv, _, rel_res_b) = solve_equilibrated_lstsq(&s_mat, &rhs_b);
        if !rel_res_b.is_finite() || rel_res_b > 1e-4 {
            return Err(format!(
                "realizeNTF({}): STF realization failed (relative residual {:.3e})",
                form.as_str(),
                rel_res_b
            ));
        }
        bv
    } else {
        match form {
            Topology::CRFB | Topology::CRFBD | Topology::CIFB => {
                let mut bv = a.clone();
                bv.push(1.0);
                bv
            }
            Topology::CRFF | Topology::CIFF | Topology::Stratos => {
                let mut bv = vec![0.0; order + 1];
                bv[0] = c[0];
                bv[order] = 1.0;
                bv
            }
            Topology::PFF => {
                let mut bv = vec![0.0; order + 1];
                bv[0] = c[0];
                bv[pff_n1] = c[pff_n1];
                bv[order] = 1.0;
                bv
            }
            Topology::CRFFD => unreachable!(),
        }
    };

    // 3. Independent end-to-end verification DIRECTLY from realized `abcd_final` on a separate,
    // band-aware frequency set (distinct from `z_pts`, avoiding intermediate QR-root-finding noise
    // on clustered high-order closed-loop poles and checking both NTF and STF, resolving R3-09!).
    let abcd_final = try_stuff_abcd(&a, &g, &b, &c, form)?;
    let (a_mat, b_mat, c_mat, d_mat) = try_partition_abcd(&abcd_final, 2)?;
    let n_cl = a_mat.rows;
    let b1_cl = b_mat.col(0);
    let b2_cl = b_mat.col(1);
    let c_cl = c_mat.row(0).to_vec();
    let d1_cl = d_mat[(0, 0)];
    let mut a_cl = a_mat.clone();
    for r in 0..n_cl {
        for col in 0..n_cl {
            a_cl[(r, col)] += b2_cl[r] * c_cl[col];
        }
    }

    let eval_direct = |z: C64| -> Option<(C64, C64)> {
        let mut zia_t = CMatrix::zeros(n_cl, n_cl);
        for r in 0..n_cl {
            for col in 0..n_cl {
                zia_t[(r, col)] = C64::from_real(-a_cl[(col, r)]);
            }
            zia_t[(r, r)] += z;
        }
        let cc: Vec<C64> = c_cl.iter().map(|&v| C64::from_real(v)).collect();
        let w = zia_t.solve_vec(&cc)?;
        let mut ntf_v = C64::ONE;
        let mut stf_v = C64::from_real(d1_cl);
        for r in 0..n_cl {
            ntf_v += w[r] * b2_cl[r];
            stf_v += w[r] * (b1_cl[r] + b2_cl[r] * d1_cl);
        }
        if ntf_v.is_finite() && stf_v.is_finite() {
            Some((ntf_v, stf_v))
        } else {
            None
        }
    };

    // Build separate validation points: band-aware angles around NTF zeros + dense full-band grid
    let mut val_pts: Vec<C64> = Vec::with_capacity(96);
    for &zr in &effective_ntf.zeros {
        let th = zr.arg().abs();
        for &off in &[-0.015_f64, -0.003, 0.003, 0.015] {
            let cand_th = (th + off).clamp(1e-4, PI - 1e-4);
            val_pts.push(C64::cis(cand_th));
        }
    }
    for k in 1..=64 {
        let th = PI * (k as f64 - 0.37) / 64.0;
        val_pts.push(C64::cis(th));
    }

    let expected_stf = match (stf, form) {
        (Some(s), _) => s.clone(),
        (None, Topology::CRFFD) => Zpk::discrete(Vec::new(), vec![C64::ZERO], 1.0),
        (None, _) => Zpk::discrete(Vec::new(), Vec::new(), 1.0),
    };

    let mut max_err = 0.0_f64;
    let mut max_eff_err = 0.0_f64;
    let mut max_stf_err = 0.0_f64;
    for zm in val_pts {
        let near_pole = ntf
            .poles
            .iter()
            .chain(expected_stf.poles.iter())
            .any(|&p| (zm - p).abs() < 1e-4);
        if near_pole {
            continue;
        }
        let Some((h_ach, s_ach)) = eval_direct(zm) else {
            return Err(format!(
                "realizeNTF({}): direct state-space evaluation singular or non-finite at {}",
                form.as_str(),
                zm
            ));
        };
        let h_req = ntf.eval_at(zm);
        let h_eff = effective_ntf.eval_at(zm);
        let s_req = expected_stf.eval_at(zm);
        max_err = max_err.max((h_ach - h_req).abs());
        max_eff_err = max_eff_err.max((h_ach - h_eff).abs());
        if s_req.is_finite() {
            max_stf_err = max_stf_err.max((s_ach - s_req).abs() / (1.0 + s_req.abs()));
        }
    }

    if max_eff_err > 1e-4 {
        return Err(format!(
            "realizeNTF({}): independent direct-ABCD NTF verification failed (max error {:.3e})",
            form.as_str(),
            max_eff_err
        ));
    }
    if max_stf_err > 1e-4 {
        return Err(format!(
            "realizeNTF({}): independent direct-ABCD STF verification failed (max relative error {:.3e})",
            form.as_str(),
            max_stf_err
        ));
    }
    if !zeros_shifted && max_err > 1e-4 {
        return Err(format!(
            "realizeNTF({}): topology cannot realize requested NTF within tolerance (max error {:.3e})",
            form.as_str(),
            max_err
        ));
    }

    let max_a = a.iter().fold(0.0_f64, |acc, v| acc.max(v.abs()));
    let min_a = a
        .iter()
        .map(|v| v.abs())
        .filter(|&v| v > 1e-30)
        .fold(f64::INFINITY, f64::min);
    let coeff_spread = if min_a.is_finite() && min_a > 0.0 {
        Some(max_a / min_a)
    } else {
        None
    };

    let effective_accuracy_tier = if max_eff_err <= 1e-7 {
        Some("tight_1e7")
    } else {
        Some("standard_1e4")
    };
    let accuracy_tier = if max_err <= 1e-7 {
        Some("tight_1e7")
    } else if max_err <= 1e-4 {
        Some("standard_1e4")
    } else {
        // Reachable only when `zeros_shifted == true` (`CIFB`/`CIFF` intentional `Re(z) = 1` shift; R5-02)
        Some("topology_shifted")
    };

    let (achieved_ntf, _) = try_calculate_tf(&abcd_final, 1.0)?;

    Ok(ModulatorCoeffs {
        a,
        g,
        b,
        c,
        form,
        fit_residual: Some(rel_res_a),
        ntf_max_err: Some(max_err),
        effective_ntf_max_err: Some(max_eff_err),
        zeros_shifted,
        achieved_ntf: Some(achieved_ntf),
        coeff_spread,
        accuracy_tier,
        effective_accuracy_tier,
        warnings,
    })
}

/// Fallible MATLAB `calculateTF(ABCD, k=1.0)`:
/// Calculates the exact Noise Transfer Function `NTF` and Signal Transfer Function `STF`
/// of a discrete-time modulator described by state-space `ABCD` and quantizer gain `k`.
pub fn try_calculate_tf(abcd: &Matrix, k: f64) -> Result<(Zpk, Zpk), String> {
    if !k.is_finite() {
        return Err("calculateTF: quantizer gain k must be finite".to_string());
    }
    let (a, b, c, d) = try_partition_abcd(abcd, 2)?;
    let n = a.rows;
    if n == 0 {
        return Err("calculateTF: ABCD state dimension must be >= 1".to_string());
    }
    if c.rows != 1 || d.rows != 1 || d.cols != 2 {
        return Err(format!(
            "calculateTF: expected single-quantizer (n+1)x(n+2) ABCD, got {}x{}",
            abcd.rows, abcd.cols
        ));
    }
    let b1 = b.col(0);
    let b2 = b.col(1);
    let c_row = c.row(0);
    let d1 = d[(0, 0)];
    let d2 = d[(0, 1)];

    let denom = 1.0 - k * d2;
    if denom.abs() < 1e-14 {
        return Err("calculateTF: singular algebraic loop (1 - k * D2 == 0)".to_string());
    }
    let alpha = 1.0 / denom;

    let mut acl = a.clone();
    for i in 0..n {
        for j in 0..n {
            acl[(i, j)] += alpha * k * b2[i] * c_row[j];
        }
    }

    let ntf = if d2.abs() < 1e-14 {
        let zeros = cplxpair(&a.try_eigvals()?, 1e-9);
        let poles = cplxpair(&acl.try_eigvals()?, 1e-9);
        cancel_pz(&Zpk::discrete(zeros, poles, 1.0), 1e-6)
    } else {
        let b_ntf: Vec<f64> = b2.iter().map(|&v| alpha * v).collect();
        let c_ntf: Vec<f64> = c_row.iter().map(|&v| alpha * k * v).collect();
        let tf = ss_to_tf_siso(&acl, &b_ntf, &c_ntf, alpha);
        cancel_pz(&tf.to_zpk(), 1e-6)
    };

    let mut b_stf = vec![0.0; n];
    for i in 0..n {
        b_stf[i] = b1[i] + alpha * k * b2[i] * d1;
    }
    let c_stf: Vec<f64> = c_row.iter().map(|&v| alpha * k * v).collect();
    let d_stf = alpha * k * d1;
    let stf_tf = ss_to_tf_siso(&acl, &b_stf, &c_stf, d_stf);
    let stf = cancel_pz(&stf_tf.to_zpk(), 1e-6);

    Ok((ntf, stf))
}

/// Convenience wrapper for `try_calculate_tf`.
pub fn calculate_tf(abcd: &Matrix, k: f64) -> (Zpk, Zpk) {
    try_calculate_tf(abcd, k).expect("calculateTF failed")
}

/// Quadrature (complex) transfer functions returned by `calculateQTF`.
#[derive(Clone, Debug)]
pub struct QuadratureTfs {
    pub ntf: Zpk,
    pub stf: Zpk,
    pub intf: Zpk,
    pub istf: Zpk,
}

/// Fallible MATLAB `calculateQTF(ABCD, k=1.0)` for a complex (matched) quadrature `ABCD` matrix.
/// Preserves complex transfer gains `Zpk.k: C64`.
pub fn try_calculate_qtf_complex(abcd: &CMatrix, k: f64) -> Result<QuadratureTfs, String> {
    if !k.is_finite() {
        return Err("calculateQTF: quantizer gain k must be finite".to_string());
    }
    let (a, b, c, d) = try_partition_abcd_complex(abcd, 2)?;
    let n = a.rows;
    if n == 0 || c.rows != 1 {
        return Err(format!(
            "calculateQTF(complex): expected (n+1)x(n+2) with n>=1, got {}x{}",
            abcd.rows, abcd.cols
        ));
    }
    let b1: Vec<C64> = (0..n).map(|i| b[(i, 0)]).collect();
    let b2: Vec<C64> = (0..n).map(|i| b[(i, 1)]).collect();
    let c_row: Vec<C64> = (0..n).map(|j| c[(0, j)]).collect();
    let d1 = d[(0, 0)];
    let d2 = d[(0, 1)];

    let denom = C64::ONE - d2 * k;
    if denom.abs() < 1e-14 {
        return Err("calculateQTF: singular algebraic loop (1 - k * D2 == 0)".to_string());
    }
    let alpha = C64::ONE / denom;
    let mut acl = a.clone();
    for i in 0..n {
        for j in 0..n {
            acl[(i, j)] += alpha * k * b2[i] * c_row[j];
        }
    }

    let ntf = if d2.abs() < 1e-14 {
        let zeros = a.try_eigvals()?;
        let poles = acl.try_eigvals()?;
        cancel_pz(&Zpk::discrete(zeros, poles, 1.0), 1e-6)
    } else {
        let b_ntf: Vec<C64> = b2.iter().map(|&v| alpha * v).collect();
        let c_ntf: Vec<C64> = c_row.iter().map(|&v| alpha * k * v).collect();
        cancel_pz(&ss_to_tf_siso_complex(&acl, &b_ntf, &c_ntf, alpha).to_zpk(), 1e-6)
    };

    let b_stf: Vec<C64> = (0..n)
        .map(|i| b1[i] + alpha * k * b2[i] * d1)
        .collect();
    let c_stf: Vec<C64> = c_row.iter().map(|&v| alpha * k * v).collect();
    let d_stf = alpha * k * d1;
    let stf = cancel_pz(&ss_to_tf_siso_complex(&acl, &b_stf, &c_stf, d_stf).to_zpk(), 1e-6);

    let zero_tf = Zpk::discrete(Vec::new(), Vec::new(), 0.0);
    Ok(QuadratureTfs {
        ntf,
        stf,
        intf: zero_tf.clone(),
        istf: zero_tf,
    })
}

pub fn calculate_qtf_complex(abcd: &CMatrix, k: f64) -> QuadratureTfs {
    try_calculate_qtf_complex(abcd, k).expect("calculateQTF(complex) failed")
}

/// Fallible MATLAB `calculateQTF(ABCD, k=[kr, ki])` for a real `(2n+2) x (2n+4)` quadrature
/// modulator (supporting I/Q mismatch and preserving full complex gains in `NTF`, `STF`, `INTF`, `ISTF`).
pub fn try_calculate_qtf_real(abcd: &Matrix, kr: f64, ki: f64) -> Result<QuadratureTfs, String> {
    if !kr.is_finite() || !ki.is_finite() {
        return Err("calculateQTF(real): kr and ki must be finite".to_string());
    }
    let (a, b, c, d) = try_partition_abcd(abcd, 4)?;
    let n = a.rows;
    if n == 0 || c.rows != 2 || d.rows != 2 || d.cols != 4 {
        return Err(format!(
            "calculateQTF(real): expected (2n+2)x(2n+4) matrix with n>=1, got {}x{}",
            abcd.rows, abcd.cols
        ));
    }
    if d[(0, 2)].abs() > 1e-12
        || d[(0, 3)].abs() > 1e-12
        || d[(1, 2)].abs() > 1e-12
        || d[(1, 3)].abs() > 1e-12
    {
        return Err("calculateQTF(real): nonzero quantizer direct feedthrough D2 is unsupported".to_string());
    }

    let mut acl = a.clone();
    for i in 0..n {
        for j in 0..n {
            acl[(i, j)] += b[(i, 2)] * kr * c[(0, j)] + b[(i, 3)] * ki * c[(1, j)];
        }
    }

    let acl_c = acl.to_complex();
    let c_comb_pos: Vec<C64> = (0..n)
        .map(|j| C64::new(kr * c[(0, j)], ki * c[(1, j)]))
        .collect();

    let mut bu_dir = vec![C64::ZERO; n];
    let mut bu_img = vec![C64::ZERO; n];
    for i in 0..n {
        let br = b[(i, 0)] + b[(i, 2)] * kr * d[(0, 0)] + b[(i, 3)] * ki * d[(1, 0)];
        let bi = b[(i, 1)] + b[(i, 2)] * kr * d[(0, 1)] + b[(i, 3)] * ki * d[(1, 1)];
        bu_dir[i] = C64::new(0.5 * br, -0.5 * bi);
        bu_img[i] = C64::new(0.5 * br, 0.5 * bi);
    }
    let du_dir = C64::new(
        0.5 * (kr * d[(0, 0)] + ki * d[(1, 1)]),
        0.5 * (ki * d[(1, 0)] - kr * d[(0, 1)]),
    );
    let du_img = C64::new(
        0.5 * (kr * d[(0, 0)] - ki * d[(1, 1)]),
        0.5 * (ki * d[(1, 0)] + kr * d[(0, 1)]),
    );

    let mut be_dir = vec![C64::ZERO; n];
    let mut be_img = vec![C64::ZERO; n];
    for i in 0..n {
        let br = b[(i, 2)];
        let bi = b[(i, 3)];
        be_dir[i] = C64::new(0.5 * br, -0.5 * bi);
        be_img[i] = C64::new(0.5 * br, 0.5 * bi);
    }

    let ntf = cancel_pz(
        &ss_to_tf_siso_complex(&acl_c, &be_dir, &c_comb_pos, C64::ONE).to_zpk(),
        1e-6,
    );
    let intf = cancel_pz(
        &ss_to_tf_siso_complex(&acl_c, &be_img, &c_comb_pos, C64::ZERO).to_zpk(),
        1e-6,
    );
    let stf = cancel_pz(
        &ss_to_tf_siso_complex(&acl_c, &bu_dir, &c_comb_pos, du_dir).to_zpk(),
        1e-6,
    );
    let istf = cancel_pz(
        &ss_to_tf_siso_complex(&acl_c, &bu_img, &c_comb_pos, du_img).to_zpk(),
        1e-6,
    );

    Ok(QuadratureTfs {
        ntf,
        stf,
        intf,
        istf,
    })
}

pub fn calculate_qtf_real(abcd: &Matrix, kr: f64, ki: f64) -> QuadratureTfs {
    try_calculate_qtf_real(abcd, kr, ki).expect("calculateQTF(real) failed")
}

/// MATLAB `mapQtoR(ABCDq)`:
/// Converts a complex `(n + 1) x (n + 2)` quadrature state-space matrix into its equivalent
/// real `(2n + 2) x (2n + 4)` matrix where each complex entry `x + j*y` expands to `[[x, -y], [y, x]]`.
pub fn map_q_to_r(abcd_q: &CMatrix) -> Matrix {
    let mut out = Matrix::zeros(2 * abcd_q.rows, 2 * abcd_q.cols);
    for r in 0..abcd_q.rows {
        for c in 0..abcd_q.cols {
            let z = abcd_q[(r, c)];
            out[(2 * r, 2 * c)] = z.re;
            out[(2 * r, 2 * c + 1)] = -z.im;
            out[(2 * r + 1, 2 * c)] = z.im;
            out[(2 * r + 1, 2 * c + 1)] = z.re;
        }
    }
    out
}

/// Quadrature realization coefficients returned by `realizeQNTF`.
#[derive(Clone, Debug)]
pub struct QuadratureRealization {
    pub abcd_q: CMatrix,
    pub abcd_r: Matrix,
    pub a: Vec<C64>,
    pub g: Vec<C64>,
    pub b: Vec<C64>,
    pub c: Vec<C64>,
    pub form: String,
    pub ntf_max_err: f64,
}

/// MATLAB `realizeQNTF(ntf, form='FB')`:
/// Realizes a complex/quadrature NTF into a complex `(n+1) x (n+2)` state-space matrix `ABCDq`
/// (and its real equivalent `mapQtoR(ABCDq)`), supporting `'FB'`, `'FF'`, `'FBD'`, and `'FFD'`.
pub fn realize_qntf(ntf: &Zpk, form: &str) -> Result<QuadratureRealization, String> {
    let order = ntf.order();
    if order == 0 {
        return Err("realizeQNTF: order must be >= 1".to_string());
    }
    if ntf.zeros.len() != order {
        return Err(format!(
            "realizeQNTF: NTF must have equal number of zeros ({}) and poles ({})",
            ntf.zeros.len(),
            order
        ));
    }
    if !ntf.k.is_finite() || (ntf.k - C64::ONE).abs() > 1e-6 {
        return Err(format!(
            "realizeQNTF: monic NTF gain k = 1 required, got {}",
            ntf.k
        ));
    }
    if !ntf.zeros.iter().all(|z| z.is_finite()) || !ntf.poles.iter().all(|p| p.is_finite()) {
        return Err("realizeQNTF: NTF contains non-finite zeros or poles".to_string());
    }
    let form_up = form.trim().to_ascii_uppercase();
    let is_ff = match form_up.as_str() {
        "FB" | "FBD" => false,
        "FF" | "FFD" => true,
        _ => {
            return Err(format!(
                "realizeQNTF: unsupported form '{}'; expected FB, FF, FBD, or FFD",
                form
            ));
        }
    };

    let mut a_mat = CMatrix::zeros(order, order);
    let mut g = Vec::with_capacity(order);
    let c = vec![C64::ONE; order];
    for i in 0..order {
        let zi = ntf.zeros[i];
        a_mat[(i, i)] = zi;
        g.push(C64::ONE - zi);
        if i > 0 {
            a_mat[(i, i - 1)] = C64::ONE;
        }
    }

    let mut avoid = ntf.zeros.clone();
    avoid.extend_from_slice(&ntf.poles);
    let n_pts = (3 * order).max(16);
    let mut z_pts = Vec::with_capacity(n_pts);
    let mut angle = -PI + 0.137;
    let step = 2.0 * PI / (n_pts as f64 + 1.0);
    for tries in 0..(n_pts * 25) {
        if z_pts.len() >= n_pts {
            break;
        }
        let z = C64::cis(angle);
        let min_d = avoid
            .iter()
            .map(|&a| (z - a).abs())
            .fold(f64::INFINITY, f64::min);
        if min_d > 1e-2 {
            z_pts.push(z);
        }
        angle += step * 0.73;
        if angle > PI - 0.05 {
            angle = -PI + 0.07 + 0.011 * (tries as f64);
        }
    }
    while z_pts.len() < n_pts {
        let theta = -PI + 2.0 * PI * (z_pts.len() as f64) / (n_pts as f64 + 1.0) + 0.29;
        z_pts.push(C64::from_polar(1.25, theta));
    }

    let mut t_mat = CMatrix::zeros(n_pts, order);
    let mut rhs = vec![C64::ZERO; n_pts];
    for (m, &zm) in z_pts.iter().enumerate() {
        rhs[m] = C64::ONE - C64::ONE / ntf.eval_at(zm);
        let mut zia = CMatrix::zeros(order, order);
        for r in 0..order {
            for col in 0..order {
                zia[(r, col)] = -a_mat[(r, col)];
            }
            zia[(r, r)] += zm;
        }
        if !is_ff {
            for j in 0..order {
                let mut ej = vec![C64::ZERO; order];
                ej[j] = -C64::ONE;
                let x = zia.solve_vec(&ej).unwrap_or_else(|| zia.lstsq_vec(&ej));
                t_mat[(m, j)] = x[order - 1];
            }
        } else {
            let mut e0 = vec![C64::ZERO; order];
            e0[0] = -C64::ONE;
            let x = zia.solve_vec(&e0).unwrap_or_else(|| zia.lstsq_vec(&e0));
            for j in 0..order {
                t_mat[(m, j)] = x[j];
            }
        }
    }

    let a_coeffs = t_mat.lstsq_vec(&rhs);
    if !a_coeffs.iter().all(|v| v.is_finite()) {
        return Err("realizeQNTF: least-squares solve produced non-finite coefficients".to_string());
    }

    let mut abcd_q = CMatrix::zeros(order + 1, order + 2);
    abcd_q.set_submatrix(0, 0, &a_mat);

    let mut b_coeffs = vec![C64::ZERO; order + 1];
    if !is_ff {
        for i in 0..order {
            abcd_q[(i, order + 1)] = -a_coeffs[i];
            abcd_q[(i, order)] = a_coeffs[i];
            b_coeffs[i] = a_coeffs[i];
        }
        abcd_q[(order, order - 1)] = C64::ONE;
        abcd_q[(order, order)] = C64::ONE;
        b_coeffs[order] = C64::ONE;
    } else {
        abcd_q[(0, order + 1)] = -C64::ONE;
        abcd_q[(0, order)] = C64::ONE;
        b_coeffs[0] = C64::ONE;
        for i in 0..order {
            abcd_q[(order, i)] = a_coeffs[i];
        }
        abcd_q[(order, order)] = C64::ONE;
        b_coeffs[order] = C64::ONE;
    }

    // Independent verification via calculateQTF
    let qtf = try_calculate_qtf_complex(&abcd_q, 1.0)?;
    let mut ntf_max_err = 0.0_f64;
    for &zm in &z_pts {
        let err = (qtf.ntf.eval_at(zm) - ntf.eval_at(zm)).abs();
        if !err.is_finite() {
            return Err("realizeQNTF: achieved QNTF evaluation non-finite".to_string());
        }
        ntf_max_err = ntf_max_err.max(err);
    }
    if ntf_max_err > 1e-4 {
        return Err(format!(
            "realizeQNTF: independent QTF verification failed (max error {:.3e})",
            ntf_max_err
        ));
    }

    let abcd_r = map_q_to_r(&abcd_q);
    Ok(QuadratureRealization {
        abcd_q,
        abcd_r,
        a: a_coeffs,
        g,
        b: b_coeffs,
        c,
        form: form_up,
        ntf_max_err,
    })
}

/// Output of `scaleABCD`.
#[derive(Clone, Debug)]
pub struct ScaleResult {
    pub abcd_scaled: Matrix,
    pub umax: f64,
    pub s_diag: Vec<f64>,
    pub xmax_before: Vec<f64>,
    /// Directly measured state maxima from re-simulating `abcd_scaled` across all verification trials.
    pub xmax_after: Vec<f64>,
    /// Number of full-length verification trials completed cleanly (`== trial_amplitudes.len()`).
    pub valid_trials: usize,
    /// Full-length trial amplitudes accepted and verified against `xlim` and `ymax`.
    pub trial_amplitudes: Vec<f64>,
    /// Amplitudes rejected during automatic `umax` determination (`(amplitude, reason)`).
    pub rejected_amplitudes: Vec<(f64, String)>,
}

/// MATLAB `scaleABCD(ABCD, nlev=2, f=0, xlim=1, ymax=nlev+5, umax=None, N_sim=100000)`:
/// Scales the state variables of `ABCD` via a diagonal similarity transform `S = diag(s)`
/// so that each internal state stays bounded by `xlim[i]` for inputs up to `umax`,
/// leaving NTF and STF invariant.
///
/// Validates all limits (`xlim > 0`, `ymax > 0`, finite), fails if `umax` is unstable or
/// zero trials succeed, uses statistics-only simulation (`record_states = false`), and
/// re-simulates `abcd_scaled` to report directly measured `xmax_after`.
pub fn scale_abcd(
    abcd: &Matrix,
    nlev: usize,
    f: f64,
    xlim: &[f64],
    ymax: Option<f64>,
    umax_in: Option<f64>,
    n_sim: usize,
) -> Result<ScaleResult, String> {
    if !(2..=65_536).contains(&nlev) {
        return Err(format!("scaleABCD: nlev must be in 2..=65536, got {}", nlev));
    }
    if !f.is_finite() || f < 0.0 || f >= 0.5 {
        return Err(format!("scaleABCD: f must be in [0, 0.5), got {}", f));
    }
    if n_sim < 64 {
        return Err(format!("scaleABCD: N_sim must be >= 64, got {}", n_sim));
    }
    let (a, b, c, d) = try_partition_abcd(abcd, 2)?;
    let order = a.rows;
    if order == 0 || c.rows != 1 || d.rows != 1 || d.cols != 2 {
        return Err(format!(
            "scaleABCD: expected single-quantizer (n+1)x(n+2) ABCD with n>=1, got {}x{}",
            abcd.rows, abcd.cols
        ));
    }
    let ymax_lim = ymax.unwrap_or((nlev as f64) + 5.0);
    if !ymax_lim.is_finite() || ymax_lim <= 0.0 {
        return Err(format!("scaleABCD: ymax must be finite and > 0, got {}", ymax_lim));
    }

    let xlim_vec: Vec<f64> = if xlim.is_empty() {
        vec![1.0; order]
    } else if xlim.len() == 1 {
        vec![xlim[0]; order]
    } else if xlim.len() == order {
        xlim.to_vec()
    } else {
        return Err(format!(
            "scaleABCD: xlim length {} must be 1 or order {}",
            xlim.len(),
            order
        ));
    };
    if xlim_vec.iter().any(|&v| !v.is_finite() || v <= 0.0) {
        return Err(format!(
            "scaleABCD: every xlim entry must be finite and strictly positive (> 0), got {:?}",
            xlim_vec
        ));
    }
    if let Some(u_given) = umax_in {
        if !u_given.is_finite() || u_given <= 0.0 {
            return Err(format!(
                "scaleABCD: supplied umax must be finite and > 0, got {}",
                u_given
            ));
        }
    }

    let fs_amp = (nlev - 1) as f64;
    let n_full = n_sim.max(1024);
    let n_search = n_sim.min(16384).max(2048);
    let fractions = [0.25_f64, 0.5, 0.75, 0.9, 0.95, 1.0];

    // Reusable stimulus builder and stats-only evaluator (zero state-history allocation!)
    let eval_amp = |mat: &Matrix, amp: f64, n_pts: usize| -> Result<(bool, Vec<f64>, String), String> {
        let mut u = Vec::with_capacity(n_pts);
        let w = if f == 0.0 {
            2.0 * PI * 3.0 / (n_pts as f64)
        } else {
            2.0 * PI * f
        };
        for t in 0..n_pts {
            u.push(amp * (w * (t as f64)).sin());
        }
        let sim = try_simulate_dsm_abcd_opts(&u, mat, nlev, None, false)?;
        let max_y = sim
            .y
            .iter()
            .map(|v| v.abs())
            .fold(0.0_f64, |acc, v| if v.is_nan() { f64::INFINITY } else { acc.max(v) });
        if !max_y.is_finite() || max_y > ymax_lim {
            return Ok((false, sim.xmax, format!("max|y|={:.4e} > ymax={}", max_y, ymax_lim)));
        }
        if let Some((idx, &bad_x)) = sim.xmax.iter().enumerate().find(|&(_, &v)| !v.is_finite() || v >= 1e6) {
            return Ok((false, sim.xmax, format!("state[{}] xmax={:.4e} >= 1e6", idx, bad_x)));
        }
        Ok((true, sim.xmax, String::new()))
    };

    let mut rejected_amplitudes: Vec<(f64, String)> = Vec::new();

    // 1. Initial umax proposal (supplied or coarse+binary search)
    let mut umax = if let Some(u_given) = umax_in {
        let (ok, _, reason) = eval_amp(abcd, u_given, n_full)?;
        if !ok {
            return Err(format!(
                "scaleABCD: modulator unstable at supplied umax={} ({})",
                u_given, reason
            ));
        }
        u_given
    } else {
        let mut last_stable = 0.0;
        let mut first_unstable = fs_amp;
        let mut found_unstable = false;
        for step in 1..=20 {
            let amp = fs_amp * (step as f64) / 20.0;
            let (ok, _, reason) = eval_amp(abcd, amp, n_search)?;
            if ok {
                last_stable = amp;
            } else {
                rejected_amplitudes.push((amp, reason));
                first_unstable = amp;
                found_unstable = true;
                break;
            }
        }
        if found_unstable {
            let mut lo = last_stable;
            let mut hi = first_unstable;
            for _ in 0..10 {
                let mid = 0.5 * (lo + hi);
                let (ok, _, reason) = eval_amp(abcd, mid, n_search)?;
                if ok {
                    lo = mid;
                } else {
                    rejected_amplitudes.push((mid, reason));
                    hi = mid;
                }
            }
            lo
        } else {
            fs_amp
        }
    };

    if umax <= 0.0 {
        return Err("scaleABCD: modulator appears unstable even at small inputs".to_string());
    }

    // 2. Full-length N_sim sweep across ALL trial fractions:
    //    If ANY full-length trial fails during automatic scaling, reduce umax and re-run from scratch
    //    until EVERY trial in `fractions` passes cleanly!
    let mut xmax_total = vec![0.0_f64; order];
    let mut trial_amplitudes = Vec::with_capacity(fractions.len());
    let mut backoff_round = 0usize;
    loop {
        xmax_total.fill(0.0);
        trial_amplitudes.clear();
        let mut failed_at: Option<(f64, String)> = None;
        for &frac in &fractions {
            let amp = umax * frac;
            let (ok, xm, reason) = eval_amp(abcd, amp, n_full)?;
            if ok {
                trial_amplitudes.push(amp);
                for i in 0..order {
                    xmax_total[i] = xmax_total[i].max(xm[i]);
                }
            } else {
                failed_at = Some((amp, reason));
                break;
            }
        }
        if let Some((bad_amp, reason)) = failed_at {
            if umax_in.is_some() {
                return Err(format!(
                    "scaleABCD: modulator unstable during full-length trial at amp={:.6} ({})",
                    bad_amp, reason
                ));
            }
            rejected_amplitudes.push((bad_amp, reason));
            // Backoff umax strictly below the failing amplitude (using last accepted trial if available)
            let prev_ok = trial_amplitudes.last().copied().unwrap_or(0.5 * bad_amp);
            umax = (0.95 * prev_ok).min(0.85 * bad_amp);
            backoff_round += 1;
            if backoff_round > 24 || umax < 1e-6 * fs_amp {
                return Err(format!(
                    "scaleABCD: failed to find stable umax across full N_sim={} horizon",
                    n_full
                ));
            }
        } else {
            break;
        }
    }

    let valid_trials = trial_amplitudes.len();

    // 3. Diagonal scaling matrix S = diag(xlim / xmax), with up to 2 exact verification-refinement passes
    let mut s_diag = vec![1.0; order];
    for i in 0..order {
        if xmax_total[i] > 0.0 {
            s_diag[i] = xlim_vec[i] / xmax_total[i];
        }
    }
    if s_diag.iter().any(|&v| !v.is_finite() || v <= 0.0) {
        return Err("scaleABCD: computed non-finite or non-positive scaling factors".to_string());
    }

    let build_scaled = |sd: &[f64]| -> Result<Matrix, String> {
        let mut a_s = a.clone();
        let mut b_s = b.clone();
        let mut c_s = c.clone();
        for i in 0..order {
            for j in 0..order {
                a_s[(i, j)] = a[(i, j)] * sd[i] / sd[j];
            }
            for j in 0..b.cols {
                b_s[(i, j)] = b[(i, j)] * sd[i];
            }
        }
        for i in 0..c.rows {
            for j in 0..order {
                c_s[(i, j)] = c[(i, j)] / sd[j];
            }
        }
        let mat = assemble_abcd(&a_s, &b_s, &c_s, &d);
        if !mat.is_finite() {
            return Err("scaleABCD: scaled ABCD contains non-finite entries".to_string());
        }
        Ok(mat)
    };

    let mut abcd_scaled = build_scaled(&s_diag)?;
    let mut xmax_after = vec![0.0_f64; order];

    for refine in 0..=1 {
        xmax_after.fill(0.0);
        for &amp in &trial_amplitudes {
            let (ok, xm, reason) = eval_amp(&abcd_scaled, amp, n_full)?;
            if !ok {
                return Err(format!(
                    "scaleABCD: scaled verification trial failed at amp={:.6} ({})",
                    amp, reason
                ));
            }
            for i in 0..order {
                xmax_after[i] = xmax_after[i].max(xm[i]);
            }
        }
        let mut exceeded = false;
        for i in 0..order {
            if xmax_after[i] > xlim_vec[i] * (1.0 + 1e-7) {
                exceeded = true;
                if refine == 0 {
                    // Tighten s_diag slightly if floating-point threshold switching shifted trajectory
                    s_diag[i] *= 0.999999 * (xlim_vec[i] / xmax_after[i]);
                }
            }
        }
        if !exceeded {
            break;
        }
        if refine == 0 {
            abcd_scaled = build_scaled(&s_diag)?;
        } else {
            return Err(format!(
                "scaleABCD: verification xmax_after {:?} exceeded requested xlim {:?}",
                xmax_after, xlim_vec
            ));
        }
    }

    Ok(ScaleResult {
        abcd_scaled,
        umax,
        s_diag,
        xmax_before: xmax_total,
        xmax_after,
        valid_trials,
        trial_amplitudes,
        rejected_amplitudes,
    })
}
