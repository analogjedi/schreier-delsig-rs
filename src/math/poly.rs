// SPDX-License-Identifier: MPL-2.0
//! Real and complex polynomial arithmetic, MATLAB-compatible `poly`, `roots`, `conv`,
//! `deconv`, and Schreier's `evalRPoly`.
//!
//! Polynomial root-finding uses a balanced companion matrix + Hessenberg-QR eigenvalues
//! followed by Aberth-Ehrlich simultaneous root polishing to reach near machine precision
//! (~1e-15) even on clustered NTF zeros/poles.

use crate::math::{C64, CMatrix, Matrix};

/// Constructs monic polynomial coefficients (descending powers: `[1, c_{n-1}, ..., c_0]`)
/// from a slice of complex roots (matches MATLAB `poly(r)`).
pub fn poly_from_complex_roots(roots: &[C64]) -> Vec<C64> {
    let mut coeffs = vec![C64::ONE];
    for &r in roots {
        let mut next = vec![C64::ZERO; coeffs.len() + 1];
        for (i, &c) in coeffs.iter().enumerate() {
            next[i] += c;
            next[i + 1] -= c * r;
        }
        coeffs = next;
    }
    coeffs
}

/// Real monic polynomial from roots (takes real part after multiplication, matches MATLAB `real(poly(r))`).
pub fn poly_from_roots_real(roots: &[C64]) -> Vec<f64> {
    poly_from_complex_roots(roots)
        .into_iter()
        .map(|c| c.re)
        .collect()
}

/// Real monic polynomial from real roots.
pub fn poly_from_f64_roots(roots: &[f64]) -> Vec<f64> {
    let mut coeffs = vec![1.0];
    for &r in roots {
        let mut next = vec![0.0; coeffs.len() + 1];
        for (i, &c) in coeffs.iter().enumerate() {
            next[i] += c;
            next[i + 1] -= c * r;
        }
        coeffs = next;
    }
    coeffs
}

/// Evaluate real polynomial `p` (descending powers) at real `x` via Horner's rule.
#[inline]
pub fn polyval_real(p: &[f64], x: f64) -> f64 {
    let mut acc = 0.0;
    for &c in p {
        acc = acc * x + c;
    }
    acc
}

/// Evaluate real polynomial `p` (descending powers) at complex `z` via Horner's rule.
#[inline]
pub fn polyval_real_c(p: &[f64], z: C64) -> C64 {
    let mut acc = C64::ZERO;
    for &c in p {
        acc = acc * z + C64::from_real(c);
    }
    acc
}

/// Evaluate complex polynomial `p` (descending powers) at complex `z` via Horner's rule.
#[inline]
pub fn polyval_complex(p: &[C64], z: C64) -> C64 {
    let mut acc = C64::ZERO;
    for &c in p {
        acc = acc * z + c;
    }
    acc
}

/// Schreier's `evalRPoly(roots, x, k)`: evaluates `k * prod_i (x - roots[i])` accurately
/// in factored form (far better numerical conditioning than expanded polynomial form!).
pub fn eval_rpoly(roots: &[C64], x: C64, k: f64) -> C64 {
    let mut prod = C64::from_real(k);
    for &r in roots {
        if r.is_finite() {
            prod *= x - r;
        }
    }
    prod
}

/// Vector / polynomial convolution (matches MATLAB `conv(a, b)`).
pub fn conv(a: &[f64], b: &[f64]) -> Vec<f64> {
    if a.is_empty() || b.is_empty() {
        return Vec::new();
    }
    let mut out = vec![0.0; a.len() + b.len() - 1];
    for (i, &ai) in a.iter().enumerate() {
        for (j, &bj) in b.iter().enumerate() {
            out[i + j] += ai * bj;
        }
    }
    out
}

/// Complex polynomial convolution.
pub fn conv_complex(a: &[C64], b: &[C64]) -> Vec<C64> {
    if a.is_empty() || b.is_empty() {
        return Vec::new();
    }
    let mut out = vec![C64::ZERO; a.len() + b.len() - 1];
    for (i, &ai) in a.iter().enumerate() {
        for (j, &bj) in b.iter().enumerate() {
            out[i + j] += ai * bj;
        }
    }
    out
}

/// Polynomial deconvolution / long division: returns `(quotient, remainder)` such that
/// `a = conv(b, q) + r` (matches MATLAB `[q, r] = deconv(a, b)`).
pub fn deconv(a: &[f64], b: &[f64]) -> (Vec<f64>, Vec<f64>) {
    let b_start = b.iter().position(|&v| v.abs() > 0.0).unwrap_or(b.len());
    assert!(b_start < b.len(), "deconv: division by zero polynomial");
    let b = &b[b_start..];
    if a.len() < b.len() {
        return (vec![0.0], a.to_vec());
    }
    let mut r = a.to_vec();
    let q_len = a.len() - b.len() + 1;
    let mut q = vec![0.0; q_len];
    let lead = b[0];
    for i in 0..q_len {
        let coeff = r[i] / lead;
        q[i] = coeff;
        for j in 0..b.len() {
            r[i + j] -= coeff * b[j];
        }
    }
    (q, r)
}

/// Add two real polynomials (descending powers), right-aligned.
pub fn poly_add(a: &[f64], b: &[f64]) -> Vec<f64> {
    let n = a.len().max(b.len());
    let mut out = vec![0.0; n];
    for (i, &v) in a.iter().enumerate() {
        out[n - a.len() + i] += v;
    }
    for (i, &v) in b.iter().enumerate() {
        out[n - b.len() + i] += v;
    }
    out
}

/// Subtract two real polynomials `a - b` (descending powers).
pub fn poly_sub(a: &[f64], b: &[f64]) -> Vec<f64> {
    let n = a.len().max(b.len());
    let mut out = vec![0.0; n];
    for (i, &v) in a.iter().enumerate() {
        out[n - a.len() + i] += v;
    }
    for (i, &v) in b.iter().enumerate() {
        out[n - b.len() + i] -= v;
    }
    out
}

/// Complex polynomial addition (descending powers).
pub fn poly_add_complex(a: &[C64], b: &[C64]) -> Vec<C64> {
    let n = a.len().max(b.len());
    let mut out = vec![C64::ZERO; n];
    for (i, &v) in a.iter().enumerate() {
        out[n - a.len() + i] += v;
    }
    for (i, &v) in b.iter().enumerate() {
        out[n - b.len() + i] += v;
    }
    out
}

/// Strip leading near-zero coefficients from a real polynomial.
pub fn trim_poly(p: &[f64], tol: f64) -> Vec<f64> {
    let max_c = p.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
    if max_c == 0.0 {
        return vec![0.0];
    }
    let thresh = tol * max_c;
    let start = p.iter().position(|v| v.abs() > thresh).unwrap_or(p.len() - 1);
    p[start..].to_vec()
}

/// Roots of a real polynomial `p` (descending powers, matches MATLAB `roots(p)`).
/// Preserves all strictly nonzero leading coefficients (never drops `1` in `[1, -1e16, 1]`)
/// and uses a cancellation-free scaled quadratic formula.
pub fn poly_roots_real(p: &[f64]) -> Vec<C64> {
    if p.iter().any(|v| !v.is_finite()) {
        return Vec::new();
    }
    // Strip ONLY exact leading zeros (preserving degree even with extreme coefficient ratios!)
    let start = match p.iter().position(|&v| v != 0.0) {
        Some(idx) => idx,
        None => return Vec::new(),
    };
    let p = &p[start..];
    if p.len() <= 1 {
        return Vec::new();
    }
    // Strip trailing exact zeros (roots at 0)
    let mut end = p.len();
    let mut zero_roots = 0usize;
    while end > 1 && p[end - 1] == 0.0 {
        end -= 1;
        zero_roots += 1;
    }
    let p = &p[..end];
    let deg = p.len() - 1;
    let mut roots = Vec::with_capacity(deg + zero_roots);
    for _ in 0..zero_roots {
        roots.push(C64::ZERO);
    }
    if deg == 0 {
        return roots;
    }
    if deg == 1 {
        roots.push(C64::from_real(-p[1] / p[0]));
        return roots;
    }
    if deg == 2 {
        let scale = p[0].abs().max(p[1].abs()).max(p[2].abs());
        let a = p[0] / scale;
        let b = p[1] / scale;
        let c = p[2] / scale;
        let disc = b * b - 4.0 * a * c;
        if disc >= 0.0 {
            let s = disc.sqrt();
            // Cancellation-free Citardauq / Kahan quadratic formula
            let q = if b >= 0.0 { -0.5 * (b + s) } else { -0.5 * (b - s) };
            let r1 = q / a;
            let r2 = if q != 0.0 { c / q } else { 0.0 };
            roots.push(C64::from_real(r1));
            roots.push(C64::from_real(r2));
        } else {
            let s = (-disc).sqrt();
            roots.push(C64::new(-b / (2.0 * a), s / (2.0 * a)));
            roots.push(C64::new(-b / (2.0 * a), -s / (2.0 * a)));
        }
        return roots;
    }

    // Build monic companion matrix
    let lead = p[0];
    let mut comp = Matrix::zeros(deg, deg);
    for j in 0..deg {
        comp[(0, j)] = -p[j + 1] / lead;
    }
    for i in 1..deg {
        comp[(i, i - 1)] = 1.0;
    }

    let mut found = comp.eigvals();
    // Polish with Aberth-Ehrlich on complex coefficients
    let pc: Vec<C64> = p.iter().map(|&v| C64::from_real(v / lead)).collect();
    aberth_polish(&pc, &mut found);
    // Clean tiny imaginary noise on real roots
    for r in &mut found {
        if r.im.abs() < 1e-13 * (1.0 + r.re.abs()) {
            r.im = 0.0;
        }
    }
    roots.extend(found);
    roots
}

/// Roots of a complex polynomial `p` (descending powers), preserving all strictly nonzero leading terms.
pub fn poly_roots_complex(p: &[C64]) -> Vec<C64> {
    if p.iter().any(|v| !v.is_finite()) {
        return Vec::new();
    }
    let start = match p.iter().position(|&v| v != C64::ZERO) {
        Some(idx) => idx,
        None => return Vec::new(),
    };
    let p = &p[start..];
    if p.len() <= 1 {
        return Vec::new();
    }
    let mut end = p.len();
    let mut zero_roots = 0usize;
    while end > 1 && p[end - 1] == C64::ZERO {
        end -= 1;
        zero_roots += 1;
    }
    let p = &p[..end];
    let deg = p.len() - 1;
    let mut roots = Vec::with_capacity(deg + zero_roots);
    for _ in 0..zero_roots {
        roots.push(C64::ZERO);
    }
    if deg == 0 {
        return roots;
    }
    if deg == 1 {
        roots.push(-p[1] / p[0]);
        return roots;
    }
    if deg == 2 {
        let scale = p[0].abs().max(p[1].abs()).max(p[2].abs());
        let a = p[0] / scale;
        let b = p[1] / scale;
        let c = p[2] / scale;
        let disc = (b * b - a * c * 4.0).sqrt();
        let cand1 = -b + disc;
        let cand2 = -b - disc;
        let num = if cand1.abs() >= cand2.abs() { cand1 } else { cand2 };
        let r1 = num / (a * 2.0);
        let r2 = if r1.abs() > 0.0 { c / (a * r1) } else { C64::ZERO };
        roots.push(r1);
        roots.push(r2);
        return roots;
    }

    let lead = p[0];
    let mut comp = CMatrix::zeros(deg, deg);
    for j in 0..deg {
        comp[(0, j)] = -p[j + 1] / lead;
    }
    for i in 1..deg {
        comp[(i, i - 1)] = C64::ONE;
    }

    let mut found = comp.eigvals();
    let pc: Vec<C64> = p.iter().map(|&v| v / lead).collect();
    aberth_polish(&pc, &mut found);
    roots.extend(found);
    roots
}

/// Aberth-Ehrlich simultaneous root polishing for monic complex polynomial `p`.
fn aberth_polish(p: &[C64], roots: &mut [C64]) {
    let deg = p.len() - 1;
    if deg == 0 || roots.len() != deg {
        return;
    }
    // Derivative coefficients
    let mut dp = Vec::with_capacity(deg);
    for i in 0..deg {
        dp.push(p[i] * ((deg - i) as f64));
    }

    let p_abs: Vec<f64> = p.iter().map(|c| c.abs()).collect();
    for _iter in 0..40 {
        let mut max_step = 0.0_f64;
        let mut any_updated = false;
        for i in 0..deg {
            let z = roots[i];
            let pz = polyval_complex(p, z);
            // Scale-normalized backward error criterion
            let mut bound = 0.0;
            let az = z.abs();
            for &ci in &p_abs {
                bound = bound * az + ci;
            }
            if pz.abs() <= 2e-15 * bound.max(1.0) {
                continue;
            }
            let dpz = polyval_complex(&dp, z);
            if dpz.abs() < 1e-300 {
                continue;
            }
            let newton = pz / dpz;
            let mut sum = C64::ZERO;
            for j in 0..deg {
                if j != i {
                    let diff = z - roots[j];
                    if diff.abs() > 1e-15 * (1.0 + az) {
                        sum += C64::ONE / diff;
                    }
                }
            }
            let denom = C64::ONE - newton * sum;
            if denom.abs() > 1e-15 {
                let mut w = newton / denom;
                let max_allow = 0.25 * (1.0 + az);
                let aw = w.abs();
                if aw > max_allow {
                    w = w * (max_allow / aw);
                }
                if w.is_finite() {
                    roots[i] = z - w;
                    max_step = max_step.max(w.abs() / (1.0 + az));
                    any_updated = true;
                }
            }
        }
        if !any_updated || max_step < 1e-14 {
            break;
        }
    }
}

/// Sort complex roots into MATLAB `cplxpair`-like order:
/// complex conjugate pairs first (ordered by real part, then positive imag first), then real roots.
pub fn cplxpair(roots: &[C64], tol: f64) -> Vec<C64> {
    let mut reals = Vec::new();
    let mut complex_pos = Vec::new();
    let mut complex_neg = Vec::new();

    for &r in roots {
        if r.im.abs() <= tol * (1.0 + r.abs()) {
            reals.push(C64::from_real(r.re));
        } else if r.im > 0.0 {
            complex_pos.push(r);
        } else {
            complex_neg.push(r);
        }
    }

    reals.sort_by(|a, b| a.re.partial_cmp(&b.re).unwrap_or(std::cmp::Ordering::Equal));
    complex_pos.sort_by(|a, b| {
        a.re.partial_cmp(&b.re)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| a.im.partial_cmp(&b.im).unwrap_or(std::cmp::Ordering::Equal))
    });

    let mut used = vec![false; complex_neg.len()];
    let mut out = Vec::with_capacity(roots.len());
    for cp in complex_pos {
        // Match closest conjugate in complex_neg
        let mut best_j = None;
        let mut best_d = f64::INFINITY;
        for (j, &cn) in complex_neg.iter().enumerate() {
            if !used[j] {
                let d = (cp.conj() - cn).abs();
                if d < best_d {
                    best_d = d;
                    best_j = Some(j);
                }
            }
        }
        if let Some(j) = best_j {
            if best_d <= 10.0 * tol * (1.0 + cp.abs()) {
                used[j] = true;
                let avg_re = 0.5 * (cp.re + complex_neg[j].re);
                let avg_im = 0.5 * (cp.im - complex_neg[j].im);
                out.push(C64::new(avg_re, -avg_im));
                out.push(C64::new(avg_re, avg_im));
            } else {
                out.push(cp);
            }
        } else {
            out.push(cp);
        }
    }
    for (j, &cn) in complex_neg.iter().enumerate() {
        if !used[j] {
            out.push(cn);
        }
    }
    out.extend(reals);
    out
}
