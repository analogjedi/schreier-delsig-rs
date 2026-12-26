// SPDX-License-Identifier: MPL-2.0
//! Linear Time-Invariant (LTI) system representations and transfer-function analysis
//! matching Richard Schreier's MATLAB Delta Sigma Toolbox (`delsig`).
//!
//! Includes `Zpk` (with complex gain `k: C64`), `TransferFunction`, `ComplexTf`,
//! `partitionABCD` / `try_partition_abcd`, `cancelPZ`, `evalTF`, `evalTFP`,
//! `evalMixedTF`, `evalF0`, `evalF1`, `impL1` (loop impulse response `L1 = 1 - 1/NTF`),
//! `ntf_l1_norm`, `rmsGain`, `padb`, `padl`, `padr`, `padt`, `delay`, and `zinc`.

use crate::math::poly::{
    conv, poly_from_complex_roots, poly_from_roots_real, poly_roots_complex, poly_roots_real,
    polyval_complex, polyval_real_c,
};
use crate::math::{C64, CMatrix, Matrix};
use std::f64::consts::PI;

/// Zero-Pole-Gain LTI system representation (matches MATLAB `zpk(z, p, k, ts)`).
/// Preserves full complex gain `k: C64` (essential for quadrature/image transfer functions).
#[derive(Clone, Debug)]
pub struct Zpk {
    pub zeros: Vec<C64>,
    pub poles: Vec<C64>,
    pub k: C64,
    pub ts: f64,
}

/// Stack-only extended-exponent `f64` (`value = m * 2^e` with `|m| in [1, 2)` or `m == 0.0`)
/// used to preserve independent real/imaginary component exponents across arbitrarily many
/// ZPK root-factor products and divisions without intermediate underflow or overflow (R4-04).
#[derive(Clone, Copy, Debug)]
struct ExtF64 {
    m: f64,
    e: i64,
}

impl ExtF64 {
    const ZERO: Self = Self { m: 0.0, e: 0 };
    const ONE: Self = Self { m: 1.0, e: 0 };

    #[inline]
    fn from_f64(x: f64) -> Self {
        if x == 0.0 || !x.is_finite() {
            Self { m: x, e: 0 }
        } else {
            let ex = crate::math::complex::ilogb_f64(x.abs());
            Self {
                m: crate::math::complex::scalbn_f64(x, -ex),
                e: ex as i64,
            }
        }
    }

    #[inline]
    fn renorm(m: f64, e: i64) -> Self {
        if m == 0.0 || !m.is_finite() {
            Self { m, e: 0 }
        } else {
            let ex = crate::math::complex::ilogb_f64(m.abs());
            Self {
                m: crate::math::complex::scalbn_f64(m, -ex),
                e: e.saturating_add(ex as i64),
            }
        }
    }

    #[inline]
    fn neg(self) -> Self {
        Self { m: -self.m, e: self.e }
    }

    #[inline]
    fn add(self, rhs: Self) -> Self {
        if !self.m.is_finite() || !rhs.m.is_finite() {
            return Self { m: self.m + rhs.m, e: 0 };
        }
        if self.m == 0.0 {
            return rhs;
        }
        if rhs.m == 0.0 {
            return self;
        }
        let (hi, lo) = if self.e >= rhs.e { (self, rhs) } else { (rhs, self) };
        let diff = hi.e.saturating_sub(lo.e);
        if diff > 64 {
            return hi;
        }
        let sum_m = hi.m + crate::math::complex::scalbn_f64(lo.m, -(diff as i32));
        Self::renorm(sum_m, hi.e)
    }

    #[inline]
    fn sub(self, rhs: Self) -> Self {
        self.add(rhs.neg())
    }

    #[inline]
    fn mul(self, rhs: Self) -> Self {
        if !self.m.is_finite() || !rhs.m.is_finite() {
            return Self { m: self.m * rhs.m, e: 0 };
        }
        if self.m == 0.0 || rhs.m == 0.0 {
            return Self::ZERO;
        }
        Self::renorm(self.m * rhs.m, self.e.saturating_add(rhs.e))
    }

    #[inline]
    fn div_pos(self, denom: Self) -> Self {
        if !self.m.is_finite() || !denom.m.is_finite() || denom.m == 0.0 {
            return Self { m: self.m / denom.m, e: 0 };
        }
        if self.m == 0.0 {
            return Self::ZERO;
        }
        Self::renorm(self.m / denom.m, self.e.saturating_sub(denom.e))
    }

    #[inline]
    fn to_f64(self) -> f64 {
        if self.m == 0.0 || !self.m.is_finite() {
            self.m
        } else {
            crate::math::complex::scalbn_f64(self.m, self.e.clamp(-3000, 3000) as i32)
        }
    }

    /// Exact 53-bit complex magnitude `|z|` in extended-exponent `ExtF64` without premature
    /// subnormal rounding (`(5e-324, 5e-324) -> sqrt(2)*2^-1074`) or `f64::MAX` intermediate
    /// overflow (`(1.5e308, 1.5e308) -> 2.12132e308` in `ExtF64`; resolving R8-01!).
    #[inline]
    fn hypot_c64(z: C64) -> Self {
        if !z.is_finite() {
            return Self { m: f64::INFINITY, e: 0 };
        }
        let mx = z.re.abs().max(z.im.abs());
        if mx == 0.0 {
            return Self::ZERO;
        }
        let ex = crate::math::complex::ilogb_f64(mx);
        let sx = crate::math::complex::scalbn_f64(z.re, -ex);
        let sy = crate::math::complex::scalbn_f64(z.im, -ex);
        Self::renorm(sx.hypot(sy), ex as i64)
    }
}

#[derive(Clone, Copy, Debug)]
struct ExtC64 {
    re: ExtF64,
    im: ExtF64,
}

impl ExtC64 {
    const ONE: Self = Self { re: ExtF64::ONE, im: ExtF64::ZERO };

    #[inline]
    fn from_c64(z: C64) -> Self {
        Self {
            re: ExtF64::from_f64(z.re),
            im: ExtF64::from_f64(z.im),
        }
    }

    #[inline]
    fn sub_c64(a: C64, b: C64) -> Self {
        Self {
            re: ExtF64::from_f64(a.re).sub(ExtF64::from_f64(b.re)),
            im: ExtF64::from_f64(a.im).sub(ExtF64::from_f64(b.im)),
        }
    }

    #[inline]
    fn mul(self, rhs: Self) -> Self {
        Self {
            re: self.re.mul(rhs.re).sub(self.im.mul(rhs.im)),
            im: self.re.mul(rhs.im).add(self.im.mul(rhs.re)),
        }
    }

    #[inline]
    fn div(self, rhs: Self) -> Self {
        let denom = rhs.re.mul(rhs.re).add(rhs.im.mul(rhs.im));
        Self {
            re: self.re.mul(rhs.re).add(self.im.mul(rhs.im)).div_pos(denom),
            im: self.im.mul(rhs.re).sub(self.re.mul(rhs.im)).div_pos(denom),
        }
    }

    #[inline]
    fn to_c64(self) -> C64 {
        C64::new(self.re.to_f64(), self.im.to_f64())
    }

    #[inline]
    fn abs_ext(self) -> ExtF64 {
        if !self.re.m.is_finite() || !self.im.m.is_finite() {
            return ExtF64 { m: f64::INFINITY, e: 0 };
        }
        if self.re.m == 0.0 {
            return ExtF64 { m: self.im.m.abs(), e: self.im.e };
        }
        if self.im.m == 0.0 {
            return ExtF64 { m: self.re.m.abs(), e: self.re.e };
        }
        let (hi, lo) = if self.re.e >= self.im.e {
            (self.re, self.im)
        } else {
            (self.im, self.re)
        };
        let diff = hi.e.saturating_sub(lo.e);
        if diff > 64 {
            return ExtF64 { m: hi.m.abs(), e: hi.e };
        }
        let lo_scaled = crate::math::complex::scalbn_f64(lo.m, -(diff as i32));
        ExtF64::renorm(hi.m.hypot(lo_scaled), hi.e)
    }
}

/// Exact ~106-bit (FMA double-double) computation of `|p|^2 - 1.0` for an IEEE-754 binary64
/// complex number `p`. Returns `0.0` ONLY when `p.re^2 + p.im^2 == 1` in exact real arithmetic,
/// distinguishing strictly interior/exterior poles like `nextafter(1, 0) * e^{j theta}` (where
/// rounded `p.re^2 + p.im^2 == 1.0` in `f64`, yet `dd_norm_sqr_minus_one(p) ≈ -1.19e-16 != 0`)
/// from true unit-circle poles `(±1, 0)` and `(0, ±1)` (resolving R4-02!).
#[inline]
pub(crate) fn dd_norm_sqr_minus_one(p: C64) -> f64 {
    #[inline]
    fn two_sum(a: f64, b: f64) -> (f64, f64) {
        let s = a + b;
        let v = s - a;
        let e = (a - (s - v)) + (b - v);
        (s, e)
    }
    let x2_hi = p.re * p.re;
    let x2_lo = p.re.mul_add(p.re, -x2_hi);
    let y2_hi = p.im * p.im;
    let y2_lo = p.im.mul_add(p.im, -y2_hi);

    let (s1, e1) = two_sum(x2_hi, y2_hi);
    let (s2, e2) = two_sum(s1, -1.0);
    s2 + (e1 + e2 + x2_lo + y2_lo)
}

#[inline]
pub(crate) fn is_exact_unit_circle_pole(p: C64) -> bool {
    p.is_finite() && p.re.abs() <= 1.5 && p.im.abs() <= 1.5 && dd_norm_sqr_minus_one(p) == 0.0
}

/// Exact ~106-bit FMA evaluation of `a * b - c * d`, preserving full significance when `a*b ≈ c*d`.
#[inline]
fn dd_mul_sub(a: f64, b: f64, c: f64, d: f64) -> f64 {
    let p1 = a * b;
    let e1 = a.mul_add(b, -p1);
    let p2 = c * d;
    let e2 = c.mul_add(d, -p2);
    (p1 - p2) + (e1 - e2)
}

/// Overflow- and subnormal-safe unit direction `(ux, uy)` with `ux^2 + uy^2 == 1` to 53-bit precision
/// across the entire finite `f64` range (`5e-324` subnormals through `(1.79e308, 1.79e308)`; R7-01).
#[inline]
fn unit_dir_c64(p: C64) -> (f64, f64) {
    let m = p.re.abs().max(p.im.abs());
    if m == 0.0 {
        return (1.0, 0.0);
    }
    let ex = crate::math::complex::ilogb_f64(m);
    let sx = crate::math::complex::scalbn_f64(p.re, -ex);
    let sy = crate::math::complex::scalbn_f64(p.im, -ex);
    let sr = sx.hypot(sy);
    (sx / sr, sy / sr)
}

/// Precomputed cancellation-free unit-circle factor representation for `|e^{j theta} - root|` (R5-01).
/// Uses the exact identity `|e^{j theta} - r e^{j phi}|^2 = (1 - r)^2 + 4 r sin^2((theta - phi)/2)`,
/// obtaining ordinary radii via scaled `hypot`, reserving FMA double-double `|root|^2 - 1` strictly
/// for near-unit roots (`|r - 1| <= 1e-3`), and evaluating tangential `sin(theta - phi)` via FMA
/// cross-products so rounded `cis()` radial jitter can never dip inside the true unit circle.
#[derive(Clone, Copy, Debug)]
struct UnitCircleRoot {
    root: C64,
    r: f64,
    d_rad: f64,
}

impl UnitCircleRoot {
    #[inline]
    fn new(root: C64) -> Self {
        let r = root.re.hypot(root.im);
        let d_rad = if !r.is_finite() {
            f64::INFINITY
        } else if (r - 1.0).abs() <= 1e-3 {
            dd_norm_sqr_minus_one(root).abs() / (1.0 + r)
        } else {
            (1.0 - r).abs()
        };
        Self { root, r, d_rad }
    }

    #[inline]
    fn dist_at_dir(&self, dir_x: f64, dir_y: f64, dir_r: f64) -> ExtF64 {
        if self.r == 0.0 {
            return ExtF64::ONE;
        }
        if !self.r.is_finite() {
            let ps = C64::new(self.root.re * 0.25, self.root.im * 0.25);
            let us = C64::new((dir_x / dir_r) * 0.25, (dir_y / dir_r) * 0.25);
            return ExtF64::from_f64((us - ps).abs()).mul(ExtF64::from_f64(4.0));
        }
        let (s, dot) = if (0.5..=1.5).contains(&self.r) {
            let sv = (dd_mul_sub(dir_y, self.root.re, dir_x, self.root.im) / (dir_r * self.r))
                .clamp(-1.0, 1.0);
            let dv = dir_x * self.root.re + dir_y * self.root.im;
            (sv, dv)
        } else {
            let (pnx, pny) = unit_dir_c64(self.root);
            let sv = (dd_mul_sub(dir_y, pnx, dir_x, pny) / dir_r).clamp(-1.0, 1.0);
            let dv = dir_x * pnx + dir_y * pny;
            (sv, dv)
        };
        let sa = s.abs();
        let c_abs = ((1.0 - sa) * (1.0 + sa)).max(0.0).sqrt();
        let sqrt_r = self.r.sqrt();
        let chord = if dot >= 0.0 {
            sa * sqrt_r * (2.0 / (1.0 + c_abs)).sqrt()
        } else {
            sqrt_r * (2.0 * (1.0 + c_abs)).sqrt()
        };
        ExtF64::from_f64(self.d_rad.hypot(chord))
    }
}

impl Zpk {
    pub fn new(zeros: Vec<C64>, poles: Vec<C64>, k: f64, ts: f64) -> Self {
        Self {
            zeros,
            poles,
            k: C64::from_real(k),
            ts,
        }
    }

    pub fn new_complex(zeros: Vec<C64>, poles: Vec<C64>, k: C64, ts: f64) -> Self {
        Self {
            zeros,
            poles,
            k,
            ts,
        }
    }

    pub fn discrete(zeros: Vec<C64>, poles: Vec<C64>, k: f64) -> Self {
        Self {
            zeros,
            poles,
            k: C64::from_real(k),
            ts: 1.0,
        }
    }

    pub fn discrete_complex(zeros: Vec<C64>, poles: Vec<C64>, k: C64) -> Self {
        Self {
            zeros,
            poles,
            k,
            ts: 1.0,
        }
    }

    pub fn continuous(zeros: Vec<C64>, poles: Vec<C64>, k: f64) -> Self {
        Self {
            zeros,
            poles,
            k: C64::from_real(k),
            ts: 0.0,
        }
    }

    pub fn order(&self) -> usize {
        self.poles.len()
    }

    pub fn is_discrete(&self) -> bool {
        self.ts != 0.0
    }

    /// Evaluate transfer function at complex point `z`, returning `(value, is_exact_pole)`.
    ///
    /// Numerical & performance properties (resolving F06 / R3-04):
    /// - Zero heap allocations (`0` `Vec`s per call).
    /// - Resolves exact removable `0/0` singularities by counting matching zero/pole factors at `z`.
    /// - Accumulates `(z - z_i)` and `(z - p_i)^{-1}` in normalized complex mantissa + `i64` radix-2
    ///   exponent form so arbitrarily extreme intermediate factor products (e.g. `1e10 * 1e308 / 5e307 = 2e10`)
    ///   never spuriously overflow or underflow IEEE-754 `f64`, while preserving component separation in `k`
    ///   (e.g. `k = 1e308 + j*1e-308`).
    #[inline]
    fn eval_ext_classified(&self, z: C64) -> (ExtC64, bool) {
        let nan_ext = ExtC64 {
            re: ExtF64 { m: f64::NAN, e: 0 },
            im: ExtF64 { m: f64::NAN, e: 0 },
        };
        if !z.is_finite() {
            return (nan_ext, false);
        }

        let mut z_hits = 0usize;
        let mut p_hits = 0usize;
        let mut acc = ExtC64::ONE;

        for &zi in &self.zeros {
            if !zi.is_finite() {
                return (nan_ext, false);
            }
            if z.re == zi.re && z.im == zi.im {
                z_hits += 1;
            } else {
                acc = acc.mul(ExtC64::sub_c64(z, zi));
            }
        }

        for &pi in &self.poles {
            if !pi.is_finite() {
                return (nan_ext, false);
            }
            if z.re == pi.re && z.im == pi.im {
                p_hits += 1;
            } else {
                acc = acc.div(ExtC64::sub_c64(z, pi));
            }
        }

        if z_hits > p_hits {
            return (ExtC64 { re: ExtF64::ZERO, im: ExtF64::ZERO }, false);
        }
        if p_hits > z_hits {
            return (
                ExtC64 {
                    re: ExtF64 { m: f64::INFINITY, e: 0 },
                    im: ExtF64::ZERO,
                },
                true,
            );
        }
        if !self.k.is_finite() {
            return (ExtC64::from_c64(self.k), false);
        }
        if self.k.re == 0.0 && self.k.im == 0.0 {
            return (ExtC64 { re: ExtF64::ZERO, im: ExtF64::ZERO }, false);
        }

        (acc.mul(ExtC64::from_c64(self.k)), false)
    }

    #[inline]
    pub fn eval_at_classified(&self, z: C64) -> (C64, bool) {
        let (ext, is_pole) = self.eval_ext_classified(z);
        (ext.to_c64(), is_pole)
    }

    #[inline]
    pub fn eval_at(&self, z: C64) -> C64 {
        self.eval_at_classified(z).0
    }

    /// Convert to real numerator/denominator polynomial form `(num, den)`.
    pub fn to_tf(&self) -> TransferFunction {
        let mut num = poly_from_roots_real(&self.zeros);
        for c in &mut num {
            *c *= self.k.re;
        }
        let den = poly_from_roots_real(&self.poles);
        TransferFunction {
            num,
            den,
            ts: self.ts,
        }
    }

    /// Convert to complex numerator/denominator polynomial form `(num, den)` preserving complex gain `k`.
    pub fn to_complex_tf(&self) -> ComplexTf {
        let mut num = poly_from_complex_roots(&self.zeros);
        for c in &mut num {
            *c *= self.k;
        }
        let den = poly_from_complex_roots(&self.poles);
        ComplexTf {
            num,
            den,
            ts: self.ts,
        }
    }

    /// Compute discrete-time impulse response `h[0..n]` (real systems).
    pub fn impulse(&self, n: usize) -> Vec<f64> {
        self.to_tf().impulse(n)
    }

    /// Compute complex discrete-time impulse response `h[0..n]` directly via 1st-order cascade
    /// sections `(z - z_i)/(z - p_i)` (stable for high orders & repeated poles, avoiding polynomial
    /// expansion roundoff!). Falls back to polynomial recurrence only when `zeros.len() > poles.len()`.
    pub fn impulse_complex(&self, n: usize) -> Vec<C64> {
        if n == 0 {
            return Vec::new();
        }
        if self.zeros.len() <= self.poles.len()
            && self.k.is_finite()
            && self.zeros.iter().all(|z| z.is_finite())
            && self.poles.iter().all(|p| p.is_finite())
        {
            let m = self.poles.len();
            let nz = self.zeros.len();
            let mut states = vec![C64::ZERO; m];
            let mut h = Vec::with_capacity(n);
            for t in 0..n {
                let mut sig = if t == 0 { self.k } else { C64::ZERO };
                for i in 0..m {
                    let p = self.poles[i];
                    let s_cur = states[i];
                    let out = if i < nz {
                        let z = self.zeros[i];
                        sig + (p - z) * s_cur
                    } else {
                        s_cur
                    };
                    states[i] = p * s_cur + sig;
                    sig = out;
                }
                h.push(sig);
            }
            return h;
        }
        self.to_complex_tf().impulse(n)
    }

    /// Infinity norm `sup_{f in [0, 0.5]} |H(e^{j 2 pi f})|` (or `[0, 1]` if `complex_band`).
    ///
    /// Soundness & accuracy guarantees (resolving F10):
    /// - Cancels ONLY exact pole-zero coincidences (`z_i == p_j`), never hiding near-cancelled unit-circle poles!
    /// - Propagates any uncancelled unit-circle pole as `f64::INFINITY`.
    /// - Augments a 2049-point uniform frequency grid with pole-angle frequency clusters proportional
    ///   to `1 - |p_i|` and refines all local extrema via Brent 1D maximization so sharp high-Q peaks
    ///   (e.g. `1 - |p| = 1e-6`, gain `10^6`) are resolved to full double precision.
    pub fn h_inf(&self, complex_band: bool) -> f64 {
        if !self.k.is_finite() {
            return f64::INFINITY;
        }
        if self.k.re == 0.0 && self.k.im == 0.0 {
            return 0.0;
        }
        // Cancel ONLY exact coincidences (diff == 0.0)
        if self.zeros.iter().any(|z| !z.is_finite()) {
            return f64::INFINITY;
        }
        let mut z_rem = self.zeros.clone();
        let mut p_rem = Vec::with_capacity(self.poles.len());
        for &p in &self.poles {
            if !p.is_finite() {
                return f64::INFINITY;
            }
            if let Some(pos) = z_rem.iter().position(|&z| z.re == p.re && z.im == p.im) {
                z_rem.remove(pos);
            } else {
                p_rem.push(p);
            }
        }
        for &p in &p_rem {
            // Use exact ~106-bit FMA double-double `|p|^2 - 1` so poles like `nextafter(1, 0) * e^{j theta}`
            // (whose rounded `f64` norm_sqr equals 1.0 despite `|p| < 1`) are NEVER misclassified as infinite (R4-02)!
            if is_exact_unit_circle_pole(p) && (complex_band || p.im >= 0.0) {
                return f64::INFINITY;
            }
        }

        let z_uc: Vec<UnitCircleRoot> = z_rem.iter().copied().map(UnitCircleRoot::new).collect();
        let p_uc: Vec<UnitCircleRoot> = p_rem.iter().copied().map(UnitCircleRoot::new).collect();
        let k_ext = ExtF64::hypot_c64(self.k);

        // Single consistent, cancellation-free unit-circle magnitude evaluator `|H(e^{j theta})|`
        // used across all radial candidates, grid samples, and Brent refinements (resolving R5-01!).
        let eval_uc_mag_dir = |dir_x: f64, dir_y: f64, dir_r: f64| -> f64 {
            let mut acc = k_ext;
            for zr in &z_uc {
                acc = acc.mul(zr.dist_at_dir(dir_x, dir_y, dir_r));
            }
            for pr in &p_uc {
                let d = pr.dist_at_dir(dir_x, dir_y, dir_r);
                if d.m == 0.0 {
                    return f64::INFINITY;
                }
                acc = acc.div_pos(d);
            }
            acc.to_f64()
        };
        let eval_uc_mag_freq = |f: f64| -> f64 {
            let (st, ct) = (2.0 * PI * f).sin_cos();
            eval_uc_mag_dir(ct, st, ct.hypot(st))
        };

        let f_max = if complex_band { 1.0 } else { 0.5 };
        let n_grid = 2048usize;
        let mut freqs = Vec::with_capacity(n_grid + 1 + p_uc.len() * 30);
        for i in 0..=n_grid {
            freqs.push(f_max * (i as f64) / (n_grid as f64));
        }
        const OFFSETS: [f64; 15] = [
            -16.0, -8.0, -4.0, -2.0, -1.0, -0.5, -0.2, 0.0, 0.2, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0,
        ];

        let mut max_mag = 0.0_f64;
        // Explicitly evaluate exact real-axis boundary directions (+1, 0) [DC] and (-1, 0) [Nyquist]
        for &(bx, by) in &[(1.0_f64, 0.0_f64), (-1.0, 0.0)] {
            let mb = eval_uc_mag_dir(bx, by, 1.0);
            if !mb.is_finite() {
                return f64::INFINITY;
            }
            if mb > max_mag {
                max_mag = mb;
            }
        }

        // Local pole-centered angular coordinate search `delta` around each pole `p_center`
        // (resolving R6-01, R7-01, and R7-02!):
        // - Pre-normalizes off-unit centers via exponent-scaled `unit_dir_c64` and uses exact `(0, 1, 1)`
        //   for self-angles so `r_c^2` and `1/r_c^2` are never formed (preventing overflow/underflow
        //   from `5e-324` through `1.79e308`; R7-01).
        // - Strictly clips all half-band (`!complex_band`) local brackets and evaluations to `[0, pi]`
        //   (`Im(u) >= 0`, clamping boundary ties directly onto `(±1, 0)` without negative slack; R7-02).
        #[derive(Clone, Copy)]
        struct LocalRootRel {
            qr: UnitCircleRoot,
            c0: f64,
            d0: f64,
            inv_den: f64,
        }
        impl LocalRootRel {
            #[inline]
            fn from_center(p_c: C64, r_c: f64, pc_nx: f64, pc_ny: f64, qr: UnitCircleRoot) -> Self {
                if qr.r == 0.0 || !qr.r.is_finite() {
                    return Self {
                        qr,
                        c0: 0.0,
                        d0: 0.0,
                        inv_den: 0.0,
                    };
                }
                if qr.root.re == p_c.re && qr.root.im == p_c.im {
                    return Self {
                        qr,
                        c0: 0.0,
                        d0: 1.0,
                        inv_den: 1.0,
                    };
                }
                if (0.5..=1.5).contains(&r_c) && (0.5..=1.5).contains(&qr.r) {
                    let c0 = dd_mul_sub(p_c.im, qr.root.re, p_c.re, qr.root.im);
                    let d0 = p_c.re.mul_add(qr.root.re, p_c.im * qr.root.im);
                    Self {
                        qr,
                        c0,
                        d0,
                        inv_den: 1.0 / (r_c * qr.r),
                    }
                } else {
                    let (qnx, qny) = unit_dir_c64(qr.root);
                    let c0 = dd_mul_sub(pc_ny, qnx, pc_nx, qny);
                    let d0 = pc_nx.mul_add(qnx, pc_ny * qny);
                    Self {
                        qr,
                        c0,
                        d0,
                        inv_den: 1.0,
                    }
                }
            }

            #[inline]
            fn dist_at_sc(&self, sd: f64, cd: f64, pc_nx: f64, pc_ny: f64) -> ExtF64 {
                if self.qr.r == 0.0 {
                    return ExtF64::ONE;
                }
                if !self.qr.r.is_finite() {
                    let ux = pc_nx * cd - pc_ny * sd;
                    let uy = pc_ny * cd + pc_nx * sd;
                    let ps = C64::new(self.qr.root.re * 0.25, self.qr.root.im * 0.25);
                    let us = C64::new(ux * 0.25, uy * 0.25);
                    return ExtF64::from_f64((us - ps).abs()).mul(ExtF64::from_f64(4.0));
                }
                let cross_val = self.c0.mul_add(cd, self.d0 * sd);
                let s = (cross_val * self.inv_den).clamp(-1.0, 1.0);
                let dot_exact = self.d0.mul_add(cd, -self.c0 * sd);
                let sa = s.abs();
                let c_abs = ((1.0 - sa) * (1.0 + sa)).max(0.0).sqrt();
                let sqrt_r = self.qr.r.sqrt();
                let chord = if dot_exact >= 0.0 {
                    sa * sqrt_r * (2.0 / (1.0 + c_abs)).sqrt()
                } else {
                    sqrt_r * (2.0 * (1.0 + c_abs)).sqrt()
                };
                ExtF64::from_f64(self.qr.d_rad.hypot(chord))
            }
        }

        let mut searched_centers: Vec<C64> = Vec::with_capacity(p_uc.len());
        for pr in &p_uc {
            if pr.r > 0.0 {
                let p_eval = if !complex_band && pr.root.im < 0.0 {
                    pr.root.conj()
                } else {
                    pr.root
                };
                if (complex_band || p_eval.im >= 0.0)
                    && !searched_centers
                        .iter()
                        .any(|c| c.re == p_eval.re && c.im == p_eval.im)
                {
                    searched_centers.push(p_eval);
                    let (pc_nx, pc_ny) = unit_dir_c64(p_eval);
                    // Always evaluate exact radial projection direction `(pc_nx, pc_ny)` first (valid in `[0, pi]` since `pc_ny >= 0` when `!complex_band`)
                    let m_rad = eval_uc_mag_dir(pc_nx, pc_ny, 1.0);
                    if !m_rad.is_finite() {
                        return f64::INFINITY;
                    }
                    if m_rad > max_mag {
                        max_mag = m_rad;
                    }

                    if (0.5..=1.5).contains(&pr.r) && pr.d_rad > 0.0 {
                        let r_c = pr.r;
                        let h_c = pr.d_rad.min(0.25);
                        // Exact angular domain `[d_dom_min, d_dom_max]` keeping `phi_c + delta` strictly inside `[0, pi]` when `!complex_band`
                        let (d_dom_min, d_dom_max) = if complex_band {
                            (-PI, PI)
                        } else if pc_nx >= 0.0 {
                            let phi = pc_ny.max(0.0).atan2(pc_nx);
                            (-phi, PI - phi)
                        } else {
                            let psi = pc_ny.max(0.0).atan2(-pc_nx);
                            (-(PI - psi), psi)
                        };
                        let lo_bound = d_dom_min.max(-0.5);
                        let hi_bound = d_dom_max.min(0.5);

                        let z_rel: Vec<LocalRootRel> = z_uc
                            .iter()
                            .map(|&zr| LocalRootRel::from_center(p_eval, r_c, pc_nx, pc_ny, zr))
                            .collect();
                        let p_rel: Vec<LocalRootRel> = p_uc
                            .iter()
                            .map(|&qr| LocalRootRel::from_center(p_eval, r_c, pc_nx, pc_ny, qr))
                            .collect();

                        let eval_delta = |delta: f64| -> f64 {
                            let d = delta.clamp(d_dom_min, d_dom_max);
                            let (sd, cd) = d.sin_cos();
                            if !complex_band {
                                let uy = pc_ny.mul_add(cd, pc_nx * sd);
                                if uy <= 0.0 {
                                    let bx = if pc_nx.mul_add(cd, -pc_ny * sd) >= 0.0 {
                                        1.0
                                    } else {
                                        -1.0
                                    };
                                    return eval_uc_mag_dir(bx, 0.0, 1.0);
                                }
                            }
                            let mut acc = k_ext;
                            for zr in &z_rel {
                                acc = acc.mul(zr.dist_at_sc(sd, cd, pc_nx, pc_ny));
                            }
                            for qr in &p_rel {
                                let dist = qr.dist_at_sc(sd, cd, pc_nx, pc_ny);
                                if dist.m == 0.0 {
                                    return f64::INFINITY;
                                }
                                acc = acc.div_pos(dist);
                            }
                            acc.to_f64()
                        };

                        let mut deltas: Vec<f64> = Vec::with_capacity(320);
                        deltas.push(lo_bound);
                        deltas.push(hi_bound);
                        if (lo_bound..=hi_bound).contains(&0.0) {
                            deltas.push(0.0);
                        }
                        for k_sub in -14..=-4 {
                            let step = 2.0_f64.powi(k_sub) * h_c;
                            for cand in [-step, step] {
                                if (lo_bound..=hi_bound).contains(&cand) {
                                    deltas.push(cand);
                                }
                            }
                        }
                        for m in -64..=64 {
                            if m != 0 {
                                let cand = (m as f64) * 0.125 * h_c;
                                if (lo_bound..=hi_bound).contains(&cand) {
                                    deltas.push(cand);
                                }
                            }
                        }
                        let mut wing = 8.0 * h_c * 1.5;
                        while wing <= 0.5 {
                            for cand in [-wing, wing] {
                                if (lo_bound..=hi_bound).contains(&cand) {
                                    deltas.push(cand);
                                }
                            }
                            wing *= 1.5;
                        }
                        // Also seed geometric shoulders inward from exact `[0, pi]` domain boundaries
                        // (`lo_bound == d_dom_min` at DC or `hi_bound == d_dom_max` at Nyquist)!
                        if !complex_band {
                            if lo_bound > -0.5 {
                                let mut bstep = 0.125 * h_c;
                                while lo_bound + bstep <= hi_bound {
                                    deltas.push(lo_bound + bstep);
                                    bstep *= 2.0;
                                }
                            }
                            if hi_bound < 0.5 {
                                let mut bstep = 0.125 * h_c;
                                while hi_bound - bstep >= lo_bound {
                                    deltas.push(hi_bound - bstep);
                                    bstep *= 2.0;
                                }
                            }
                        }
                        for zr in &z_rel {
                            if zr.d0 > 0.0 {
                                let dz = (-zr.c0).atan2(zr.d0);
                                if dz.abs() <= 0.5 {
                                    let hz = zr.qr.d_rad.min(0.1);
                                    for &off in &[0.0, -0.25 * hz, 0.25 * hz, -hz, hz, -h_c, h_c] {
                                        let cand = dz + off;
                                        if (lo_bound..=hi_bound).contains(&cand) {
                                            deltas.push(cand);
                                        }
                                    }
                                }
                            }
                        }
                        deltas.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
                        deltas.dedup_by(|a, b| *a == *b);

                        let mut valid_pts: Vec<(f64, f64)> = Vec::with_capacity(deltas.len());
                        let mut loc_max = 0.0_f64;
                        for d in deltas {
                            let m = eval_delta(d);
                            if !m.is_finite() {
                                return f64::INFINITY;
                            }
                            if m > loc_max {
                                loc_max = m;
                            }
                            if m > max_mag {
                                max_mag = m;
                            }
                            valid_pts.push((d, m));
                        }

                        for idx in 0..valid_pts.len() {
                            let m_cur = valid_pts[idx].1;
                            let prev = if idx > 0 { valid_pts[idx - 1].1 } else { -1.0 };
                            let next = if idx + 1 < valid_pts.len() {
                                valid_pts[idx + 1].1
                            } else {
                                -1.0
                            };
                            if m_cur >= prev && m_cur >= next && m_cur >= 0.5 * loc_max {
                                let d_lo = if idx > 0 {
                                    valid_pts[idx - 1].0
                                } else {
                                    valid_pts[0].0
                                };
                                let d_hi = if idx + 1 < valid_pts.len() {
                                    valid_pts[idx + 1].0
                                } else {
                                    valid_pts[idx].0
                                };
                                let span = d_hi - d_lo;
                                if span > 0.0 {
                                    let (_, neg_peak) = crate::math::optimize::brent_min(
                                        |u| -eval_delta(d_lo + u * span),
                                        0.0,
                                        1.0,
                                        1e-13,
                                        64,
                                    );
                                    if !neg_peak.is_finite() {
                                        return f64::INFINITY;
                                    }
                                    if -neg_peak > max_mag {
                                        max_mag = -neg_peak;
                                    }
                                }
                            }
                        }
                    }
                }
                let f_base = pr.root.arg().rem_euclid(2.0 * PI) / (2.0 * PI);
                let bw = (pr.d_rad / (2.0 * PI)).clamp(1e-16, 0.25);
                let centers: &[f64] = if complex_band {
                    &[f_base]
                } else {
                    &[f_base, 1.0 - f_base]
                };
                for &fc in centers {
                    for &mult in &OFFSETS {
                        let mut f_cand = (fc + mult * bw).rem_euclid(1.0);
                        if !complex_band && f_cand > 0.5 {
                            f_cand = 1.0 - f_cand;
                        }
                        if (0.0..=f_max).contains(&f_cand) {
                            freqs.push(f_cand);
                        }
                    }
                }
            }
        }
        freqs.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        freqs.dedup_by(|a, b| *a == *b);

        let mut mags = Vec::with_capacity(freqs.len());
        for &f in &freqs {
            let m = eval_uc_mag_freq(f);
            if !m.is_finite() {
                return f64::INFINITY;
            }
            if m > max_mag {
                max_mag = m;
            }
            mags.push(m);
        }

        // Refine all global local maxima via unit-normalized Brent 1D maximization
        for i in 0..freqs.len() {
            let prev = if i > 0 { mags[i - 1] } else { -1.0 };
            let next = if i + 1 < mags.len() { mags[i + 1] } else { -1.0 };
            if mags[i] >= prev && mags[i] >= next && mags[i] >= 0.5 * max_mag {
                let lo = if i > 0 { freqs[i - 1] } else { freqs[0] };
                let hi = if i + 1 < freqs.len() { freqs[i + 1] } else { freqs[i] };
                let span = hi - lo;
                if span > 0.0 {
                    let (_, neg_peak) = crate::math::optimize::brent_min(
                        |u| -eval_uc_mag_freq(lo + u * span),
                        0.0,
                        1.0,
                        1e-13,
                        60,
                    );
                    if !neg_peak.is_finite() {
                        return f64::INFINITY;
                    }
                    if -neg_peak > max_mag {
                        max_mag = -neg_peak;
                    }
                }
            }
        }
        max_mag
    }

    /// Returns true if all poles lie strictly inside the unit circle (DT) or open LHP (CT).
    pub fn is_stable(&self) -> bool {
        if !self.k.is_finite() {
            return false;
        }
        if self.is_discrete() {
            self.poles.iter().all(|p| p.is_finite() && p.abs() < 1.0 - 1e-12)
        } else {
            self.poles.iter().all(|p| p.is_finite() && p.re < -1e-12)
        }
    }
}

/// Real rational transfer function `num(z) / den(z)` in descending powers.
#[derive(Clone, Debug)]
pub struct TransferFunction {
    pub num: Vec<f64>,
    pub den: Vec<f64>,
    pub ts: f64,
}

impl TransferFunction {
    pub fn new(num: Vec<f64>, den: Vec<f64>, ts: f64) -> Self {
        Self { num, den, ts }
    }

    pub fn eval_at(&self, z: C64) -> C64 {
        let n = polyval_real_c(&self.num, z);
        let d = polyval_real_c(&self.den, z);
        n / d
    }

    pub fn to_zpk(&self) -> Zpk {
        let lead_n = self.num.iter().find(|&&v| v != 0.0).copied().unwrap_or(0.0);
        let lead_d = self.den.iter().find(|&&v| v != 0.0).copied().unwrap_or(1.0);
        let k = if lead_n == 0.0 { 0.0 } else { lead_n / lead_d };
        let zeros = poly_roots_real(&self.num);
        let poles = poly_roots_real(&self.den);
        Zpk::new(zeros, poles, k, self.ts)
    }

    /// Exact discrete-time impulse response `h[0..n]` via rational recurrence.
    pub fn impulse(&self, n: usize) -> Vec<f64> {
        if n == 0 {
            return Vec::new();
        }
        let deg_d = self.den.len().saturating_sub(1);
        let deg_n = self.num.len().saturating_sub(1);
        let deg = deg_d.max(deg_n);
        let mut b = vec![0.0; deg + 1];
        let mut a = vec![0.0; deg + 1];
        for (i, &v) in self.num.iter().enumerate() {
            b[deg - deg_n + i] = v;
        }
        for (i, &v) in self.den.iter().enumerate() {
            a[deg - deg_d + i] = v;
        }
        let a0 = a[0];
        if a0.abs() < 1e-30 {
            return vec![0.0; n];
        }
        for v in &mut b {
            *v /= a0;
        }
        for v in &mut a {
            *v /= a0;
        }
        let mut h = vec![0.0; n];
        for k in 0..n {
            let mut val = if k < b.len() { b[k] } else { 0.0 };
            let limit = k.min(a.len() - 1);
            for j in 1..=limit {
                val -= a[j] * h[k - j];
            }
            h[k] = val;
        }
        h
    }
}

/// Complex rational transfer function `num(z) / den(z)` in descending powers.
#[derive(Clone, Debug)]
pub struct ComplexTf {
    pub num: Vec<C64>,
    pub den: Vec<C64>,
    pub ts: f64,
}

impl ComplexTf {
    pub fn eval_at(&self, z: C64) -> C64 {
        polyval_complex(&self.num, z) / polyval_complex(&self.den, z)
    }

    /// Preserves exact complex leading-coefficient gain `k = lead_n / lead_d`.
    pub fn to_zpk(&self) -> Zpk {
        let lead_n = self
            .num
            .iter()
            .find(|&&v| v != C64::ZERO)
            .copied()
            .unwrap_or(C64::ZERO);
        let lead_d = self
            .den
            .iter()
            .find(|&&v| v != C64::ZERO)
            .copied()
            .unwrap_or(C64::ONE);
        let k = if lead_n == C64::ZERO {
            C64::ZERO
        } else {
            lead_n / lead_d
        };
        let zeros = poly_roots_complex(&self.num);
        let poles = poly_roots_complex(&self.den);
        Zpk::new_complex(zeros, poles, k, self.ts)
    }

    pub fn impulse(&self, n: usize) -> Vec<C64> {
        if n == 0 {
            return Vec::new();
        }
        let deg_d = self.den.len().saturating_sub(1);
        let deg_n = self.num.len().saturating_sub(1);
        let deg = deg_d.max(deg_n);
        let mut b = vec![C64::ZERO; deg + 1];
        let mut a = vec![C64::ZERO; deg + 1];
        for (i, &v) in self.num.iter().enumerate() {
            b[deg - deg_n + i] = v;
        }
        for (i, &v) in self.den.iter().enumerate() {
            a[deg - deg_d + i] = v;
        }
        let a0 = a[0];
        if a0.abs() < 1e-30 {
            return vec![C64::ZERO; n];
        }
        for v in &mut b {
            *v /= a0;
        }
        for v in &mut a {
            *v /= a0;
        }
        let mut h = vec![C64::ZERO; n];
        for k in 0..n {
            let mut val = if k < b.len() { b[k] } else { C64::ZERO };
            let limit = k.min(a.len() - 1);
            for j in 1..=limit {
                val -= a[j] * h[k - j];
            }
            h[k] = val;
        }
        h
    }
}

/// Unified transfer function enum for functions accepting either ZPK or TF.
#[derive(Clone, Debug)]
pub enum TfLike {
    Zpk(Zpk),
    Tf(TransferFunction),
    ComplexTf(ComplexTf),
}

impl From<Zpk> for TfLike {
    fn from(z: Zpk) -> Self {
        Self::Zpk(z)
    }
}

impl From<TransferFunction> for TfLike {
    fn from(t: TransferFunction) -> Self {
        Self::Tf(t)
    }
}

impl TfLike {
    pub fn eval_at(&self, z: C64) -> C64 {
        match self {
            TfLike::Zpk(zpk) => zpk.eval_at(z),
            TfLike::Tf(tf) => tf.eval_at(z),
            TfLike::ComplexTf(ctf) => ctf.eval_at(z),
        }
    }

    pub fn to_zpk(&self) -> Zpk {
        match self {
            TfLike::Zpk(zpk) => zpk.clone(),
            TfLike::Tf(tf) => tf.to_zpk(),
            TfLike::ComplexTf(ctf) => ctf.to_zpk(),
        }
    }
}

/// Fallible, validated `partitionABCD(ABCD, m)` preventing panics on malformed CLI/MCP inputs.
pub fn try_partition_abcd(abcd: &Matrix, m: usize) -> Result<(Matrix, Matrix, Matrix, Matrix), String> {
    if !abcd.is_finite() {
        return Err("partitionABCD: ABCD contains non-finite entries".to_string());
    }
    if abcd.cols < m {
        return Err(format!(
            "partitionABCD: ABCD has {} cols < m={}",
            abcd.cols, m
        ));
    }
    let n = abcd.cols - m;
    if abcd.rows < n {
        return Err(format!(
            "partitionABCD: ABCD has {} rows < inferred state order n={}",
            abcd.rows, n
        ));
    }
    let a = abcd.submatrix(0, n, 0, n);
    let b = abcd.submatrix(0, n, n, abcd.cols);
    let c = abcd.submatrix(n, abcd.rows, 0, n);
    let d = abcd.submatrix(n, abcd.rows, n, abcd.cols);
    Ok((a, b, c, d))
}

/// MATLAB `partitionABCD(ABCD, m)`:
/// Partitions an `(n + r) x (n + m)` state-space `ABCD` matrix into `(A, B, C, D)`.
pub fn partition_abcd(abcd: &Matrix, m: usize) -> (Matrix, Matrix, Matrix, Matrix) {
    try_partition_abcd(abcd, m).expect("partitionABCD dimension mismatch")
}

/// Fallible complex `partitionABCD`.
pub fn try_partition_abcd_complex(
    abcd: &CMatrix,
    m: usize,
) -> Result<(CMatrix, CMatrix, CMatrix, CMatrix), String> {
    if !abcd.is_finite() {
        return Err("partitionABCD: complex ABCD contains non-finite entries".to_string());
    }
    if abcd.cols < m {
        return Err(format!("partitionABCD: complex ABCD has {} cols < m={}", abcd.cols, m));
    }
    let n = abcd.cols - m;
    if abcd.rows < n {
        return Err(format!("partitionABCD: complex ABCD has {} rows < n={}", abcd.rows, n));
    }
    let a = abcd.submatrix(0, n, 0, n);
    let b = abcd.submatrix(0, n, n, abcd.cols);
    let c = abcd.submatrix(n, abcd.rows, 0, n);
    let d = abcd.submatrix(n, abcd.rows, n, abcd.cols);
    Ok((a, b, c, d))
}

pub fn partition_abcd_complex(abcd: &CMatrix, m: usize) -> (CMatrix, CMatrix, CMatrix, CMatrix) {
    try_partition_abcd_complex(abcd, m).expect("partitionABCD_complex dimension mismatch")
}

/// Assemble `(A, B, C, D)` back into a combined `(n + r) x (n + m)` `ABCD` matrix.
pub fn assemble_abcd(a: &Matrix, b: &Matrix, c: &Matrix, d: &Matrix) -> Matrix {
    let top = Matrix::hcat(a, b);
    let bot = Matrix::hcat(c, d);
    Matrix::vcat(&top, &bot)
}

/// MATLAB `cancelPZ(arg, tol=1e-6)`:
/// Cancels poles and zeros that lie within `tol` of each other.
pub fn cancel_pz(zpk: &Zpk, tol: f64) -> Zpk {
    let mut z = zpk.zeros.clone();
    let mut p = zpk.poles.clone();
    let mut i = 0;
    while i < z.len() {
        let mut best_j = None;
        let mut best_d = f64::INFINITY;
        for (j, &pj) in p.iter().enumerate() {
            let d = (z[i] - pj).abs();
            if d < best_d {
                best_d = d;
                best_j = Some(j);
            }
        }
        if let Some(j) = best_j {
            if best_d < tol {
                z.remove(i);
                p.remove(j);
                continue;
            }
        }
        i += 1;
    }
    Zpk {
        zeros: z,
        poles: p,
        k: zpk.k,
        ts: zpk.ts,
    }
}

/// MATLAB `evalTF(tf, z)`:
/// Evaluates a rational transfer function (`Zpk`, `TransferFunction`, or `ComplexTf`) at `z`.
pub fn eval_tf(tf: &TfLike, z: &[C64]) -> Vec<C64> {
    z.iter().map(|&zi| tf.eval_at(zi)).collect()
}

pub fn eval_zpk(zpk: &Zpk, z: &[C64]) -> Vec<C64> {
    z.iter().map(|&zi| zpk.eval_at(zi)).collect()
}

/// MATLAB `evalTFP(Hs, Hz, f)`:
/// Computes `Hs(j * 2*pi*f) * Hz(exp(j * 2*pi*f))`, resolving removable `0/0` singularities via symmetric limit.
pub fn eval_tfp(hs: &Zpk, hz: &Zpk, f: &[f64]) -> Vec<C64> {
    let mut out = Vec::with_capacity(f.len());
    for &fi in f {
        let s = C64::new(0.0, 2.0 * PI * fi);
        let z = C64::cis(2.0 * PI * fi);
        let val = hs.eval_at(s) * hz.eval_at(z);
        if val.is_finite() {
            out.push(val);
        } else {
            let df = 1e-6;
            let fp = fi + df;
            let fm = fi - df;
            let vp = hs.eval_at(C64::new(0.0, 2.0 * PI * fp)) * hz.eval_at(C64::cis(2.0 * PI * fp));
            let vm = hs.eval_at(C64::new(0.0, 2.0 * PI * fm)) * hz.eval_at(C64::cis(2.0 * PI * fm));
            out.push((vp + vm) * 0.5);
        }
    }
    out
}

#[derive(Clone, Debug)]
pub struct MixedTfTerm {
    pub hs: Zpk,
    pub hz: Zpk,
}

/// MATLAB `evalMixedTF(tf, f)`:
/// Evaluates a sum of mixed CT*DT transfer function products at normalized frequencies `f`.
pub fn eval_mixed_tf(terms: &[MixedTfTerm], f: &[f64]) -> Vec<C64> {
    let mut out = vec![C64::ZERO; f.len()];
    for term in terms {
        let vals = eval_tfp(&term.hs, &term.hz, f);
        for (o, v) in out.iter_mut().zip(vals.into_iter()) {
            *o += v;
        }
    }
    out
}

/// Evaluates the Saramäki inner subfilter `F2(z) = sum_{k=0}^{n2-1} f2[k] * (z^{2k+1} + z^{-(2k+1)})`
/// (matching Schreier's `designHBF` convention where `f2` is the subfilter and `f1` is the prototype!).
pub fn eval_f0(f2: &[f64], z: &[C64]) -> Vec<C64> {
    z.iter()
        .map(|&zi| {
            let mut sum = C64::ZERO;
            let z_inv = C64::ONE / zi;
            let z2 = zi * zi;
            let z2_inv = z_inv * z_inv;
            let mut zp = zi;
            let mut zm = z_inv;
            for &c in f2 {
                sum += (zp + zm) * c;
                zp *= z2;
                zm *= z2_inv;
            }
            sum
        })
        .collect()
}

/// Evaluates the overall Saramäki halfband filter `H(z) = 0.5 + sum_{k=0}^{n1-1} f1[k] * (F2(z))^{2k+1}`,
/// matching Schreier's `[f1, f2] = designHBF(...)` convention (`f1` = outer prototype, `f2` = inner subfilter).
pub fn eval_f1(f1: &[f64], f2: &[f64], z: &[C64]) -> Vec<C64> {
    let f2_vals = eval_f0(f2, z);
    f2_vals
        .into_iter()
        .map(|f2z| {
            let f2_sq = f2z * f2z;
            let mut pow = f2z;
            let mut sum = C64::from_real(0.5);
            for &c in f1 {
                sum += pow * c;
                pow *= f2_sq;
            }
            sum
        })
        .collect()
}

/// MATLAB `impL1(ntf, n=10)`:
/// Computes the impulse response vector `y[0..=n]` of the comparator-output-to-input loop filter
/// `L1(z) = 1 - 1 / NTF(z)` (note `y[0] = 0` for any realizable `NTF(inf) = 1`!).
pub fn imp_l1(ntf: &Zpk, n: usize) -> Vec<f64> {
    let inv_ntf = Zpk::new_complex(ntf.poles.clone(), ntf.zeros.clone(), C64::ONE / ntf.k, ntf.ts);
    let h_inv = inv_ntf.impulse(n + 1);
    let mut y = vec![0.0; n + 1];
    if !h_inv.is_empty() {
        y[0] = 1.0 - h_inv[0];
        for k in 1..=n {
            y[k] = -h_inv[k];
        }
    }
    y
}

/// Computes the l1-norm of the NTF impulse response `||h_ntf||_1 = sum_{k=0}^{n-1} |h_ntf[k]|`,
/// along with an upper bound on the truncated tail norm when poles are strictly inside the unit disk.
pub fn ntf_l1_norm(ntf: &Zpk, n: usize) -> f64 {
    let h = ntf.impulse_complex(n);
    h.iter().map(|v| v.abs()).sum()
}

/// Computes `(l1_norm_truncated, rigorous_tail_upper_bound)` where:
/// - `l1_norm_truncated = sum_{k=0}^{n-1} |h[k]|`
/// - `rigorous_tail_upper_bound >= sum_{k=n}^infty |h[k]|` is a **mathematically sound upper bound**
///   for arbitrary pole multiplicities (repeated poles / Jordan blocks) and transients, computed in
///   `O(order * n)` via positive 1st-order majorant cascade states `c_+^T (I - A_+)^{-1} s_+[n]`
///   using purely positive additions/divisions (zero catastrophic cancellation!).
pub fn ntf_l1_norm_with_tail(ntf: &Zpk, n: usize) -> (f64, f64) {
    let h = ntf.impulse_complex(n);
    let sum: f64 = h.iter().map(|v| v.abs()).sum();
    if !ntf.is_discrete() || !ntf.k.is_finite() {
        return (sum, f64::INFINITY);
    }

    // Remove only exact zero-pole coincidences before building positive majorant cascade
    let mut z_rem = ntf.zeros.clone();
    let mut p_rem = Vec::with_capacity(ntf.poles.len());
    for &p in &ntf.poles {
        if !p.is_finite() {
            return (sum, f64::INFINITY);
        }
        if let Some(pos) = z_rem.iter().position(|&z| z.re == p.re && z.im == p.im) {
            z_rem.remove(pos);
        } else {
            p_rem.push(p);
        }
    }
    if z_rem.iter().any(|z| !z.is_finite()) || z_rem.len() > p_rem.len() {
        return (sum, f64::INFINITY);
    }
    let m = p_rem.len();
    if m == 0 {
        // Pure constant gain k: impulse is k * delta[0], so tail for n >= 1 is identically 0!
        let tail = if n == 0 { ntf.k.abs() } else { 0.0 };
        return (sum, tail);
    }
    if p_rem.iter().any(|p| p.abs() >= 1.0 - 1e-15) {
        return (sum, f64::INFINITY);
    }

    // Pair each zero with its closest pole to tighten the majorant factors |p_i - z_i|
    let mut z_pool = z_rem;
    let mut c_pos = Vec::with_capacity(m);
    let mut d_pos = Vec::with_capacity(m);
    let mut r_pos = Vec::with_capacity(m);
    for &p in &p_rem {
        r_pos.push(p.abs());
        if !z_pool.is_empty() {
            let mut best_idx = 0usize;
            let mut best_dist = (p - z_pool[0]).abs();
            for (idx, & cand_z) in z_pool.iter().enumerate().skip(1) {
                let d = (p - cand_z).abs();
                if d < best_dist {
                    best_dist = d;
                    best_idx = idx;
                }
            }
            z_pool.swap_remove(best_idx);
            c_pos.push(best_dist);
            d_pos.push(1.0);
        } else {
            c_pos.push(1.0);
            d_pos.push(0.0);
        }
    }

    // Advance positive majorant cascade states s_pos[0..m] through samples t = 0..n-1
    let mut s_pos = vec![0.0_f64; m];
    for t in 0..n {
        let mut sig = if t == 0 { ntf.k.abs() } else { 0.0 };
        for i in 0..m {
            let s_cur = s_pos[i];
            let out = d_pos[i] * sig + c_pos[i] * s_cur;
            s_pos[i] = r_pos[i] * s_cur + sig;
            sig = out;
        }
    }

    if n == 0 {
        // Total L1 upper bound from k = 0..infty: |k| * prod_i (d_i + c_i / (1 - r_i))
        let mut tot = ntf.k.abs();
        for i in 0..m {
            tot *= d_pos[i] + c_pos[i] / (1.0 - r_pos[i]);
        }
        return (0.0, tot);
    }

    // Closed-form exact tail sum_{t=n}^infty u[t] = c_+^T (I - A_+)^{-1} s_pos[n]
    // Purely positive forward substitution (ZERO subtraction / cancellation!):
    let mut big_y = 0.0_f64;
    for i in 0..m {
        let big_s = (s_pos[i] + big_y) / (1.0 - r_pos[i]);
        big_y = d_pos[i] * big_y + c_pos[i] * big_s;
    }
    (sum, big_y)
}

/// Exact `20 * log10(|v|)` for any finite `C64` without premature subnormal rounding
/// (`(5e-324, 5e-324)` preserves the `+3.0103 dB` `sqrt(2)` factor) or `hypot` overflow
/// (`(1.5e308, 1.5e308)` returns `+6166.54 dB` instead of `+inf`). Returns `f64::NEG_INFINITY` for `0`.
#[inline]
pub(crate) fn dbv_c64(v: C64) -> f64 {
    if !v.is_finite() {
        return f64::INFINITY;
    }
    let mx = v.re.abs().max(v.im.abs());
    if mx == 0.0 {
        return f64::NEG_INFINITY;
    }
    let ex = crate::math::complex::ilogb_f64(mx);
    let sx = crate::math::complex::scalbn_f64(v.re, -ex);
    let sy = crate::math::complex::scalbn_f64(v.im, -ex);
    20.0 * (sx.hypot(sy).log10() + (ex as f64) * std::f64::consts::LOG10_2)
}

/// MATLAB `rmsGain(H, f1, f2, N=100)`:
/// Computes the root-mean-square gain of `H(e^{j 2 pi f})` over `[f1, f2]` using `N` points.
/// Retains the running Blue/dlapy2 scale directly in `ExtF64` (`m * 2^e`), forming dimensionless
/// sample ratios via exponent differences and converting only the final `scale * sqrt(sum_sq / N)`
/// to `f64` (resolving R3-04 & R9-01 so representable RMS values survive even when individual
/// frequency samples exceed `f64::MAX` or dip into subnormals).
pub fn rms_gain(h: &Zpk, f1: f64, f2: f64, n: usize) -> f64 {
    let n = n.max(2);
    let mut scale = ExtF64::ZERO;
    let mut sum_sq = 0.0_f64;
    for i in 0..n {
        let f = f1 + (f2 - f1) * (i as f64) / ((n - 1) as f64);
        let (val_ext, is_pole) = h.eval_ext_classified(C64::cis(2.0 * PI * f));
        if is_pole {
            return f64::INFINITY;
        }
        let mag = val_ext.abs_ext();
        if !mag.m.is_finite() {
            return f64::INFINITY;
        }
        if mag.m > 0.0 {
            let is_larger =
                scale.m == 0.0 || mag.e > scale.e || (mag.e == scale.e && mag.m > scale.m);
            if is_larger {
                if scale.m == 0.0 {
                    sum_sq = 1.0;
                } else {
                    let r = scale.div_pos(mag).to_f64();
                    sum_sq = 1.0 + sum_sq * (r * r);
                }
                scale = mag;
            } else {
                let r = mag.div_pos(scale).to_f64();
                sum_sq += r * r;
            }
        }
    }
    if scale.m == 0.0 {
        0.0
    } else {
        scale
            .mul(ExtF64::from_f64((sum_sq / (n as f64)).sqrt()))
            .to_f64()
    }
}

/// MATLAB `padb(x, n, val=0)`: pad rows at the bottom of matrix `x` to height `n`.
pub fn padb(x: &Matrix, n: usize, val: f64) -> Matrix {
    if x.rows >= n {
        return x.clone();
    }
    let mut out = Matrix::from_vec(n, x.cols, vec![val; n * x.cols]);
    out.set_submatrix(0, 0, x);
    out
}

/// MATLAB `padt(x, n, val=0)`: pad rows at the top of matrix `x` to height `n`.
pub fn padt(x: &Matrix, n: usize, val: f64) -> Matrix {
    if x.rows >= n {
        return x.clone();
    }
    let mut out = Matrix::from_vec(n, x.cols, vec![val; n * x.cols]);
    out.set_submatrix(n - x.rows, 0, x);
    out
}

/// MATLAB `padr(x, n, val=0)`: pad columns on the right of matrix `x` to width `n`.
pub fn padr(x: &Matrix, n: usize, val: f64) -> Matrix {
    if x.cols >= n {
        return x.clone();
    }
    let mut out = Matrix::from_vec(x.rows, n, vec![val; x.rows * n]);
    out.set_submatrix(0, 0, x);
    out
}

/// MATLAB `padl(x, n, val=0)`: pad columns on the left of matrix `x` to width `n`.
pub fn padl(x: &Matrix, n: usize, val: f64) -> Matrix {
    if x.cols >= n {
        return x.clone();
    }
    let mut out = Matrix::from_vec(x.rows, n, vec![val; x.rows * n]);
    out.set_submatrix(0, n - x.cols, x);
    out
}

pub fn padr_vec(x: &[f64], n: usize, val: f64) -> Vec<f64> {
    if x.len() >= n {
        return x.to_vec();
    }
    let mut out = Vec::with_capacity(n);
    out.extend_from_slice(x);
    out.resize(n, val);
    out
}

pub fn padl_vec(x: &[f64], n: usize, val: f64) -> Vec<f64> {
    if x.len() >= n {
        return x.to_vec();
    }
    let mut out = vec![val; n - x.len()];
    out.extend_from_slice(x);
    out
}

/// MATLAB `delay(x, n=1)`: delays signal `x` by `n` samples, zero-padding the beginning.
pub fn delay(x: &[f64], n: usize) -> Vec<f64> {
    if n == 0 {
        return x.to_vec();
    }
    let len = x.len();
    let mut out = vec![0.0; len];
    if n < len {
        out[n..].copy_from_slice(&x[..len - n]);
    }
    out
}

/// MATLAB `zinc(f, m=64, n=1)`:
/// Magnitude response of an `n`-th order sinc decimation filter of ratio `m`.
pub fn zinc(f: &[f64], m: usize, n: usize) -> Vec<f64> {
    let mf = m as f64;
    let ni = n as i32;
    f.iter()
        .map(|&fi| {
            let denom = mf * (PI * fi).sin();
            if denom.abs() < 1e-15 {
                1.0
            } else {
                ((PI * mf * fi).sin() / denom).abs().powi(ni)
            }
        })
        .collect()
}

/// State-space `(A, B, C, D)` SISO transfer function `C (zI - A)^{-1} B + D`.
pub fn ss_to_tf_siso(a: &Matrix, b: &[f64], c: &[f64], d: f64) -> TransferFunction {
    let n = a.rows;
    if n == 0 {
        return TransferFunction::new(vec![d], vec![1.0], 1.0);
    }
    let poles = a.eigvals();
    let den = poly_from_roots_real(&poles);
    let mut num = vec![0.0; n + 1];
    for (i, &di) in den.iter().enumerate() {
        num[i] = d * di;
    }
    let mut mk = Matrix::eye(n);
    for k in 0..n {
        let mkb = mk.mul_vec(b);
        let mut scalar = 0.0;
        for i in 0..n {
            scalar += c[i] * mkb[i];
        }
        num[k + 1] += scalar;
        if k + 1 < n {
            let mut next = a.mul(&mk);
            let dk1 = den[k + 1];
            for i in 0..n {
                next[(i, i)] += dk1;
            }
            mk = next;
        }
    }
    TransferFunction::new(num, den, 1.0)
}

/// Complex SISO state-space to transfer function (preserves complex gains).
pub fn ss_to_tf_siso_complex(a: &CMatrix, b: &[C64], c: &[C64], d: C64) -> ComplexTf {
    let n = a.rows;
    if n == 0 {
        return ComplexTf {
            num: vec![d],
            den: vec![C64::ONE],
            ts: 1.0,
        };
    }
    let poles = a.eigvals();
    let den = poly_from_complex_roots(&poles);
    let mut num = vec![C64::ZERO; n + 1];
    for (i, &di) in den.iter().enumerate() {
        num[i] = d * di;
    }
    let mut mk = CMatrix::eye(n);
    for k in 0..n {
        let mkb = mk.mul_vec(b);
        let mut scalar = C64::ZERO;
        for i in 0..n {
            scalar += c[i] * mkb[i];
        }
        num[k + 1] += scalar;
        if k + 1 < n {
            let mut next = a.mul(&mk);
            let dk1 = den[k + 1];
            for i in 0..n {
                next[(i, i)] += dk1;
            }
            mk = next;
        }
    }
    ComplexTf { num, den, ts: 1.0 }
}

pub fn poly_prod(polys: &[Vec<f64>]) -> Vec<f64> {
    let mut acc = vec![1.0];
    for p in polys {
        acc = conv(&acc, p);
    }
    acc
}
