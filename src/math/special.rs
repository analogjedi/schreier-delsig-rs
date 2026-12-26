// SPDX-License-Identifier: MPL-2.0
//! Special functions, Gauss-Legendre quadrature, analog/digital filter prototypes,
//! and deterministic PRNG (Xoshiro256++) for reproducible behavioral simulations.

use crate::math::C64;
use std::f64::consts::{FRAC_2_SQRT_PI, PI};

/// High-precision error function `erf(x)` accurate to ~1e-15 across all real `x`.
///
/// Uses Taylor series for |x| < 1.2 and Lentz continued fraction for `erfc(|x|)` otherwise.
pub fn erf(x: f64) -> f64 {
    if x.is_nan() {
        return f64::NAN;
    }
    if x == 0.0 {
        return 0.0;
    }
    let sign = x.signum();
    let ax = x.abs();
    if ax > 6.5 {
        return sign;
    }
    if ax < 1.5 {
        // Power series: erf(x) = (2/sqrt(pi)) * sum_{n=0}^inf (-1)^n x^(2n+1) / (n! (2n+1))
        let x2 = ax * ax;
        let mut term = ax;
        let mut sum = ax;
        for n in 1..60 {
            term *= -x2 / (n as f64);
            let add = term / (2 * n + 1) as f64;
            sum += add;
            if add.abs() <= sum.abs() * 1e-16 {
                break;
            }
        }
        sign * (FRAC_2_SQRT_PI * sum)
    } else {
        sign * (1.0 - erfc_pos(ax))
    }
}

/// Complementary error function `erfc(x) = 1 - erf(x)` with full precision even in tails.
pub fn erfc(x: f64) -> f64 {
    if x.is_nan() {
        return f64::NAN;
    }
    if x < -1.5 {
        2.0 - erfc_pos(-x)
    } else if x < 1.5 {
        1.0 - erf(x)
    } else {
        erfc_pos(x)
    }
}

fn erfc_pos(x: f64) -> f64 {
    if x > 27.0 {
        return 0.0;
    }
    // Continued fraction for erfc(x) = (e^{-x^2}/sqrt(pi)) * (1 / (x + (1/2)/(x + 1/(x + (3/2)/(x + ...)))))
    // Modified Lentz's method.
    let tiny = 1e-300;
    let mut b = x;
    let mut c = 1.0 / tiny;
    let mut d = 1.0 / b;
    let mut h = d;
    for i in 1..200 {
        let a = 0.5 * (i as f64);
        b = x;
        d = b + a * d;
        if d.abs() < tiny {
            d = tiny;
        }
        c = b + a / c;
        if c.abs() < tiny {
            c = tiny;
        }
        d = 1.0 / d;
        let del = d * c;
        h *= del;
        if (del - 1.0).abs() < 1e-15 {
            break;
        }
    }
    ((-x * x).exp() / PI.sqrt()) * h
}

/// Inverse error function `erfinv(y)` for `y in (-1, 1)` to ~1e-15 using Halley refinement.
pub fn erfinv(y: f64) -> f64 {
    if y <= -1.0 {
        return f64::NEG_INFINITY;
    }
    if y >= 1.0 {
        return f64::INFINITY;
    }
    if y == 0.0 {
        return 0.0;
    }
    // Winitzki initial approximation
    let a = 0.147;
    let ln_term = (1.0 - y * y).ln();
    let t = 2.0 / (PI * a) + 0.5 * ln_term;
    let mut x = y.signum() * ((t * t - ln_term / a).sqrt() - t).sqrt();
    // 4 steps of Halley's method achieve full IEEE-754 precision
    for _ in 0..5 {
        let err = erf(x) - y;
        let deriv = FRAC_2_SQRT_PI * (-x * x).exp();
        let u = err / deriv;
        x -= u / (1.0 + x * u);
    }
    x
}

/// Computes `n`-point Gauss-Legendre quadrature nodes `x_i in (-1, 1)` and weights `w_i`
/// such that `\int_{-1}^{1} f(x) dx \approx \sum w_i f(x_i)` is exact for polynomials up to degree `2n - 1`.
pub fn gauss_legendre(n: usize) -> (Vec<f64>, Vec<f64>) {
    assert!(n >= 1);
    let mut nodes = vec![0.0; n];
    let mut weights = vec![0.0; n];
    let m = (n + 1) / 2;
    for i in 0..m {
        // Initial Chebyshev-like guess for root of P_n(x)
        let mut z = (PI * ((i as f64) + 0.75) / ((n as f64) + 0.5)).cos();
        let mut pp = 0.0;
        for _ in 0..50 {
            let mut p1 = 1.0;
            let mut p2 = 0.0;
            for j in 1..=n {
                let p3 = p2;
                p2 = p1;
                p1 = ((2 * j - 1) as f64 * z * p2 - ((j - 1) as f64) * p3) / (j as f64);
            }
            pp = (n as f64) * (z * p1 - p2) / (z * z - 1.0);
            let z1 = z;
            z = z1 - p1 / pp;
            if (z - z1).abs() < 1e-15 {
                break;
            }
        }
        nodes[i] = -z;
        nodes[n - 1 - i] = z;
        let w = 2.0 / ((1.0 - z * z) * pp * pp);
        weights[i] = w;
        weights[n - 1 - i] = w;
    }
    (nodes, weights)
}

/// Composite 16-point Gauss-Legendre integration over `[a, b]` using `panels` equal subintervals.
pub fn integrate_gl<F: Fn(f64) -> f64>(f: F, a: f64, b: f64, panels: usize) -> f64 {
    let panels = panels.max(1);
    let (nodes, weights) = gauss_legendre(16);
    let h = (b - a) / (panels as f64);
    let mut total = 0.0;
    for p in 0..panels {
        let x0 = a + (p as f64) * h;
        let x1 = x0 + h;
        let mid = 0.5 * (x0 + x1);
        let half = 0.5 * (x1 - x0);
        let mut s = 0.0;
        for (&xi, &wi) in nodes.iter().zip(weights.iter()) {
            s += wi * f(mid + half * xi);
        }
        total += half * s;
    }
    total
}

/// Digital lowpass Butterworth filter poles (in z-plane) for given `order` and normalized cutoff
/// `wn` in `(0, 1)` where `1.0` corresponds to Nyquist ($f_s / 2$), matching MATLAB `butter(order, wn)`.
///
/// Returns `(zeros, poles, gain)` of the digital lowpass Butterworth filter.
pub fn butter_lowpass_zpk(order: usize, wn: f64) -> (Vec<C64>, Vec<C64>, f64) {
    assert!(order >= 1);
    let wn = wn.clamp(1e-9, 1.0 - 1e-9);
    // Pre-warp analog cutoff frequency for bilinear transform with fs = 2
    let wc = (PI * wn / 2.0).tan() * 2.0;
    // Analog prototype poles on left half-plane circle of radius wc
    let mut ap = Vec::with_capacity(order);
    for k in 0..order {
        let angle = PI * (2 * k + 1 + order) as f64 / (2 * order) as f64;
        ap.push(C64::from_polar(wc, angle));
    }
    bilinear_zpk(&[], &ap, wc.powi(order as i32), 1.0)
}

/// Digital highpass Butterworth filter matching MATLAB `butter(order, wn, 'high')`.
pub fn butter_highpass_zpk(order: usize, wn: f64) -> (Vec<C64>, Vec<C64>, f64) {
    assert!(order >= 1);
    let wn = wn.clamp(1e-9, 1.0 - 1e-9);
    let wc = (PI * wn / 2.0).tan() * 2.0;
    let mut az = vec![C64::ZERO; order];
    let mut ap = Vec::with_capacity(order);
    for k in 0..order {
        let angle = PI * (2 * k + 1 + order) as f64 / (2 * order) as f64;
        // LP->HP transformation: s -> wc / s_proto
        let p_proto = C64::from_polar(1.0, angle);
        ap.push(C64::from_real(wc) / p_proto);
    }
    let _ = &mut az;
    bilinear_zpk(&az, &ap, 1.0, 1.0)
}

/// Digital bandstop Butterworth filter matching MATLAB `butter(n, [w1, w2], 'stop')` (total order 2n).
pub fn butter_bandstop_zpk(order_half: usize, w1: f64, w2: f64) -> (Vec<C64>, Vec<C64>, f64) {
    assert!(order_half >= 1);
    let w1 = w1.clamp(1e-9, 1.0 - 1e-9);
    let w2 = w2.clamp(w1 + 1e-9, 1.0 - 1e-9);
    let wa1 = 2.0 * (PI * w1 / 2.0).tan();
    let wa2 = 2.0 * (PI * w2 / 2.0).tan();
    let bw = wa2 - wa1;
    let w0 = (wa1 * wa2).sqrt();

    let mut az = Vec::with_capacity(2 * order_half);
    let mut ap = Vec::with_capacity(2 * order_half);
    for k in 0..order_half {
        let angle = PI * (2 * k + 1 + order_half) as f64 / (2 * order_half) as f64;
        let p_lp = C64::from_polar(1.0, angle);
        // LP -> BS: s^2 - (bw/p_lp)*s + w0^2 = 0
        let b = C64::from_real(bw) / p_lp;
        let disc = (b * b - C64::from_real(4.0 * w0 * w0)).sqrt();
        ap.push((b + disc) * 0.5);
        ap.push((b - disc) * 0.5);
        az.push(C64::new(0.0, w0));
        az.push(C64::new(0.0, -w0));
    }
    bilinear_zpk(&az, &ap, 1.0, 1.0)
}

/// Digital Chebyshev Type II (inverse Chebyshev) highpass/bandstop prototype helper.
/// Matches MATLAB `cheby2(n, rs, wn, 'high')` where `rs` is stopband attenuation in dB.
pub fn cheby2_highpass_zpk(order: usize, rs_db: f64, wn: f64) -> (Vec<C64>, Vec<C64>, f64) {
    assert!(order >= 1);
    let wn = wn.clamp(1e-9, 1.0 - 1e-9);
    let wc = 2.0 * (PI * wn / 2.0).tan();
    let eps = 1.0 / (10.0_f64.powf(0.1 * rs_db) - 1.0).sqrt();
    let mu = (1.0 / eps).asinh() / (order as f64);

    let mut az = Vec::new();
    let mut ap = Vec::with_capacity(order);
    for k in 0..order {
        let theta = PI * (2 * k + 1) as f64 / (2 * order) as f64;
        let p_c1 = C64::new(-mu.sinh() * theta.sin(), mu.cosh() * theta.cos());
        // Chebyshev Type II LP prototype poles are 1 / p_c1; LP->HP maps s -> wc / s, so poles = wc * p_c1!
        ap.push(p_c1 * wc);
        let c = theta.cos();
        if c.abs() > 1e-13 {
            // Type II LP zeros at j / cos(theta); LP->HP maps to -j * wc * cos(theta)
            az.push(C64::new(0.0, -wc * c));
        } else {
            // Odd order zero at infinity maps to s = 0 in HP
            az.push(C64::ZERO);
        }
    }
    // Compute gain so |H(j*inf)| = 1
    let (dz, dp, _) = bilinear_zpk(&az, &ap, 1.0, 1.0);
    // Normalize gain at z = -1 (Nyquist) for HP
    let mut num = C64::ONE;
    let mut den = C64::ONE;
    for &z in &dz {
        num *= C64::from_real(-1.0) - z;
    }
    for &p in &dp {
        den *= C64::from_real(-1.0) - p;
    }
    let k = (den / num).norm();
    (dz, dp, k)
}

/// Bilinear transformation of analog ZPK `(z, p, k)` to digital ZPK with sample rate `fs`
/// (standard bilinear uses `s = 2 * fs * (z - 1) / (z + 1)`).
pub fn bilinear_zpk(z: &[C64], p: &[C64], k: f64, fs: f64) -> (Vec<C64>, Vec<C64>, f64) {
    let fs2 = 2.0 * fs;
    let mut dz = Vec::with_capacity(p.len().max(z.len()));
    let mut dp = Vec::with_capacity(p.len());

    let mut num_scale = C64::ONE;
    let mut den_scale = C64::ONE;

    for &zi in z {
        dz.push((C64::from_real(fs2) + zi) / (C64::from_real(fs2) - zi));
        num_scale *= C64::from_real(fs2) - zi;
    }
    for &pi in p {
        dp.push((C64::from_real(fs2) + pi) / (C64::from_real(fs2) - pi));
        den_scale *= C64::from_real(fs2) - pi;
    }
    // Any excess poles add digital zeros at z = -1
    if p.len() > z.len() {
        for _ in 0..(p.len() - z.len()) {
            dz.push(C64::from_real(-1.0));
        }
    }
    let kd = k * (num_scale / den_scale).re;
    (dz, dp, kd)
}

/// Fast deterministic Xoshiro256++ PRNG for reproducible dither and Monte Carlo tests.
#[derive(Clone, Debug)]
pub struct Rng {
    s: [u64; 4],
}

impl Rng {
    pub fn from_seed(mut seed: u64) -> Self {
        let mut s = [0u64; 4];
        for slot in &mut s {
            seed = seed.wrapping_add(0x9e3779b97f4a7c15);
            let mut z = seed;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
            *slot = z ^ (z >> 31);
        }
        Self { s }
    }

    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        let result = (self.s[0].wrapping_add(self.s[3]))
            .rotate_left(23)
            .wrapping_add(self.s[0]);
        let t = self.s[1] << 17;
        self.s[2] ^= self.s[0];
        self.s[3] ^= self.s[1];
        self.s[1] ^= self.s[2];
        self.s[0] ^= self.s[3];
        self.s[2] ^= t;
        self.s[3] = self.s[3].rotate_left(45);
        result
    }

    /// Uniform random number in `[0, 1)`.
    #[inline]
    pub fn uniform(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
    }

    /// Uniform random number in `[-1, 1)`.
    #[inline]
    pub fn uniform_bipolar(&mut self) -> f64 {
        2.0 * self.uniform() - 1.0
    }

    /// Standard normal N(0, 1) via Box-Muller transform.
    #[inline]
    pub fn normal(&mut self) -> f64 {
        let u1 = self.uniform().max(1e-15);
        let u2 = self.uniform();
        (-2.0 * u1.ln()).sqrt() * (2.0 * PI * u2).cos()
    }
}
