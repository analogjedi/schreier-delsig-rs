// SPDX-License-Identifier: MPL-2.0
//! High-speed, high-accuracy FFT / IFFT supporting arbitrary lengths `N`:
//! - In-place iterative radix-2 Cooley-Tukey for power-of-two lengths (standard EDA spectral sizes)
//! - Bluestein chirp-z transform for arbitrary non-power-of-two lengths (O(N log N), ~1e-15 accuracy)

use crate::math::C64;
use std::f64::consts::PI;

/// Forward discrete Fourier transform (matches MATLAB `fft(x)`).
pub fn fft(input: &[C64]) -> Vec<C64> {
    let n = input.len();
    if n <= 1 {
        return input.to_vec();
    }
    if n.is_power_of_two() {
        let mut buf = input.to_vec();
        fft_radix2_inplace(&mut buf, false);
        buf
    } else {
        fft_bluestein(input, false)
    }
}

/// Inverse discrete Fourier transform (matches MATLAB `ifft(x)`).
pub fn ifft(input: &[C64]) -> Vec<C64> {
    let n = input.len();
    if n <= 1 {
        return input.to_vec();
    }
    if n.is_power_of_two() {
        let mut buf = input.to_vec();
        fft_radix2_inplace(&mut buf, true);
        let inv_n = 1.0 / (n as f64);
        for v in &mut buf {
            *v *= inv_n;
        }
        buf
    } else {
        let mut buf = fft_bluestein(input, true);
        let inv_n = 1.0 / (n as f64);
        for v in &mut buf {
            *v *= inv_n;
        }
        buf
    }
}

/// Forward FFT of a real-valued slice (matches MATLAB `fft(x)`).
pub fn fft_real(input: &[f64]) -> Vec<C64> {
    let n = input.len();
    if n == 0 {
        return Vec::new();
    }
    let mut buf: Vec<C64> = input.iter().map(|&x| C64::from_real(x)).collect();
    if n.is_power_of_two() {
        fft_radix2_inplace(&mut buf, false);
        buf
    } else {
        fft_bluestein(&buf, false)
    }
}

/// In-place radix-2 Cooley-Tukey FFT (`n` must be a power of 2).
/// Does NOT divide by `n` on inverse.
pub fn fft_radix2_inplace(buf: &mut [C64], inverse: bool) {
    let n = buf.len();
    debug_assert!(n.is_power_of_two());
    if n <= 1 {
        return;
    }

    // Bit-reversal permutation
    let mut j = 0usize;
    for i in 1..n {
        let mut bit = n >> 1;
        while j & bit != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j ^= bit;
        if i < j {
            buf.swap(i, j);
        }
    }

    let sign = if inverse { 1.0 } else { -1.0 };
    let mut len = 2usize;
    while len <= n {
        let half = len >> 1;
        let ang = sign * (2.0 * PI) / (len as f64);
        // Precompute twiddle factors for this stage to preserve full f64 accuracy
        // (avoids recursive phase drift for large N like 2^18).
        let twiddles: Vec<C64> = (0..half).map(|k| C64::cis(ang * (k as f64))).collect();

        for chunk in buf.chunks_exact_mut(len) {
            let (left, right) = chunk.split_at_mut(half);
            for k in 0..half {
                let u = left[k];
                let v = right[k] * twiddles[k];
                left[k] = u + v;
                right[k] = u - v;
            }
        }
        len <<= 1;
    }
}

/// Bluestein's algorithm for arbitrary-length FFT in O(N log N) time.
fn fft_bluestein(input: &[C64], inverse: bool) -> Vec<C64> {
    let n = input.len();
    let m = (2 * n - 1).next_power_of_two();
    let sign = if inverse { 1.0 } else { -1.0 };

    // Chirp sequence: w[k] = exp(sign * j * pi * k^2 / n)
    let mut chirp = Vec::with_capacity(n);
    for k in 0..n {
        let k2_mod = ((k as u128 * k as u128) % (2 * n as u128)) as f64;
        let angle = sign * PI * k2_mod / (n as f64);
        chirp.push(C64::cis(angle));
    }

    let mut a = vec![C64::ZERO; m];
    for k in 0..n {
        a[k] = input[k] * chirp[k];
    }

    let mut b = vec![C64::ZERO; m];
    b[0] = chirp[0].conj();
    for k in 1..n {
        let c = chirp[k].conj();
        b[k] = c;
        b[m - k] = c;
    }

    fft_radix2_inplace(&mut a, false);
    fft_radix2_inplace(&mut b, false);
    for i in 0..m {
        a[i] *= b[i];
    }
    fft_radix2_inplace(&mut a, true);
    let inv_m = 1.0 / (m as f64);

    let mut out = Vec::with_capacity(n);
    for k in 0..n {
        out.push(a[k] * inv_m * chirp[k]);
    }
    out
}

/// Reusable precomputed radix-2 FFT plan avoiding repeated twiddle and bit-reversal setup
/// inside hot sweeps (`simulateSNR`, `simulateQSNR`, spectral loops).
#[derive(Clone, Debug)]
pub struct Radix2Plan {
    pub n: usize,
    bitrev: Vec<usize>,
    stage_twiddles_fwd: Vec<Vec<C64>>,
    stage_twiddles_inv: Vec<Vec<C64>>,
}

impl Radix2Plan {
    pub fn new(n: usize) -> Self {
        assert!(n.is_power_of_two(), "Radix2Plan requires power-of-two length");
        let mut bitrev = vec![0usize; n];
        let bits = n.trailing_zeros();
        for i in 0..n {
            bitrev[i] = i.reverse_bits().wrapping_shr(usize::BITS - bits);
        }
        let mut stage_twiddles_fwd = Vec::new();
        let mut stage_twiddles_inv = Vec::new();
        let mut len = 2usize;
        while len <= n {
            let half = len >> 1;
            let ang_f = -(2.0 * PI) / (len as f64);
            let ang_i = (2.0 * PI) / (len as f64);
            stage_twiddles_fwd.push((0..half).map(|k| C64::cis(ang_f * (k as f64))).collect());
            stage_twiddles_inv.push((0..half).map(|k| C64::cis(ang_i * (k as f64))).collect());
            len <<= 1;
        }
        Self {
            n,
            bitrev,
            stage_twiddles_fwd,
            stage_twiddles_inv,
        }
    }

    pub fn fft_inplace(&self, buf: &mut [C64], inverse: bool) {
        debug_assert_eq!(buf.len(), self.n);
        if self.n <= 1 {
            return;
        }
        for i in 0..self.n {
            let j = self.bitrev[i];
            if i < j {
                buf.swap(i, j);
            }
        }
        let stages = if inverse {
            &self.stage_twiddles_inv
        } else {
            &self.stage_twiddles_fwd
        };
        let mut len = 2usize;
        for twiddles in stages {
            let half = len >> 1;
            for chunk in buf.chunks_exact_mut(len) {
                let (left, right) = chunk.split_at_mut(half);
                for k in 0..half {
                    let u = left[k];
                    let v = right[k] * twiddles[k];
                    left[k] = u + v;
                    right[k] = u - v;
                }
            }
            len <<= 1;
        }
    }
}

/// Power spectral density magnitude squared `|FFT(x)|^2`.
pub fn fft_power_real(input: &[f64]) -> Vec<f64> {
    fft_real(input).into_iter().map(|c| c.norm_sqr()).collect()
}
