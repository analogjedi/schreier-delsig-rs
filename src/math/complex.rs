// SPDX-License-Identifier: MPL-2.0
//! High-accuracy IEEE-754 double-precision complex arithmetic (`C64`).

use std::fmt;
use std::ops::{Add, AddAssign, Div, DivAssign, Mul, MulAssign, Neg, Sub, SubAssign};

#[derive(Clone, Copy, PartialEq, Default)]
pub struct C64 {
    pub re: f64,
    pub im: f64,
}

impl C64 {
    pub const ZERO: C64 = C64 { re: 0.0, im: 0.0 };
    pub const ONE: C64 = C64 { re: 1.0, im: 0.0 };
    pub const I: C64 = C64 { re: 0.0, im: 1.0 };

    #[inline]
    pub const fn new(re: f64, im: f64) -> Self {
        Self { re, im }
    }

    #[inline]
    pub const fn from_real(re: f64) -> Self {
        Self { re, im: 0.0 }
    }

    #[inline]
    pub fn from_polar(r: f64, theta: f64) -> Self {
        let (s, c) = theta.sin_cos();
        Self {
            re: r * c,
            im: r * s,
        }
    }

    /// Computes $e^{j \theta}$ accurately.
    #[inline]
    pub fn cis(theta: f64) -> Self {
        let (s, c) = theta.sin_cos();
        Self { re: c, im: s }
    }

    #[inline]
    pub const fn conj(self) -> Self {
        Self {
            re: self.re,
            im: -self.im,
        }
    }

    #[inline]
    pub fn norm_sqr(self) -> f64 {
        self.re * self.re + self.im * self.im
    }

    #[inline]
    pub fn norm(self) -> f64 {
        self.re.hypot(self.im)
    }

    #[inline]
    pub fn abs(self) -> f64 {
        self.norm()
    }

    #[inline]
    pub fn arg(self) -> f64 {
        self.im.atan2(self.re)
    }

    #[inline]
    pub fn is_finite(self) -> bool {
        self.re.is_finite() && self.im.is_finite()
    }

    #[inline]
    pub fn is_nan(self) -> bool {
        self.re.is_nan() || self.im.is_nan()
    }

    #[inline]
    pub fn exp(self) -> Self {
        let er = self.re.exp();
        let (s, c) = self.im.sin_cos();
        Self {
            re: er * c,
            im: er * s,
        }
    }

    #[inline]
    pub fn ln(self) -> Self {
        Self {
            re: self.norm().ln(),
            im: self.arg(),
        }
    }

    /// Overflow- and underflow-safe complex square root (pre-scaled for extreme magnitudes).
    #[inline]
    pub fn sqrt(self) -> Self {
        if self.re == 0.0 && self.im == 0.0 {
            return Self::ZERO;
        }
        let max_c = self.re.abs().max(self.im.abs());
        if !max_c.is_finite() {
            return Self::new(f64::NAN, f64::NAN);
        }
        // Pre-scale to avoid intermediate overflow in r + |re| or underflow in subnormals
        let (scale_in, scale_out) = if max_c > 1e150 {
            (0.25, 2.0)
        } else if max_c < 1e-150 {
            (4.0, 0.5)
        } else {
            (1.0, 1.0)
        };
        let re = self.re * scale_in;
        let im = self.im * scale_in;
        let r = re.hypot(im);
        if re >= 0.0 {
            let u = (0.5 * (r + re)).sqrt();
            Self {
                re: u * scale_out,
                im: (im / (2.0 * u)) * scale_out,
            }
        } else {
            let v = (0.5 * (r - re)).sqrt();
            let v_signed = if im < 0.0 { -v } else { v };
            Self {
                re: (im / (2.0 * v_signed)) * scale_out,
                im: v_signed * scale_out,
            }
        }
    }

    #[inline]
    pub fn powf(self, p: f64) -> Self {
        if self.re == 0.0 && self.im == 0.0 {
            if p == 0.0 {
                return Self::ONE;
            }
            return Self::ZERO;
        }
        Self::from_polar(self.norm().powf(p), self.arg() * p)
    }

    #[inline]
    pub fn powi(self, mut n: i32) -> Self {
        if n == 0 {
            return Self::ONE;
        }
        let mut base = self;
        if n < 0 {
            base = Self::ONE / base;
            n = -n;
        }
        let mut acc = Self::ONE;
        let mut exp = n as u32;
        while exp > 0 {
            if exp & 1 == 1 {
                acc *= base;
            }
            base *= base;
            exp >>= 1;
        }
        acc
    }

    #[inline]
    pub fn powc(self, w: Self) -> Self {
        if self.re == 0.0 && self.im == 0.0 {
            return if w.re == 0.0 && w.im == 0.0 {
                Self::ONE
            } else {
                Self::ZERO
            };
        }
        (w * self.ln()).exp()
    }

    #[inline]
    pub fn sin(self) -> Self {
        Self {
            re: self.re.sin() * self.im.cosh(),
            im: self.re.cos() * self.im.sinh(),
        }
    }

    #[inline]
    pub fn cos(self) -> Self {
        Self {
            re: self.re.cos() * self.im.cosh(),
            im: -self.re.sin() * self.im.sinh(),
        }
    }

    #[inline]
    pub fn sinh(self) -> Self {
        Self {
            re: self.re.sinh() * self.im.cos(),
            im: self.re.cosh() * self.im.sin(),
        }
    }

    #[inline]
    pub fn cosh(self) -> Self {
        Self {
            re: self.re.cosh() * self.im.cos(),
            im: self.re.sinh() * self.im.sin(),
        }
    }

    #[inline]
    pub fn scale(self, s: f64) -> Self {
        Self {
            re: self.re * s,
            im: self.im * s,
        }
    }

    #[inline]
    pub fn inv(self) -> Self {
        Self::ONE / self
    }
}

impl From<f64> for C64 {
    #[inline]
    fn from(re: f64) -> Self {
        Self { re, im: 0.0 }
    }
}

impl Neg for C64 {
    type Output = Self;
    #[inline]
    fn neg(self) -> Self {
        Self {
            re: -self.re,
            im: -self.im,
        }
    }
}

impl Add for C64 {
    type Output = Self;
    #[inline]
    fn add(self, rhs: Self) -> Self {
        Self {
            re: self.re + rhs.re,
            im: self.im + rhs.im,
        }
    }
}

impl Add<f64> for C64 {
    type Output = Self;
    #[inline]
    fn add(self, rhs: f64) -> Self {
        Self {
            re: self.re + rhs,
            im: self.im,
        }
    }
}

impl Add<C64> for f64 {
    type Output = C64;
    #[inline]
    fn add(self, rhs: C64) -> C64 {
        C64 {
            re: self + rhs.re,
            im: rhs.im,
        }
    }
}

impl AddAssign for C64 {
    #[inline]
    fn add_assign(&mut self, rhs: Self) {
        self.re += rhs.re;
        self.im += rhs.im;
    }
}

impl Sub for C64 {
    type Output = Self;
    #[inline]
    fn sub(self, rhs: Self) -> Self {
        Self {
            re: self.re - rhs.re,
            im: self.im - rhs.im,
        }
    }
}

impl Sub<f64> for C64 {
    type Output = Self;
    #[inline]
    fn sub(self, rhs: f64) -> Self {
        Self {
            re: self.re - rhs,
            im: self.im,
        }
    }
}

impl Sub<C64> for f64 {
    type Output = C64;
    #[inline]
    fn sub(self, rhs: C64) -> C64 {
        C64 {
            re: self - rhs.re,
            im: -rhs.im,
        }
    }
}

impl SubAssign for C64 {
    #[inline]
    fn sub_assign(&mut self, rhs: Self) {
        self.re -= rhs.re;
        self.im -= rhs.im;
    }
}

impl Mul for C64 {
    type Output = Self;
    #[inline]
    fn mul(self, rhs: Self) -> Self {
        Self {
            re: self.re * rhs.re - self.im * rhs.im,
            im: self.re * rhs.im + self.im * rhs.re,
        }
    }
}

impl Mul<f64> for C64 {
    type Output = Self;
    #[inline]
    fn mul(self, rhs: f64) -> Self {
        Self {
            re: self.re * rhs,
            im: self.im * rhs,
        }
    }
}

impl Mul<C64> for f64 {
    type Output = C64;
    #[inline]
    fn mul(self, rhs: C64) -> C64 {
        C64 {
            re: self * rhs.re,
            im: self * rhs.im,
        }
    }
}

impl MulAssign for C64 {
    #[inline]
    fn mul_assign(&mut self, rhs: Self) {
        *self = *self * rhs;
    }
}

impl MulAssign<f64> for C64 {
    #[inline]
    fn mul_assign(&mut self, rhs: f64) {
        self.re *= rhs;
        self.im *= rhs;
    }
}

/// Exact IEEE-754 binary exponent `floor(log2(|x|))` for any nonzero finite `f64` (including subnormals).
#[inline]
pub fn ilogb_f64(x: f64) -> i32 {
    let bits = x.abs().to_bits();
    let exp = ((bits >> 52) & 0x7ff) as i32;
    if exp == 0 {
        let mant = bits & ((1u64 << 52) - 1);
        if mant == 0 {
            0
        } else {
            -1022 - ((mant.leading_zeros() as i32) - 11)
        }
    } else {
        exp - 1023
    }
}

/// Exact IEEE-754 power-of-two scaling `x * 2^n` without premature intermediate overflow or underflow.
#[inline]
pub fn scalbn_f64(mut x: f64, mut n: i32) -> f64 {
    if x == 0.0 || !x.is_finite() || n == 0 {
        return x;
    }
    const TWO_1023: f64 = f64::from_bits(0x7fe0_0000_0000_0000);
    const TWO_NEG_969: f64 = f64::from_bits(0x0360_0000_0000_0000);
    if n > 1023 {
        x *= TWO_1023;
        n -= 1023;
        if n > 1023 {
            x *= TWO_1023;
            n -= 1023;
            if n > 1023 {
                n = 1023;
            }
        }
    } else if n < -1022 {
        x *= TWO_NEG_969;
        n += 969;
        if n < -1022 {
            x *= TWO_NEG_969;
            n += 969;
            if n < -1022 {
                n = -1022;
            }
        }
    }
    let factor = f64::from_bits(((1023 + n) as u64) << 52);
    x * factor
}

/// Exponent-scaled overflow- and underflow-safe complex division (exact IEEE-754 radix-2 pre/post scaling).
/// Handles extreme finite quotients such as `1e308 / (0.5 - 0.5j) == 1e308 + 1e308j` without `sa/sb` overflow,
/// as well as subnormal operands down to `5e-324`.
impl Div for C64 {
    type Output = Self;
    #[inline]
    fn div(self, rhs: Self) -> Self {
        let ab = rhs.re.abs().max(rhs.im.abs());
        if ab == 0.0 || !self.is_finite() || !rhs.is_finite() {
            if ab == 0.0 {
                return Self::new(self.re / 0.0, self.im / 0.0);
            }
            // Standard IEEE fallback when either operand is already Inf/NaN
            let r = if rhs.im.abs() <= rhs.re.abs() {
                let rat = rhs.im / rhs.re;
                let d = rhs.re + rhs.im * rat;
                return Self::new((self.re + self.im * rat) / d, (self.im - self.re * rat) / d);
            } else {
                rhs.re / rhs.im
            };
            let d = rhs.im + rhs.re * r;
            return Self::new((self.re * r + self.im) / d, (self.im * r - self.re) / d);
        }
        let aa = self.re.abs().max(self.im.abs());
        if aa == 0.0 {
            return Self::ZERO;
        }

        // Scale denominator `rhs` into [1, 2) so `d in [1, 4]` never overflows or underflows,
        // while scaling each numerator term by ITS OWN exponent (preserving extreme component
        // separation such as `(1e308 + j*1e-308) / 1 == 1e308 + j*1e-308`, R3-04).
        let eb = ilogb_f64(ab);
        let b_re = scalbn_f64(rhs.re, -eb);
        let b_im = scalbn_f64(rhs.im, -eb);

        #[inline]
        fn scaled_term(x: f64, factor: f64, d: f64, neg_eb: i32) -> f64 {
            if x == 0.0 || factor == 0.0 {
                return (x * factor) / d;
            }
            let ex = ilogb_f64(x.abs());
            let xm = scalbn_f64(x, -ex);
            scalbn_f64((xm * factor) / d, ex.saturating_add(neg_eb))
        }

        #[inline]
        fn combine_or_fallback(
            t1: f64,
            t2: f64,
            x1: f64,
            f1: f64,
            x2: f64,
            f2: f64,
            d: f64,
            ea: i32,
            eb: i32,
        ) -> f64 {
            let s = t1 + t2;
            if s.is_finite() {
                return s;
            }
            // Fallback for cancellation between two opposite-signed > f64::MAX terms
            let m1 = scalbn_f64(x1, -ea) * f1;
            let m2 = scalbn_f64(x2, -ea) * f2;
            scalbn_f64((m1 + m2) / d, ea.saturating_sub(eb))
        }

        let ea = ilogb_f64(aa);
        let neg_eb = -eb;
        let (re, im) = if b_im.abs() <= b_re.abs() {
            let r = b_im / b_re;
            let d = b_re + b_im * r;
            let re1 = scaled_term(self.re, 1.0, d, neg_eb);
            let re2 = scaled_term(self.im, r, d, neg_eb);
            let im1 = scaled_term(self.im, 1.0, d, neg_eb);
            let im2 = scaled_term(self.re, -r, d, neg_eb);
            (
                combine_or_fallback(re1, re2, self.re, 1.0, self.im, r, d, ea, eb),
                combine_or_fallback(im1, im2, self.im, 1.0, self.re, -r, d, ea, eb),
            )
        } else {
            let r = b_re / b_im;
            let d = b_im + b_re * r;
            let re1 = scaled_term(self.re, r, d, neg_eb);
            let re2 = scaled_term(self.im, 1.0, d, neg_eb);
            let im1 = scaled_term(self.im, r, d, neg_eb);
            let im2 = scaled_term(self.re, -1.0, d, neg_eb);
            (
                combine_or_fallback(re1, re2, self.re, r, self.im, 1.0, d, ea, eb),
                combine_or_fallback(im1, im2, self.im, r, self.re, -1.0, d, ea, eb),
            )
        };
        Self { re, im }
    }
}

impl Div<f64> for C64 {
    type Output = Self;
    #[inline]
    fn div(self, rhs: f64) -> Self {
        Self {
            re: self.re / rhs,
            im: self.im / rhs,
        }
    }
}

impl Div<C64> for f64 {
    type Output = C64;
    #[inline]
    fn div(self, rhs: C64) -> C64 {
        C64::from_real(self) / rhs
    }
}

impl DivAssign for C64 {
    #[inline]
    fn div_assign(&mut self, rhs: Self) {
        *self = *self / rhs;
    }
}

impl fmt::Debug for C64 {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.im >= 0.0 {
            write!(f, "{:.8}+{:.8}i", self.re, self.im)
        } else {
            write!(f, "{:.8}{:.8}i", self.re, self.im)
        }
    }
}

impl fmt::Display for C64 {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.im.abs() < 1e-15 {
            write!(f, "{}", self.re)
        } else if self.im >= 0.0 {
            write!(f, "{}+{}i", self.re, self.im)
        } else {
            write!(f, "{}{}i", self.re, self.im)
        }
    }
}
