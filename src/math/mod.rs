// SPDX-License-Identifier: MPL-2.0
//! Pure custom numerical mathematics foundation for the Sigma-Delta Toolbox.
//!
//! Zero external dependencies: full IEEE-754 `f64` complex arithmetic, dense real/complex
//! linear algebra (LU, Householder QR, SVD, Hessenberg-QR eigenvalues, Higham Padé [13/13]
//! matrix exponential), polynomial roots (companion QR + Aberth-Ehrlich polishing),
//! radix-2 + Bluestein arbitrary-length FFT, special functions, and numerical optimization.

pub mod complex;
pub mod fft;
pub mod matrix;
pub mod optimize;
pub mod poly;
pub mod special;

pub use complex::C64;
pub use matrix::{CMatrix, Matrix};
