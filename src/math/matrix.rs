// SPDX-License-Identifier: MPL-2.0
//! High-precision dense real (`Matrix`) and complex (`CMatrix`) linear algebra.
//!
//! Includes:
//! - LU decomposition with partial pivoting (`solve`, `inv`, `det`)
//! - Householder QR decomposition and least squares
//! - One-sided Jacobi SVD for exact pseudoinverse (`pinv`) and rank-deficient least squares (`lstsq`)
//! - Matrix balancing + Upper Hessenberg reduction + shifted QR eigenvalues (`eigvals`)
//!   for both real (Francis double-shift) and complex (Wilkinson shift) matrices
//! - Higham (2005) Padé [13/13] scaling-and-squaring matrix exponential (`expm`, `cexpm`)

use crate::math::C64;
use std::ops::{Index, IndexMut};

// ============================================================================
// Real Dense Matrix (f64, row-major)
// ============================================================================

#[derive(Clone, Debug, PartialEq)]
pub struct Matrix {
    pub rows: usize,
    pub cols: usize,
    pub data: Vec<f64>,
}

impl Matrix {
    pub fn zeros(rows: usize, cols: usize) -> Self {
        Self {
            rows,
            cols,
            data: vec![0.0; rows * cols],
        }
    }

    pub fn ones(rows: usize, cols: usize) -> Self {
        Self {
            rows,
            cols,
            data: vec![1.0; rows * cols],
        }
    }

    pub fn eye(n: usize) -> Self {
        let mut m = Self::zeros(n, n);
        for i in 0..n {
            m[(i, i)] = 1.0;
        }
        m
    }

    pub fn diag(d: &[f64]) -> Self {
        let n = d.len();
        let mut m = Self::zeros(n, n);
        for (i, &v) in d.iter().enumerate() {
            m[(i, i)] = v;
        }
        m
    }

    pub fn from_vec(rows: usize, cols: usize, data: Vec<f64>) -> Self {
        assert_eq!(rows * cols, data.len(), "Matrix dimension mismatch");
        Self { rows, cols, data }
    }

    pub fn from_rows(rows_data: &[Vec<f64>]) -> Self {
        let rows = rows_data.len();
        let cols = if rows == 0 { 0 } else { rows_data[0].len() };
        let mut data = Vec::with_capacity(rows * cols);
        for r in rows_data {
            assert_eq!(r.len(), cols, "Inconsistent row lengths");
            data.extend_from_slice(r);
        }
        Self { rows, cols, data }
    }

    pub fn to_rows(&self) -> Vec<Vec<f64>> {
        (0..self.rows)
            .map(|i| self.data[i * self.cols..(i + 1) * self.cols].to_vec())
            .collect()
    }

    #[inline]
    pub fn get(&self, r: usize, c: usize) -> f64 {
        self.data[r * self.cols + c]
    }

    #[inline]
    pub fn set(&mut self, r: usize, c: usize, val: f64) {
        self.data[r * self.cols + c] = val;
    }

    pub fn row(&self, r: usize) -> &[f64] {
        &self.data[r * self.cols..(r + 1) * self.cols]
    }

    pub fn col(&self, c: usize) -> Vec<f64> {
        (0..self.rows).map(|r| self[(r, c)]).collect()
    }

    pub fn transpose(&self) -> Self {
        let mut out = Self::zeros(self.cols, self.rows);
        for r in 0..self.rows {
            for c in 0..self.cols {
                out[(c, r)] = self[(r, c)];
            }
        }
        out
    }

    pub fn submatrix(&self, r0: usize, r1: usize, c0: usize, c1: usize) -> Self {
        assert!(r0 <= r1 && r1 <= self.rows && c0 <= c1 && c1 <= self.cols);
        let nr = r1 - r0;
        let nc = c1 - c0;
        let mut out = Self::zeros(nr, nc);
        for r in 0..nr {
            for c in 0..nc {
                out[(r, c)] = self[(r0 + r, c0 + c)];
            }
        }
        out
    }

    pub fn set_submatrix(&mut self, r0: usize, c0: usize, src: &Matrix) {
        assert!(r0 + src.rows <= self.rows && c0 + src.cols <= self.cols);
        for r in 0..src.rows {
            for c in 0..src.cols {
                self[(r0 + r, c0 + c)] = src[(r, c)];
            }
        }
    }

    pub fn hcat(a: &Matrix, b: &Matrix) -> Self {
        assert_eq!(a.rows, b.rows);
        let mut out = Self::zeros(a.rows, a.cols + b.cols);
        out.set_submatrix(0, 0, a);
        out.set_submatrix(0, a.cols, b);
        out
    }

    pub fn vcat(a: &Matrix, b: &Matrix) -> Self {
        assert_eq!(a.cols, b.cols);
        let mut out = Self::zeros(a.rows + b.rows, a.cols);
        out.set_submatrix(0, 0, a);
        out.set_submatrix(a.rows, 0, b);
        out
    }

    pub fn scale(&self, s: f64) -> Self {
        Self {
            rows: self.rows,
            cols: self.cols,
            data: self.data.iter().map(|&v| v * s).collect(),
        }
    }

    pub fn add(&self, rhs: &Matrix) -> Self {
        assert_eq!((self.rows, self.cols), (rhs.rows, rhs.cols));
        Self {
            rows: self.rows,
            cols: self.cols,
            data: self
                .data
                .iter()
                .zip(rhs.data.iter())
                .map(|(&a, &b)| a + b)
                .collect(),
        }
    }

    pub fn sub(&self, rhs: &Matrix) -> Self {
        assert_eq!((self.rows, self.cols), (rhs.rows, rhs.cols));
        Self {
            rows: self.rows,
            cols: self.cols,
            data: self
                .data
                .iter()
                .zip(rhs.data.iter())
                .map(|(&a, &b)| a - b)
                .collect(),
        }
    }

    pub fn mul(&self, rhs: &Matrix) -> Self {
        assert_eq!(
            self.cols, rhs.rows,
            "Matrix mul mismatch: {}x{} * {}x{}",
            self.rows, self.cols, rhs.rows, rhs.cols
        );
        let mut out = Self::zeros(self.rows, rhs.cols);
        for i in 0..self.rows {
            for k in 0..self.cols {
                let aik = self[(i, k)];
                if aik != 0.0 {
                    let row_b = &rhs.data[k * rhs.cols..(k + 1) * rhs.cols];
                    let row_c = &mut out.data[i * out.cols..(i + 1) * out.cols];
                    for j in 0..rhs.cols {
                        row_c[j] += aik * row_b[j];
                    }
                }
            }
        }
        out
    }

    pub fn mul_vec(&self, x: &[f64]) -> Vec<f64> {
        assert_eq!(self.cols, x.len());
        let mut out = vec![0.0; self.rows];
        for i in 0..self.rows {
            let row = self.row(i);
            let mut s = 0.0;
            for j in 0..self.cols {
                s += row[j] * x[j];
            }
            out[i] = s;
        }
        out
    }

    pub fn is_finite(&self) -> bool {
        self.data.iter().all(|v| v.is_finite())
    }

    pub fn max_abs(&self) -> f64 {
        let mut m = 0.0_f64;
        for &v in &self.data {
            if !v.is_finite() {
                return f64::INFINITY;
            }
            let av = v.abs();
            if av > m {
                m = av;
            }
        }
        m
    }

    /// Overflow-safe scaled 1-norm: returns `(scale, scaled_norm1)` such that `norm1 = scale * scaled_norm1`.
    pub fn norm1_scaled(&self) -> (f64, f64) {
        let scale = self.max_abs();
        if !scale.is_finite() {
            return (f64::INFINITY, f64::INFINITY);
        }
        if scale == 0.0 {
            return (0.0, 0.0);
        }
        let mut max_col = 0.0_f64;
        for c in 0..self.cols {
            let mut s = 0.0;
            for r in 0..self.rows {
                s += (self[(r, c)] / scale).abs();
            }
            if s > max_col {
                max_col = s;
            }
        }
        (scale, max_col)
    }

    pub fn norm1(&self) -> f64 {
        let (scale, sn) = self.norm1_scaled();
        scale * sn
    }

    pub fn norm_inf(&self) -> f64 {
        let mut max_row = 0.0_f64;
        for r in 0..self.rows {
            let s: f64 = self.row(r).iter().map(|v| v.abs()).sum();
            max_row = max_row.max(s);
        }
        max_row
    }

    pub fn norm_fro(&self) -> f64 {
        self.data.iter().map(|v| v * v).sum::<f64>().sqrt()
    }

    pub fn to_complex(&self) -> CMatrix {
        CMatrix {
            rows: self.rows,
            cols: self.cols,
            data: self.data.iter().map(|&v| C64::from_real(v)).collect(),
        }
    }

    /// Scale-invariant LU decomposition with partial pivoting.
    /// Returns `(LU_combined, pivot_indices, sign)` or `None` if singular or non-finite.
    pub fn lu(&self) -> Option<(Matrix, Vec<usize>, f64)> {
        assert_eq!(self.rows, self.cols, "LU requires a square matrix");
        let n = self.rows;
        if n == 0 {
            return Some((self.clone(), Vec::new(), 1.0));
        }
        let scale = self.max_abs();
        if !scale.is_finite() || scale == 0.0 {
            return None;
        }
        let piv_tol = 1e-15 * scale;
        let mut lu = self.clone();
        let mut piv: Vec<usize> = (0..n).collect();
        let mut sign = 1.0;

        for k in 0..n {
            let mut max_row = k;
            let mut max_val = lu[(k, k)].abs();
            for i in (k + 1)..n {
                let v = lu[(i, k)].abs();
                if v > max_val {
                    max_val = v;
                    max_row = i;
                }
            }
            if !max_val.is_finite() || max_val <= piv_tol {
                return None;
            }
            if max_row != k {
                for j in 0..n {
                    let tmp = lu[(k, j)];
                    lu[(k, j)] = lu[(max_row, j)];
                    lu[(max_row, j)] = tmp;
                }
                piv.swap(k, max_row);
                sign = -sign;
            }
            let pivot = lu[(k, k)];
            for i in (k + 1)..n {
                let factor = lu[(i, k)] / pivot;
                lu[(i, k)] = factor;
                for j in (k + 1)..n {
                    let kj = lu[(k, j)];
                    lu[(i, j)] -= factor * kj;
                }
            }
        }
        Some((lu, piv, sign))
    }

    /// Solve `A * x = b` for a vector `b`.
    pub fn solve_vec(&self, b: &[f64]) -> Option<Vec<f64>> {
        assert_eq!(self.rows, self.cols);
        assert_eq!(self.rows, b.len());
        let n = self.rows;
        if n == 0 {
            return Some(Vec::new());
        }
        let (lu, piv, _) = self.lu()?;
        let mut x: Vec<f64> = (0..n).map(|i| b[piv[i]]).collect();
        // Forward substitution
        for i in 1..n {
            let mut s = x[i];
            for j in 0..i {
                s -= lu[(i, j)] * x[j];
            }
            x[i] = s;
        }
        // Back substitution
        for i in (0..n).rev() {
            let mut s = x[i];
            for j in (i + 1)..n {
                s -= lu[(i, j)] * x[j];
            }
            x[i] = s / lu[(i, i)];
        }
        Some(x)
    }

    /// Solve `A * X = B` for a matrix `B`.
    pub fn solve(&self, b: &Matrix) -> Option<Matrix> {
        assert_eq!(self.rows, self.cols);
        assert_eq!(self.rows, b.rows);
        let n = self.rows;
        let m = b.cols;
        if n == 0 {
            return Some(Matrix::zeros(0, m));
        }
        let (lu, piv, _) = self.lu()?;
        let mut x = Matrix::zeros(n, m);
        for col in 0..m {
            for i in 0..n {
                x[(i, col)] = b[(piv[i], col)];
            }
            for i in 1..n {
                let mut s = x[(i, col)];
                for j in 0..i {
                    s -= lu[(i, j)] * x[(j, col)];
                }
                x[(i, col)] = s;
            }
            for i in (0..n).rev() {
                let mut s = x[(i, col)];
                for j in (i + 1)..n {
                    s -= lu[(i, j)] * x[(j, col)];
                }
                x[(i, col)] = s / lu[(i, i)];
            }
        }
        Some(x)
    }

    pub fn inv(&self) -> Option<Matrix> {
        self.solve(&Matrix::eye(self.rows))
    }

    pub fn det(&self) -> f64 {
        assert_eq!(self.rows, self.cols);
        if self.rows == 0 {
            return 1.0;
        }
        match self.lu() {
            None => 0.0,
            Some((lu, _, sign)) => {
                let mut d = sign;
                for i in 0..self.rows {
                    d *= lu[(i, i)];
                }
                d
            }
        }
    }

    /// Scale-invariant thin SVD via one-sided Jacobi with exact radix-2 pre-scaling (subnormal-safe!).
    /// Returns `(U, S, V)` where `A = U * diag(S) * V^T`, `S` sorted descending.
    pub fn svd(&self) -> (Matrix, Vec<f64>, Matrix) {
        let (u, s_scaled, v, exp) = self.svd_scaled();
        let s_out: Vec<f64> = s_scaled
            .into_iter()
            .map(|sv| crate::math::complex::scalbn_f64(sv, exp))
            .collect();
        (u, s_out, v)
    }

    /// Internal radix-2 normalized SVD returning `(U, S_normalized, V, scale_exp)` where `S = S_normalized * 2^scale_exp`.
    /// Preserves full 53-bit singular-value ratios and rank thresholds even for subnormal (`1e-315`) or huge (`1e305`) matrices.
    fn svd_scaled(&self) -> (Matrix, Vec<f64>, Matrix, i32) {
        if self.rows < self.cols {
            let (u_t, s, v_t, exp) = self.transpose().svd_scaled();
            return (v_t, s, u_t, exp);
        }
        let m = self.rows;
        let n = self.cols;
        if m == 0 || n == 0 {
            return (Matrix::zeros(m, 0), Vec::new(), Matrix::zeros(n, 0), 0);
        }

        let scale = self.max_abs();
        if !scale.is_finite() || scale == 0.0 {
            return (Matrix::zeros(m, n), vec![0.0; n], Matrix::eye(n), 0);
        }

        let exp = crate::math::complex::ilogb_f64(scale);
        let mut b = Matrix::from_vec(
            m,
            n,
            self.data
                .iter()
                .map(|&v| crate::math::complex::scalbn_f64(v, -exp))
                .collect(),
        );
        let mut v = Matrix::eye(n);

        let max_sweeps = 60;
        for _sweep in 0..max_sweeps {
            let mut max_off = 0.0_f64;
            for p in 0..n {
                for q in (p + 1)..n {
                    let mut app = 0.0;
                    let mut aqq = 0.0;
                    let mut apq = 0.0;
                    for i in 0..m {
                        let bp = b[(i, p)];
                        let bq = b[(i, q)];
                        app += bp * bp;
                        aqq += bq * bq;
                        apq += bp * bq;
                    }
                    let denom = (app * aqq).sqrt();
                    if denom > 0.0 {
                        let corr = apq.abs() / denom;
                        if corr > max_off {
                            max_off = corr;
                        }
                        if corr > 1e-15 {
                            let tau = (aqq - app) / (2.0 * apq);
                            let t = if tau >= 0.0 {
                                1.0 / (tau + (1.0 + tau * tau).sqrt())
                            } else {
                                -1.0 / (-tau + (1.0 + tau * tau).sqrt())
                            };
                            let c = 1.0 / (1.0 + t * t).sqrt();
                            let s = t * c;
                            for i in 0..m {
                                let bp = b[(i, p)];
                                let bq = b[(i, q)];
                                b[(i, p)] = c * bp - s * bq;
                                b[(i, q)] = s * bp + c * bq;
                            }
                            for i in 0..n {
                                let vp = v[(i, p)];
                                let vq = v[(i, q)];
                                v[(i, p)] = c * vp - s * vq;
                                v[(i, q)] = s * vp + c * vq;
                            }
                        }
                    }
                }
            }
            if max_off < 1e-14 {
                break;
            }
        }

        let mut sigma_scaled = vec![0.0; n];
        for j in 0..n {
            let mut norm2 = 0.0;
            for i in 0..m {
                norm2 += b[(i, j)] * b[(i, j)];
            }
            sigma_scaled[j] = norm2.sqrt();
        }

        let mut idx: Vec<usize> = (0..n).collect();
        idx.sort_by(|&a, &b_i| {
            sigma_scaled[b_i]
                .partial_cmp(&sigma_scaled[a])
                .unwrap_or(std::cmp::Ordering::Equal)
        });

        let mut u_out = Matrix::zeros(m, n);
        let mut s_out = vec![0.0; n];
        let mut v_out = Matrix::zeros(n, n);
        for (new_j, &old_j) in idx.iter().enumerate() {
            let sj_scaled = sigma_scaled[old_j];
            s_out[new_j] = sj_scaled;
            if sj_scaled > 0.0 {
                for i in 0..m {
                    u_out[(i, new_j)] = b[(i, old_j)] / sj_scaled;
                }
            }
            for i in 0..n {
                v_out[(i, new_j)] = v[(i, old_j)];
            }
        }
        (u_out, s_out, v_out, exp)
    }

    /// Moore-Penrose pseudoinverse via scale-invariant SVD (subnormal-safe, matches MATLAB `pinv(A, tol)`).
    pub fn pinv(&self, tol_opt: Option<f64>) -> Matrix {
        let (u, s_norm, v, exp_a) = self.svd_scaled();
        let max_sn = s_norm.first().copied().unwrap_or(0.0);
        let tol_norm = match tol_opt {
            Some(t) => crate::math::complex::scalbn_f64(t, -exp_a),
            None => (self.rows.max(self.cols) as f64) * f64::EPSILON * max_sn,
        };
        let k = s_norm.len();
        let mut vs_inv = Matrix::zeros(v.rows, k);
        for j in 0..k {
            if s_norm[j] > tol_norm {
                let inv_sn = crate::math::complex::scalbn_f64(1.0 / s_norm[j], -exp_a);
                for i in 0..v.rows {
                    vs_inv[(i, j)] = v[(i, j)] * inv_sn;
                }
            }
        }
        vs_inv.mul(&u.transpose())
    }

    /// Minimum-norm least squares `min ||A x - b||_2` via radix-2 normalized SVD (subnormal & extreme-scale safe!),
    /// returning `(x, rank, residual_norm)`.
    pub fn lstsq_vec_info(&self, b: &[f64]) -> (Vec<f64>, usize, f64) {
        assert_eq!(self.rows, b.len());
        let (u, s_norm, v, exp_a) = self.svd_scaled();
        let max_sn = s_norm.first().copied().unwrap_or(0.0);
        if max_sn == 0.0 {
            let res_b = {
                let sb = b.iter().fold(0.0_f64, |acc, &x| acc.max(x.abs()));
                if sb == 0.0 {
                    0.0
                } else {
                    let eb = crate::math::complex::ilogb_f64(sb);
                    let n2: f64 = b
                        .iter()
                        .map(|&x| {
                            let xs = crate::math::complex::scalbn_f64(x, -eb);
                            xs * xs
                        })
                        .sum();
                    crate::math::complex::scalbn_f64(n2.sqrt(), eb)
                }
            };
            return (vec![0.0; self.cols], 0, res_b);
        }
        let b_max = b.iter().fold(0.0_f64, |acc, &x| acc.max(x.abs()));
        let exp_b = if b_max > 0.0 && b_max.is_finite() {
            crate::math::complex::ilogb_f64(b_max)
        } else {
            0
        };
        let tol_norm = (self.rows.max(self.cols) as f64) * 16.0 * f64::EPSILON * max_sn;
        let k = s_norm.len();
        let mut rank = 0usize;
        let mut ut_b = vec![0.0; k];
        for j in 0..k {
            if s_norm[j] > tol_norm {
                rank += 1;
                if b_max > 0.0 {
                    let mut sum = 0.0;
                    for i in 0..self.rows {
                        sum += u[(i, j)] * crate::math::complex::scalbn_f64(b[i], -exp_b);
                    }
                    ut_b[j] = crate::math::complex::scalbn_f64(sum / s_norm[j], exp_b - exp_a);
                }
            }
        }
        let x = v.mul_vec(&ut_b);
        let ax = self.mul_vec(&x);
        let mut max_diff = 0.0_f64;
        for i in 0..self.rows {
            max_diff = max_diff.max((ax[i] - b[i]).abs());
        }
        let res = if max_diff == 0.0 || !max_diff.is_finite() {
            max_diff
        } else {
            let ed = crate::math::complex::ilogb_f64(max_diff);
            let sum2: f64 = (0..self.rows)
                .map(|i| {
                    let d = crate::math::complex::scalbn_f64(ax[i] - b[i], -ed);
                    d * d
                })
                .sum();
            crate::math::complex::scalbn_f64(sum2.sqrt(), ed)
        };
        (x, rank, res)
    }

    /// Minimum-norm least squares solution `min ||A x - b||_2` via SVD.
    pub fn lstsq_vec(&self, b: &[f64]) -> Vec<f64> {
        self.lstsq_vec_info(b).0
    }

    /// Minimum-norm least squares solution `min ||A X - B||_F` via a SINGLE radix-2 normalized SVD factorization.
    pub fn lstsq(&self, b: &Matrix) -> Matrix {
        assert_eq!(self.rows, b.rows);
        let (u, s_norm, v, exp_a) = self.svd_scaled();
        let max_sn = s_norm.first().copied().unwrap_or(0.0);
        let tol_norm = (self.rows.max(self.cols) as f64) * 16.0 * f64::EPSILON * max_sn;
        let k = s_norm.len();
        let mut out = Matrix::zeros(self.cols, b.cols);
        if max_sn == 0.0 {
            return out;
        }
        let mut ut_b = vec![0.0; k];
        for col in 0..b.cols {
            let mut b_max = 0.0_f64;
            for i in 0..self.rows {
                b_max = b_max.max(b[(i, col)].abs());
            }
            if b_max == 0.0 {
                continue;
            }
            let exp_b = if b_max.is_finite() {
                crate::math::complex::ilogb_f64(b_max)
            } else {
                0
            };
            for j in 0..k {
                if s_norm[j] > tol_norm {
                    let mut sum = 0.0;
                    for i in 0..self.rows {
                        sum += u[(i, j)] * crate::math::complex::scalbn_f64(b[(i, col)], -exp_b);
                    }
                    ut_b[j] = crate::math::complex::scalbn_f64(sum / s_norm[j], exp_b - exp_a);
                } else {
                    ut_b[j] = 0.0;
                }
            }
            let xv = v.mul_vec(&ut_b);
            for r in 0..self.cols {
                out[(r, col)] = xv[r];
            }
        }
        out
    }

    /// Overflow-safe matrix exponential `exp(A)` using Higham (2005) Padé [13/13] approximation
    /// with scaling and squaring. Returns `Err` if matrix entries are non-finite or norm overflows.
    pub fn try_expm(&self) -> Result<Matrix, String> {
        if self.rows != self.cols {
            return Err(format!("expm requires square matrix, got {}x{}", self.rows, self.cols));
        }
        let n = self.rows;
        if n == 0 {
            return Ok(Matrix::zeros(0, 0));
        }
        let (scale_m, sn1) = self.norm1_scaled();
        if !scale_m.is_finite() || !sn1.is_finite() {
            return Err("NumericalOverflow: matrix contains non-finite entries in expm".to_string());
        }
        if scale_m == 0.0 {
            return Ok(Matrix::eye(n));
        }

        const B: [f64; 14] = [
            64764752532480000.0,
            32382376266240000.0,
            7771770303897600.0,
            1187353796428800.0,
            129060195264000.0,
            10559470521600.0,
            670442572800.0,
            33522128640.0,
            1323241920.0,
            40840800.0,
            960960.0,
            16380.0,
            182.0,
            1.0,
        ];
        const THETA_13: f64 = 5.371920351148152;

        let log2_ratio = scale_m.log2() + sn1.log2() - THETA_13.log2();
        if log2_ratio > 60.0 {
            return Err(format!(
                "NumericalOverflow: matrix 1-norm too large for expm (log2_ratio={:.2})",
                log2_ratio
            ));
        }
        let s: u32 = if log2_ratio > 0.0 {
            log2_ratio.ceil() as u32
        } else {
            0
        };
        let scale = 0.5_f64.powi(s as i32);
        let a = self.scale(scale);
        let eye = Matrix::eye(n);
        let a2 = a.mul(&a);
        let a4 = a2.mul(&a2);
        let a6 = a2.mul(&a4);

        let u_inner = a6
            .scale(B[13])
            .add(&a4.scale(B[11]))
            .add(&a2.scale(B[9]));
        let u = a.mul(
            &a6.mul(&u_inner)
                .add(&a6.scale(B[7]))
                .add(&a4.scale(B[5]))
                .add(&a2.scale(B[3]))
                .add(&eye.scale(B[1])),
        );

        let v_inner = a6
            .scale(B[12])
            .add(&a4.scale(B[10]))
            .add(&a2.scale(B[8]));
        let v = a6
            .mul(&v_inner)
            .add(&a6.scale(B[6]))
            .add(&a4.scale(B[4]))
            .add(&a2.scale(B[2]))
            .add(&eye.scale(B[0]));

        let p = v.add(&u);
        let q = v.sub(&u);
        let mut r = q.solve(&p).ok_or_else(|| "expm Padé denominator singular".to_string())?;
        for _ in 0..s {
            r = r.mul(&r);
            if !r.is_finite() {
                return Err("NumericalOverflow: matrix exponential overflowed during squaring".to_string());
            }
        }
        Ok(r)
    }

    pub fn expm(&self) -> Matrix {
        self.try_expm().unwrap_or_else(|_| Matrix::from_vec(self.rows, self.cols, vec![f64::NAN; self.rows * self.cols]))
    }

    /// Computes all complex eigenvalues with explicit convergence checking.
    pub fn try_eigvals(&self) -> Result<Vec<C64>, String> {
        if self.rows != self.cols {
            return Err(format!("eigvals requires square matrix, got {}x{}", self.rows, self.cols));
        }
        if !self.is_finite() {
            return Err("eigvals: matrix contains non-finite entries".to_string());
        }
        let n = self.rows;
        if n == 0 {
            return Ok(Vec::new());
        }
        if n == 1 {
            return Ok(vec![C64::from_real(self[(0, 0)])]);
        }
        if n == 2 {
            return Ok(eigvals_2x2(self[(0, 0)], self[(0, 1)], self[(1, 0)], self[(1, 1)]));
        }
        let mut h = self.clone();
        balance_real(&mut h);
        hessenberg_real(&mut h);
        francis_qr(&mut h)
    }

    /// Computes all complex eigenvalues of a real square matrix.
    pub fn eigvals(&self) -> Vec<C64> {
        self.try_eigvals().unwrap_or_else(|_| vec![C64::new(f64::NAN, f64::NAN); self.rows])
    }
}

impl Index<(usize, usize)> for Matrix {
    type Output = f64;
    #[inline]
    fn index(&self, (r, c): (usize, usize)) -> &f64 {
        &self.data[r * self.cols + c]
    }
}

impl IndexMut<(usize, usize)> for Matrix {
    #[inline]
    fn index_mut(&mut self, (r, c): (usize, usize)) -> &mut f64 {
        &mut self.data[r * self.cols + c]
    }
}

/// Similarity-balanced, cancellation-free 2x2 real eigenvalue formula.
/// Preserves both tiny diagonal eigenvalues (`diag(1e16, 1)`) AND off-diagonal products
/// across extreme aspect ratios (`[[0, 1e200], [1e-200, 0]]` -> `±1`).
fn eigvals_2x2(a: f64, b: f64, c: f64, d: f64) -> Vec<C64> {
    // Exact radix-2 diagonal similarity balancing: [[a, b * 2^-k], [c * 2^k, d]] preserves b*c to the last bit!
    let (b_bal, c_bal) = if b != 0.0 && c != 0.0 && b.is_finite() && c.is_finite() {
        let eb = crate::math::complex::ilogb_f64(b.abs());
        let ec = crate::math::complex::ilogb_f64(c.abs());
        let k = (eb - ec) / 2;
        (
            crate::math::complex::scalbn_f64(b, -k),
            crate::math::complex::scalbn_f64(c, k),
        )
    } else {
        (0.0, 0.0)
    };
    let scale = a.abs().max(b_bal.abs()).max(c_bal.abs()).max(d.abs());
    if scale == 0.0 || !scale.is_finite() {
        return vec![C64::ZERO, C64::ZERO];
    }
    let exp = crate::math::complex::ilogb_f64(scale);
    let as_ = crate::math::complex::scalbn_f64(a, -exp);
    let bs_ = crate::math::complex::scalbn_f64(b_bal, -exp);
    let cs_ = crate::math::complex::scalbn_f64(c_bal, -exp);
    let ds_ = crate::math::complex::scalbn_f64(d, -exp);
    let mid = 0.5 * (as_ + ds_);
    let half_diff = 0.5 * (as_ - ds_);
    let disc = half_diff * half_diff + bs_ * cs_;
    if disc >= 0.0 {
        let s = disc.sqrt();
        let r1 = if mid >= 0.0 { mid + s } else { mid - s };
        let det = as_ * ds_ - bs_ * cs_;
        let r2 = if r1.abs() > 0.0 { det / r1 } else { 0.0 };
        vec![
            C64::from_real(crate::math::complex::scalbn_f64(r1, exp)),
            C64::from_real(crate::math::complex::scalbn_f64(r2, exp)),
        ]
    } else {
        let im = crate::math::complex::scalbn_f64((-disc).sqrt(), exp);
        let re = crate::math::complex::scalbn_f64(mid, exp);
        vec![C64::new(re, im), C64::new(re, -im)]
    }
}

fn balance_real(a: &mut Matrix) {
    let n = a.rows;
    for _ in 0..40 {
        let mut converged = true;
        for i in 0..n {
            let mut r = 0.0_f64;
            let mut c = 0.0_f64;
            for j in 0..n {
                if j != i {
                    c = c.max(a[(j, i)].abs());
                    r = r.max(a[(i, j)].abs());
                }
            }
            if c.is_finite() && r.is_finite() && c > 0.0 && r > 0.0 {
                let ec = crate::math::complex::ilogb_f64(c);
                let er = crate::math::complex::ilogb_f64(r);
                let shift = (er - ec) / 2;
                if shift.abs() >= 1 {
                    converged = false;
                    for j in 0..n {
                        if j != i {
                            a[(i, j)] = crate::math::complex::scalbn_f64(a[(i, j)], -shift);
                            a[(j, i)] = crate::math::complex::scalbn_f64(a[(j, i)], shift);
                        }
                    }
                }
            }
        }
        if converged {
            break;
        }
    }
}

fn hessenberg_real(a: &mut Matrix) {
    let n = a.rows;
    if n <= 2 {
        return;
    }
    for k in 0..(n - 2) {
        let m = n - k - 1;
        let mut x = vec![0.0; m];
        let mut norm_sq = 0.0;
        for i in 0..m {
            let v = a[(k + 1 + i, k)];
            x[i] = v;
            norm_sq += v * v;
        }
        let norm = norm_sq.sqrt();
        if norm < 1e-30 {
            continue;
        }
        let alpha = if x[0] >= 0.0 { -norm } else { norm };
        x[0] -= alpha;
        let v_norm_sq: f64 = x.iter().map(|v| v * v).sum();
        if v_norm_sq < 1e-300 {
            continue;
        }
        let beta = 2.0 / v_norm_sq;

        // Left multiply: A[k+1..n, k..n] -= beta * v * (v^T * A[k+1..n, k..n])
        for j in k..n {
            let mut dot = 0.0;
            for i in 0..m {
                dot += x[i] * a[(k + 1 + i, j)];
            }
            let factor = beta * dot;
            for i in 0..m {
                a[(k + 1 + i, j)] -= factor * x[i];
            }
        }
        // Right multiply: A[0..n, k+1..n] -= beta * (A[0..n, k+1..n] * v) * v^T
        for i in 0..n {
            let mut dot = 0.0;
            for j in 0..m {
                dot += a[(i, k + 1 + j)] * x[j];
            }
            let factor = beta * dot;
            for j in 0..m {
                a[(i, k + 1 + j)] -= factor * x[j];
            }
        }
        // Clean sub-Hessenberg zeros
        for i in (k + 2)..n {
            a[(i, k)] = 0.0;
        }
    }
}

fn francis_qr(h: &mut Matrix) -> Result<Vec<C64>, String> {
    let n = h.rows;
    let mut eigs = Vec::with_capacity(n);
    let eps = 2.220446049250313e-16;
    let mut nn = n;
    let mut iter = 0usize;
    let max_iter = 80 * n;

    while nn > 0 {
        if nn == 1 {
            eigs.push(C64::from_real(h[(0, 0)]));
            break;
        }
        if nn == 2 {
            eigs.extend(eigvals_2x2(h[(0, 0)], h[(0, 1)], h[(1, 0)], h[(1, 1)]));
            break;
        }

        // Look for small subdiagonal element for deflation
        let mut l = nn - 1;
        while l > 0 {
            let s = h[(l - 1, l - 1)].abs() + h[(l, l)].abs();
            let s = if s == 0.0 { 1.0 } else { s };
            if h[(l, l - 1)].abs() <= eps * s {
                h[(l, l - 1)] = 0.0;
                break;
            }
            l -= 1;
        }

        if l == nn - 1 {
            eigs.push(C64::from_real(h[(nn - 1, nn - 1)]));
            nn -= 1;
            iter = 0;
            continue;
        }
        if l == nn - 2 {
            let a = h[(nn - 2, nn - 2)];
            let b = h[(nn - 2, nn - 1)];
            let c = h[(nn - 1, nn - 2)];
            let d = h[(nn - 1, nn - 1)];
            eigs.extend(eigvals_2x2(a, b, c, d));
            nn -= 2;
            iter = 0;
            continue;
        }

        iter += 1;
        if iter > max_iter {
            let sub = h.submatrix(0, nn, 0, nn).to_complex();
            let rem = sub.try_eigvals()?;
            eigs.extend(rem);
            break;
        }

        // Compute shift (exceptional shift every 10 iterations to break symmetry cycles)
        let (s, t) = if iter % 10 == 0 {
            let w = h[(nn - 1, nn - 2)].abs() + h[(nn - 2, nn - 3)].abs();
            (1.5 * w, w * w)
        } else {
            let h11 = h[(nn - 2, nn - 2)];
            let h12 = h[(nn - 2, nn - 1)];
            let h21 = h[(nn - 1, nn - 2)];
            let h22 = h[(nn - 1, nn - 1)];
            (h11 + h22, h11 * h22 - h12 * h21)
        };

        // First column of (H - s*I)*H + t*I starting at row l
        let mut p = h[(l, l)] * (h[(l, l)] - s) + h[(l, l + 1)] * h[(l + 1, l)] + t;
        let mut q = h[(l + 1, l)] * (h[(l, l)] + h[(l + 1, l + 1)] - s);
        let mut r = h[(l + 1, l)] * h[(l + 2, l + 1)];

        // Bulge chasing via 3x3 (and final 2x2) Householder reflections
        for k in l..(nn - 1) {
            let not_last = k < nn - 2;
            if k > l {
                p = h[(k, k - 1)];
                q = h[(k + 1, k - 1)];
                r = if not_last { h[(k + 2, k - 1)] } else { 0.0 };
            }
            let scale = p.abs() + q.abs() + r.abs();
            if scale == 0.0 {
                continue;
            }
            p /= scale;
            q /= scale;
            r /= scale;
            let mut x = (p * p + q * q + r * r).sqrt();
            if p < 0.0 {
                x = -x;
            }
            if k > l {
                h[(k, k - 1)] = -x * scale;
                h[(k + 1, k - 1)] = 0.0;
                if not_last {
                    h[(k + 2, k - 1)] = 0.0;
                }
            }
            let v0 = p + x;
            let v1 = q;
            let v2 = r;
            let v_norm2 = v0 * v0 + v1 * v1 + v2 * v2;
            if v_norm2 == 0.0 {
                continue;
            }
            let beta = 2.0 / v_norm2;

            // Left multiply on rows k..=k+2 (or k+1), columns k..nn
            let j_start = if k > l { k } else { l };
            for j in j_start..nn {
                let mut dot = v0 * h[(k, j)] + v1 * h[(k + 1, j)];
                if not_last {
                    dot += v2 * h[(k + 2, j)];
                }
                let f = beta * dot;
                h[(k, j)] -= f * v0;
                h[(k + 1, j)] -= f * v1;
                if not_last {
                    h[(k + 2, j)] -= f * v2;
                }
            }

            // Right multiply on rows 0..min(k+4, nn), columns k..=k+2 (or k+1)
            let i_end = (k + 4).min(nn);
            for i in 0..i_end {
                let mut dot = v0 * h[(i, k)] + v1 * h[(i, k + 1)];
                if not_last {
                    dot += v2 * h[(i, k + 2)];
                }
                let f = beta * dot;
                h[(i, k)] -= f * v0;
                h[(i, k + 1)] -= f * v1;
                if not_last {
                    h[(i, k + 2)] -= f * v2;
                }
            }
        }
    }
    Ok(eigs)
}

// ============================================================================
// Complex Dense Matrix (C64, row-major)
// ============================================================================

#[derive(Clone, Debug, PartialEq)]
pub struct CMatrix {
    pub rows: usize,
    pub cols: usize,
    pub data: Vec<C64>,
}

impl CMatrix {
    pub fn zeros(rows: usize, cols: usize) -> Self {
        Self {
            rows,
            cols,
            data: vec![C64::ZERO; rows * cols],
        }
    }

    pub fn eye(n: usize) -> Self {
        let mut m = Self::zeros(n, n);
        for i in 0..n {
            m[(i, i)] = C64::ONE;
        }
        m
    }

    pub fn from_vec(rows: usize, cols: usize, data: Vec<C64>) -> Self {
        assert_eq!(rows * cols, data.len());
        Self { rows, cols, data }
    }

    pub fn submatrix(&self, r0: usize, r1: usize, c0: usize, c1: usize) -> Self {
        let nr = r1 - r0;
        let nc = c1 - c0;
        let mut out = Self::zeros(nr, nc);
        for r in 0..nr {
            for c in 0..nc {
                out[(r, c)] = self[(r0 + r, c0 + c)];
            }
        }
        out
    }

    pub fn set_submatrix(&mut self, r0: usize, c0: usize, src: &CMatrix) {
        for r in 0..src.rows {
            for c in 0..src.cols {
                self[(r0 + r, c0 + c)] = src[(r, c)];
            }
        }
    }

    pub fn hermitian(&self) -> Self {
        let mut out = Self::zeros(self.cols, self.rows);
        for r in 0..self.rows {
            for c in 0..self.cols {
                out[(c, r)] = self[(r, c)].conj();
            }
        }
        out
    }

    pub fn real_part(&self) -> Matrix {
        Matrix {
            rows: self.rows,
            cols: self.cols,
            data: self.data.iter().map(|z| z.re).collect(),
        }
    }

    pub fn imag_part(&self) -> Matrix {
        Matrix {
            rows: self.rows,
            cols: self.cols,
            data: self.data.iter().map(|z| z.im).collect(),
        }
    }

    pub fn scale(&self, s: C64) -> Self {
        Self {
            rows: self.rows,
            cols: self.cols,
            data: self.data.iter().map(|&v| v * s).collect(),
        }
    }

    pub fn add(&self, rhs: &CMatrix) -> Self {
        assert_eq!((self.rows, self.cols), (rhs.rows, rhs.cols));
        Self {
            rows: self.rows,
            cols: self.cols,
            data: self
                .data
                .iter()
                .zip(rhs.data.iter())
                .map(|(&a, &b)| a + b)
                .collect(),
        }
    }

    pub fn sub(&self, rhs: &CMatrix) -> Self {
        assert_eq!((self.rows, self.cols), (rhs.rows, rhs.cols));
        Self {
            rows: self.rows,
            cols: self.cols,
            data: self
                .data
                .iter()
                .zip(rhs.data.iter())
                .map(|(&a, &b)| a - b)
                .collect(),
        }
    }

    pub fn mul(&self, rhs: &CMatrix) -> Self {
        assert_eq!(self.cols, rhs.rows);
        let mut out = Self::zeros(self.rows, rhs.cols);
        for i in 0..self.rows {
            for k in 0..self.cols {
                let aik = self[(i, k)];
                if aik != C64::ZERO {
                    for j in 0..rhs.cols {
                        out[(i, j)] += aik * rhs[(k, j)];
                    }
                }
            }
        }
        out
    }

    pub fn mul_vec(&self, x: &[C64]) -> Vec<C64> {
        assert_eq!(self.cols, x.len());
        let mut out = vec![C64::ZERO; self.rows];
        for i in 0..self.rows {
            let mut s = C64::ZERO;
            for j in 0..self.cols {
                s += self[(i, j)] * x[j];
            }
            out[i] = s;
        }
        out
    }

    pub fn is_finite(&self) -> bool {
        self.data.iter().all(|z| z.is_finite())
    }

    pub fn max_abs(&self) -> f64 {
        let mut m = 0.0_f64;
        for &z in &self.data {
            if !z.is_finite() {
                return f64::INFINITY;
            }
            let a = z.abs();
            if a > m {
                m = a;
            }
        }
        m
    }

    pub fn norm1(&self) -> f64 {
        let scale = self.max_abs();
        if !scale.is_finite() {
            return f64::INFINITY;
        }
        if scale == 0.0 {
            return 0.0;
        }
        let mut max_col = 0.0_f64;
        for c in 0..self.cols {
            let mut s = 0.0;
            for r in 0..self.rows {
                s += (self[(r, c)] / scale).abs();
            }
            max_col = max_col.max(s);
        }
        scale * max_col
    }

    pub fn lu(&self) -> Option<(CMatrix, Vec<usize>, f64)> {
        assert_eq!(self.rows, self.cols);
        let n = self.rows;
        if n == 0 {
            return Some((self.clone(), Vec::new(), 1.0));
        }
        let scale = self.max_abs();
        if !scale.is_finite() || scale == 0.0 {
            return None;
        }
        let piv_tol = 1e-15 * scale;
        let mut lu = self.clone();
        let mut piv: Vec<usize> = (0..n).collect();
        let mut sign = 1.0;

        for k in 0..n {
            let mut max_row = k;
            let mut max_val = lu[(k, k)].abs();
            for i in (k + 1)..n {
                let v = lu[(i, k)].abs();
                if v > max_val {
                    max_val = v;
                    max_row = i;
                }
            }
            if !max_val.is_finite() || max_val <= piv_tol {
                return None;
            }
            if max_row != k {
                for j in 0..n {
                    let tmp = lu[(k, j)];
                    lu[(k, j)] = lu[(max_row, j)];
                    lu[(max_row, j)] = tmp;
                }
                piv.swap(k, max_row);
                sign = -sign;
            }
            let pivot = lu[(k, k)];
            for i in (k + 1)..n {
                let factor = lu[(i, k)] / pivot;
                lu[(i, k)] = factor;
                for j in (k + 1)..n {
                    let kj = lu[(k, j)];
                    lu[(i, j)] -= factor * kj;
                }
            }
        }
        Some((lu, piv, sign))
    }

    pub fn solve_vec(&self, b: &[C64]) -> Option<Vec<C64>> {
        assert_eq!(self.rows, self.cols);
        assert_eq!(self.rows, b.len());
        let n = self.rows;
        if n == 0 {
            return Some(Vec::new());
        }
        let (lu, piv, _) = self.lu()?;
        let mut x: Vec<C64> = (0..n).map(|i| b[piv[i]]).collect();
        for i in 1..n {
            let mut s = x[i];
            for j in 0..i {
                s -= lu[(i, j)] * x[j];
            }
            x[i] = s;
        }
        for i in (0..n).rev() {
            let mut s = x[i];
            for j in (i + 1)..n {
                s -= lu[(i, j)] * x[j];
            }
            x[i] = s / lu[(i, i)];
        }
        Some(x)
    }

    pub fn solve(&self, b: &CMatrix) -> Option<CMatrix> {
        assert_eq!(self.rows, self.cols);
        assert_eq!(self.rows, b.rows);
        let n = self.rows;
        let m = b.cols;
        if n == 0 {
            return Some(CMatrix::zeros(0, m));
        }
        let (lu, piv, _) = self.lu()?;
        let mut x = CMatrix::zeros(n, m);
        for col in 0..m {
            for i in 0..n {
                x[(i, col)] = b[(piv[i], col)];
            }
            for i in 1..n {
                let mut s = x[(i, col)];
                for j in 0..i {
                    s -= lu[(i, j)] * x[(j, col)];
                }
                x[(i, col)] = s;
            }
            for i in (0..n).rev() {
                let mut s = x[(i, col)];
                for j in (i + 1)..n {
                    s -= lu[(i, j)] * x[(j, col)];
                }
                x[(i, col)] = s / lu[(i, i)];
            }
        }
        Some(x)
    }

    pub fn inv(&self) -> Option<CMatrix> {
        self.solve(&CMatrix::eye(self.rows))
    }

    /// Complex least squares `min ||A x - b||_2` via real block embedding + SVD.
    pub fn lstsq_vec(&self, b: &[C64]) -> Vec<C64> {
        let m = self.rows;
        let n = self.cols;
        let mut ar = Matrix::zeros(2 * m, 2 * n);
        let mut br = vec![0.0; 2 * m];
        for i in 0..m {
            br[i] = b[i].re;
            br[m + i] = b[i].im;
            for j in 0..n {
                let z = self[(i, j)];
                ar[(i, j)] = z.re;
                ar[(i, n + j)] = -z.im;
                ar[(m + i, j)] = z.im;
                ar[(m + i, n + j)] = z.re;
            }
        }
        let xr = ar.lstsq_vec(&br);
        (0..n).map(|j| C64::new(xr[j], xr[n + j])).collect()
    }

    /// Complex matrix exponential with overflow protection via Padé [13/13] scaling and squaring.
    pub fn try_expm(&self) -> Result<CMatrix, String> {
        if self.rows != self.cols {
            return Err("CMatrix::expm requires square matrix".to_string());
        }
        let n = self.rows;
        if n == 0 {
            return Ok(CMatrix::zeros(0, 0));
        }
        if !self.is_finite() {
            return Err("NumericalOverflow: complex matrix contains non-finite entries".to_string());
        }
        let scale_m = self.max_abs();
        if scale_m == 0.0 {
            return Ok(CMatrix::eye(n));
        }
        let mut sn1 = 0.0_f64;
        for c in 0..n {
            let mut s = 0.0;
            for r in 0..n {
                s += (self[(r, c)] / scale_m).abs();
            }
            sn1 = sn1.max(s);
        }
        const B: [f64; 14] = [
            64764752532480000.0,
            32382376266240000.0,
            7771770303897600.0,
            1187353796428800.0,
            129060195264000.0,
            10559470521600.0,
            670442572800.0,
            33522128640.0,
            1323241920.0,
            40840800.0,
            960960.0,
            16380.0,
            182.0,
            1.0,
        ];
        const THETA_13: f64 = 5.371920351148152;
        let log2_ratio = scale_m.log2() + sn1.log2() - THETA_13.log2();
        if log2_ratio > 60.0 {
            return Err("NumericalOverflow: complex matrix norm too large for expm".to_string());
        }
        let s: u32 = if log2_ratio > 0.0 { log2_ratio.ceil() as u32 } else { 0 };
        let a = self.scale(C64::from_real(0.5_f64.powi(s as i32)));
        let eye = CMatrix::eye(n);
        let a2 = a.mul(&a);
        let a4 = a2.mul(&a2);
        let a6 = a2.mul(&a4);

        let u_inner = a6
            .scale(C64::from_real(B[13]))
            .add(&a4.scale(C64::from_real(B[11])))
            .add(&a2.scale(C64::from_real(B[9])));
        let u = a.mul(
            &a6.mul(&u_inner)
                .add(&a6.scale(C64::from_real(B[7])))
                .add(&a4.scale(C64::from_real(B[5])))
                .add(&a2.scale(C64::from_real(B[3])))
                .add(&eye.scale(C64::from_real(B[1]))),
        );

        let v_inner = a6
            .scale(C64::from_real(B[12]))
            .add(&a4.scale(C64::from_real(B[10])))
            .add(&a2.scale(C64::from_real(B[8])));
        let v = a6
            .mul(&v_inner)
            .add(&a6.scale(C64::from_real(B[6])))
            .add(&a4.scale(C64::from_real(B[4])))
            .add(&a2.scale(C64::from_real(B[2])))
            .add(&eye.scale(C64::from_real(B[0])));

        let p = v.add(&u);
        let q = v.sub(&u);
        let mut r = q.solve(&p).ok_or_else(|| "Complex Padé denominator singular".to_string())?;
        for _ in 0..s {
            r = r.mul(&r);
            if !r.is_finite() {
                return Err("NumericalOverflow: complex expm overflowed during squaring".to_string());
            }
        }
        Ok(r)
    }

    pub fn expm(&self) -> CMatrix {
        self.try_expm().unwrap_or_else(|_| {
            CMatrix::from_vec(self.rows, self.cols, vec![C64::new(f64::NAN, f64::NAN); self.rows * self.cols])
        })
    }

    /// Computes eigenvalues of a general complex square matrix with explicit convergence error.
    pub fn try_eigvals(&self) -> Result<Vec<C64>, String> {
        if self.rows != self.cols {
            return Err("CMatrix::eigvals requires square matrix".to_string());
        }
        if !self.is_finite() {
            return Err("CMatrix::eigvals: matrix contains non-finite entries".to_string());
        }
        let n = self.rows;
        if n == 0 {
            return Ok(Vec::new());
        }
        if n == 1 {
            return Ok(vec![self[(0, 0)]]);
        }
        if n == 2 {
            return Ok(ceigvals_2x2(self[(0, 0)], self[(0, 1)], self[(1, 0)], self[(1, 1)]));
        }
        let mut h = self.clone();
        balance_complex(&mut h);
        hessenberg_complex(&mut h);
        complex_qr(&mut h)
    }

    pub fn eigvals(&self) -> Vec<C64> {
        self.try_eigvals()
            .unwrap_or_else(|_| vec![C64::new(f64::NAN, f64::NAN); self.rows])
    }
}

impl Index<(usize, usize)> for CMatrix {
    type Output = C64;
    #[inline]
    fn index(&self, (r, c): (usize, usize)) -> &C64 {
        &self.data[r * self.cols + c]
    }
}

impl IndexMut<(usize, usize)> for CMatrix {
    #[inline]
    fn index_mut(&mut self, (r, c): (usize, usize)) -> &mut C64 {
        &mut self.data[r * self.cols + c]
    }
}

fn ceigvals_2x2(a: C64, b: C64, c: C64, d: C64) -> Vec<C64> {
    let b_mag = b.re.abs().max(b.im.abs());
    let c_mag = c.re.abs().max(c.im.abs());
    let (b_bal, c_bal) = if b_mag > 0.0 && c_mag > 0.0 && b.is_finite() && c.is_finite() {
        let eb = crate::math::complex::ilogb_f64(b_mag);
        let ec = crate::math::complex::ilogb_f64(c_mag);
        let k = (eb - ec) / 2;
        (
            C64::new(
                crate::math::complex::scalbn_f64(b.re, -k),
                crate::math::complex::scalbn_f64(b.im, -k),
            ),
            C64::new(
                crate::math::complex::scalbn_f64(c.re, k),
                crate::math::complex::scalbn_f64(c.im, k),
            ),
        )
    } else {
        (C64::ZERO, C64::ZERO)
    };
    let scale = a.abs().max(b_bal.abs()).max(c_bal.abs()).max(d.abs());
    if scale == 0.0 || !scale.is_finite() {
        return vec![C64::ZERO, C64::ZERO];
    }
    let exp = crate::math::complex::ilogb_f64(scale);
    let sc = |z: C64, e: i32| {
        C64::new(
            crate::math::complex::scalbn_f64(z.re, e),
            crate::math::complex::scalbn_f64(z.im, e),
        )
    };
    let as_ = sc(a, -exp);
    let bs_ = sc(b_bal, -exp);
    let cs_ = sc(c_bal, -exp);
    let ds_ = sc(d, -exp);
    let mid = (as_ + ds_) * 0.5;
    let half_diff = (as_ - ds_) * 0.5;
    let disc = (half_diff * half_diff + bs_ * cs_).sqrt();
    let p1 = mid + disc;
    let p2 = mid - disc;
    let r1 = if p1.abs() >= p2.abs() { p1 } else { p2 };
    let det = as_ * ds_ - bs_ * cs_;
    let r2 = if r1.abs() > 0.0 { det / r1 } else { C64::ZERO };
    vec![sc(r1, exp), sc(r2, exp)]
}

fn balance_complex(a: &mut CMatrix) {
    let n = a.rows;
    for _ in 0..40 {
        let mut converged = true;
        for i in 0..n {
            let mut r = 0.0_f64;
            let mut c = 0.0_f64;
            for j in 0..n {
                if j != i {
                    c = c.max(a[(j, i)].abs());
                    r = r.max(a[(i, j)].abs());
                }
            }
            if c.is_finite() && r.is_finite() && c > 0.0 && r > 0.0 {
                let ec = crate::math::complex::ilogb_f64(c);
                let er = crate::math::complex::ilogb_f64(r);
                let shift = (er - ec) / 2;
                if shift.abs() >= 1 {
                    converged = false;
                    for j in 0..n {
                        if j != i {
                            a[(i, j)] = C64::new(
                                crate::math::complex::scalbn_f64(a[(i, j)].re, -shift),
                                crate::math::complex::scalbn_f64(a[(i, j)].im, -shift),
                            );
                            a[(j, i)] = C64::new(
                                crate::math::complex::scalbn_f64(a[(j, i)].re, shift),
                                crate::math::complex::scalbn_f64(a[(j, i)].im, shift),
                            );
                        }
                    }
                }
            }
        }
        if converged {
            break;
        }
    }
}

fn hessenberg_complex(a: &mut CMatrix) {
    let n = a.rows;
    if n <= 2 {
        return;
    }
    for k in 0..(n - 2) {
        let m = n - k - 1;
        let mut x = vec![C64::ZERO; m];
        let mut norm_sq = 0.0;
        for i in 0..m {
            let v = a[(k + 1 + i, k)];
            x[i] = v;
            norm_sq += v.norm_sqr();
        }
        let norm = norm_sq.sqrt();
        if norm < 1e-30 {
            continue;
        }
        let phase = if x[0].abs() > 0.0 {
            x[0] / x[0].abs()
        } else {
            C64::ONE
        };
        let alpha = -phase * norm;
        x[0] -= alpha;
        let v_norm_sq: f64 = x.iter().map(|v| v.norm_sqr()).sum();
        if v_norm_sq < 1e-300 {
            continue;
        }
        let beta = 2.0 / v_norm_sq;

        // Left multiply: A[k+1..n, k..n] -= beta * v * (v^H * A[k+1..n, k..n])
        for j in k..n {
            let mut dot = C64::ZERO;
            for i in 0..m {
                dot += x[i].conj() * a[(k + 1 + i, j)];
            }
            let f = dot * beta;
            for i in 0..m {
                a[(k + 1 + i, j)] -= f * x[i];
            }
        }
        // Right multiply: A[0..n, k+1..n] -= beta * (A[0..n, k+1..n] * v) * v^H
        for i in 0..n {
            let mut dot = C64::ZERO;
            for j in 0..m {
                dot += a[(i, k + 1 + j)] * x[j];
            }
            let f = dot * beta;
            for j in 0..m {
                a[(i, k + 1 + j)] -= f * x[j].conj();
            }
        }
        for i in (k + 2)..n {
            a[(i, k)] = C64::ZERO;
        }
    }
}

fn complex_qr(h: &mut CMatrix) -> Result<Vec<C64>, String> {
    let n = h.rows;
    let mut eigs = Vec::with_capacity(n);
    let eps = 2.220446049250313e-16;
    let mut nn = n;
    let mut iter = 0usize;
    let max_iter = 120 * n;

    while nn > 0 {
        if nn == 1 {
            eigs.push(h[(0, 0)]);
            break;
        }
        let mut l = nn - 1;
        while l > 0 {
            let s = h[(l - 1, l - 1)].abs() + h[(l, l)].abs();
            let s = if s == 0.0 { 1.0 } else { s };
            if h[(l, l - 1)].abs() <= eps * s {
                h[(l, l - 1)] = C64::ZERO;
                break;
            }
            l -= 1;
        }
        if l == nn - 1 {
            eigs.push(h[(nn - 1, nn - 1)]);
            nn -= 1;
            iter = 0;
            continue;
        }

        iter += 1;
        if iter > max_iter {
            return Err(format!(
                "NoConvergence: complex QR failed to converge after {} iterations (remaining size {})",
                max_iter, nn
            ));
        }

        // Wilkinson shift from trailing 2x2 block
        let shift = if iter % 15 == 0 {
            let w = h[(nn - 1, nn - 2)].abs() + h[(nn - 2, nn - 1)].abs() + 1e-6;
            C64::new(0.75 * w, 0.4375 * w)
        } else {
            let e2 = ceigvals_2x2(
                h[(nn - 2, nn - 2)],
                h[(nn - 2, nn - 1)],
                h[(nn - 1, nn - 2)],
                h[(nn - 1, nn - 1)],
            );
            let d0 = (e2[0] - h[(nn - 1, nn - 1)]).abs();
            let d1 = (e2[1] - h[(nn - 1, nn - 1)]).abs();
            if d0 <= d1 { e2[0] } else { e2[1] }
        };

        // Shift H[l..nn, l..nn] -= shift * I
        for i in l..nn {
            h[(i, i)] -= shift;
        }

        // QR step via Givens rotations on active submatrix [l..nn, l..nn]
        let m = nn - l;
        let mut cs = vec![0.0_f64; m - 1];
        let mut sn = vec![C64::ZERO; m - 1];

        for k in 0..(m - 1) {
            let row = l + k;
            let a = h[(row, row)];
            let b = h[(row + 1, row)];
            let r = a.abs().hypot(b.abs());
            if r == 0.0 {
                cs[k] = 1.0;
                sn[k] = C64::ZERO;
                continue;
            }
            let c = a.abs() / r;
            let phase = if a.abs() > 0.0 {
                a / a.abs()
            } else {
                C64::ONE
            };
            let s = phase * b.conj() / r;
            cs[k] = c;
            sn[k] = s;
            // Apply G = [[c, s], [-conj(s), c]] on left to rows (row, row+1), cols row..nn
            for j in row..nn {
                let x = h[(row, j)];
                let y = h[(row + 1, j)];
                h[(row, j)] = x * c + s * y;
                h[(row + 1, j)] = -s.conj() * x + y * c;
            }
            h[(row + 1, row)] = C64::ZERO;
        }

        // Apply G^H = [[c, -s], [conj(s), c]] on right to cols (row, row+1)
        for k in 0..(m - 1) {
            let col = l + k;
            let c = cs[k];
            let s = sn[k];
            let i_end = (col + 2).min(nn);
            for i in l..i_end {
                let x = h[(i, col)];
                let y = h[(i, col + 1)];
                h[(i, col)] = x * c + s.conj() * y;
                h[(i, col + 1)] = -s * x + y * c;
            }
        }

        // Unshift
        for i in l..nn {
            h[(i, i)] += shift;
        }
    }
    Ok(eigs)
}
