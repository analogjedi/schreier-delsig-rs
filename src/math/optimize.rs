// SPDX-License-Identifier: MPL-2.0
//! Numerical optimization and root-finding routines (pure custom Rust):
//! - Brent's 1D root finder (`brent_root`)
//! - Brent's 1D minimization (`brent_min`)
//! - Nelder-Mead simplex optimizer (`nelder_mead`)
//! - Quadratic-penalty Nelder-Mead constrained minimizer (`minimize_constrained`)
//!   used by `synthesizeNTF` (opt >= 3) and `clans`.

/// Detailed result of a constrained/unconstrained optimization run, strictly separating
/// termination, constraint feasibility, and simplex/iterate convergence (resolving F09).
#[derive(Clone, Debug)]
pub struct OptResult {
    pub x: Vec<f64>,
    pub fval: f64,
    pub max_violation: f64,
    /// True iff `fval` is finite and all constraints satisfy `max_violation <= tol`.
    pub feasible: bool,
    /// True iff optimization actually ran (`outer_rounds > 0`), inner Nelder-Mead simplex converged
    /// within tolerance, outer step change stabilized (`<= 10 * tol`), and constraints are feasible.
    pub converged: bool,
    /// True iff the solver finished normally within its configured iteration budget.
    pub terminated: bool,
    pub iterations: usize,
}

/// Brent's method for finding a root of `f(x) = 0` in `[a, b]` where `f(a)` and `f(b)` have opposite signs.
pub fn brent_root<F: Fn(f64) -> f64>(
    f: F,
    mut a: f64,
    mut b: f64,
    tol: f64,
    max_iter: usize,
) -> Option<f64> {
    let mut fa = f(a);
    let mut fb = f(b);
    if fa == 0.0 {
        return Some(a);
    }
    if fb == 0.0 {
        return Some(b);
    }
    if fa * fb > 0.0 {
        return None;
    }

    let mut c = a;
    let mut fc = fa;
    let mut d = b - a;
    let mut e = d;

    for _ in 0..max_iter {
        if (fb > 0.0 && fc > 0.0) || (fb < 0.0 && fc < 0.0) {
            c = a;
            fc = fa;
            d = b - a;
            e = d;
        }
        if fc.abs() < fb.abs() {
            a = b;
            b = c;
            c = a;
            fa = fb;
            fb = fc;
            fc = fa;
        }
        let tol1 = 2.0 * 2.220446049250313e-16 * b.abs() + 0.5 * tol;
        let xm = 0.5 * (c - b);
        if xm.abs() <= tol1 || fb == 0.0 {
            return Some(b);
        }
        if e.abs() >= tol1 && fa.abs() > fb.abs() {
            let s = fb / fa;
            let (p, q) = if a == c {
                (2.0 * xm * s, 1.0 - s)
            } else {
                let q1 = fa / fc;
                let r1 = fb / fc;
                (
                    s * (2.0 * xm * q1 * (q1 - r1) - (b - a) * (r1 - 1.0)),
                    (q1 - 1.0) * (r1 - 1.0) * (s - 1.0),
                )
            };
            let (p, q) = if p > 0.0 { (p, -q) } else { (-p, q) };
            let min1 = 3.0 * xm * q - (tol1 * q).abs();
            let min2 = (e * q).abs();
            if 2.0 * p < min1.min(min2) {
                e = d;
                d = p / q;
            } else {
                d = xm;
                e = d;
            }
        } else {
            d = xm;
            e = d;
        }
        a = b;
        fa = fb;
        if d.abs() > tol1 {
            b += d;
        } else {
            b += tol1.copysign(xm);
        }
        fb = f(b);
    }
    // Only return Some if actually converged within tolerance
    let tol1 = 2.0 * 2.220446049250313e-16 * b.abs() + 0.5 * tol;
    if fb.abs() <= tol || (c - b).abs() <= 4.0 * tol1 {
        Some(b)
    } else {
        None
    }
}

/// Brent's 1D minimization on `[ax, bx]` (golden section + parabolic interpolation).
/// Returns `(x_min, f(x_min))`.
pub fn brent_min<F: Fn(f64) -> f64>(f: F, ax: f64, bx: f64, tol: f64, max_iter: usize) -> (f64, f64) {
    let cgold = 0.3819660112501051; // (3 - sqrt(5))/2
    let mut a = ax.min(bx);
    let mut b = ax.max(bx);
    let mut x = a + cgold * (b - a);
    let mut w = x;
    let mut v = x;
    let mut fx = f(x);
    let mut fw = fx;
    let mut fv = fx;
    let mut d = 0.0_f64;
    let mut e = 0.0_f64;

    for _ in 0..max_iter {
        let xm = 0.5 * (a + b);
        let tol1 = tol * x.abs() + 1e-12;
        let tol2 = 2.0 * tol1;
        if (x - xm).abs() <= tol2 - 0.5 * (b - a) {
            return (x, fx);
        }
        let mut use_golden = true;
        if e.abs() > tol1 {
            let r = (x - w) * (fx - fv);
            let mut q = (x - v) * (fx - fw);
            let mut p = (x - v) * q - (x - w) * r;
            q = 2.0 * (q - r);
            if q > 0.0 {
                p = -p;
            }
            q = q.abs();
            let etemp = e;
            e = d;
            if p.abs() < (0.5 * q * etemp).abs() && p > q * (a - x) && p < q * (b - x) {
                d = p / q;
                let u = x + d;
                if u - a < tol2 || b - u < tol2 {
                    d = tol1.copysign(xm - x);
                }
                use_golden = false;
            }
        }
        if use_golden {
            e = if x >= xm { a - x } else { b - x };
            d = cgold * e;
        }
        let u = if d.abs() >= tol1 {
            x + d
        } else {
            x + tol1.copysign(d)
        };
        let fu = f(u);
        if fu <= fx {
            if u >= x {
                a = x;
            } else {
                b = x;
            }
            v = w;
            fv = fw;
            w = x;
            fw = fx;
            x = u;
            fx = fu;
        } else {
            if u < x {
                a = u;
            } else {
                b = u;
            }
            if fu <= fw || w == x {
                v = w;
                fv = fw;
                w = u;
                fw = fu;
            } else if fu <= fv || v == x || v == w {
                v = u;
                fv = fu;
            }
        }
    }
    (x, fx)
}

/// Nelder-Mead simplex minimization returning `(x_best, f_best, converged, iterations_used)`.
pub fn nelder_mead_detailed<F: Fn(&[f64]) -> f64>(
    f: F,
    x0: &[f64],
    step: f64,
    tol: f64,
    max_iter: usize,
) -> (Vec<f64>, f64, bool, usize) {
    let n = x0.len();
    if n == 0 {
        return (Vec::new(), f(&[]), max_iter > 0, 0);
    }
    if max_iter == 0 {
        let fv = f(x0);
        return (x0.to_vec(), fv, false, 0);
    }

    let mut simplex: Vec<Vec<f64>> = Vec::with_capacity(n + 1);
    simplex.push(x0.to_vec());
    for i in 0..n {
        let mut v = x0.to_vec();
        let h = if v[i].abs() > 1e-8 {
            step * v[i].abs()
        } else {
            step
        };
        v[i] += h;
        simplex.push(v);
    }
    let mut vals: Vec<f64> = simplex.iter().map(|v| f(v)).collect();

    let alpha = 1.0;
    let gamma = 2.0;
    let rho = 0.5;
    let sigma = 0.5;

    let mut order: Vec<usize> = (0..=n).collect();
    let mut centroid = vec![0.0; n];
    let mut xr = vec![0.0; n];
    let mut xe = vec![0.0; n];
    let mut xc = vec![0.0; n];
    let mut converged = false;
    let mut iters_used = 0usize;

    for iter in 0..max_iter {
        iters_used = iter + 1;
        order.sort_by(|&a, &b| vals[a].partial_cmp(&vals[b]).unwrap_or(std::cmp::Ordering::Equal));
        let best = order[0];
        let worst = order[n];
        let second_worst = order[n - 1];

        let f_spread = (vals[worst] - vals[best]).abs();
        let mut x_spread = 0.0_f64;
        for &idx in &order[1..] {
            for j in 0..n {
                x_spread = x_spread.max((simplex[idx][j] - simplex[best][j]).abs());
            }
        }
        if f_spread.is_finite() && x_spread.is_finite() && f_spread <= tol && x_spread <= tol {
            converged = true;
            break;
        }

        // Centroid of all points except worst
        centroid.fill(0.0);
        for &idx in &order[..n] {
            for j in 0..n {
                centroid[j] += simplex[idx][j];
            }
        }
        let inv_n = 1.0 / (n as f64);
        for j in 0..n {
            centroid[j] *= inv_n;
        }

        // Reflection
        for j in 0..n {
            xr[j] = centroid[j] + alpha * (centroid[j] - simplex[worst][j]);
        }
        let fr = f(&xr);

        if fr < vals[second_worst] && fr >= vals[best] {
            simplex[worst].copy_from_slice(&xr);
            vals[worst] = fr;
            continue;
        }

        if fr < vals[best] {
            // Expansion
            for j in 0..n {
                xe[j] = centroid[j] + gamma * (xr[j] - centroid[j]);
            }
            let fe = f(&xe);
            if fe < fr {
                simplex[worst].copy_from_slice(&xe);
                vals[worst] = fe;
            } else {
                simplex[worst].copy_from_slice(&xr);
                vals[worst] = fr;
            }
            continue;
        }

        // Contraction
        if fr < vals[worst] {
            // Outside contraction
            for j in 0..n {
                xc[j] = centroid[j] + rho * (xr[j] - centroid[j]);
            }
            let fc = f(&xc);
            if fc <= fr {
                simplex[worst].copy_from_slice(&xc);
                vals[worst] = fc;
                continue;
            }
        } else {
            // Inside contraction
            for j in 0..n {
                xc[j] = centroid[j] + rho * (simplex[worst][j] - centroid[j]);
            }
            let fc = f(&xc);
            if fc < vals[worst] {
                simplex[worst].copy_from_slice(&xc);
                vals[worst] = fc;
                continue;
            }
        }

        // Shrink toward best
        let best_pt = simplex[best].clone();
        for &idx in &order[1..] {
            for j in 0..n {
                simplex[idx][j] = best_pt[j] + sigma * (simplex[idx][j] - best_pt[j]);
            }
            vals[idx] = f(&simplex[idx]);
        }
    }

    order.sort_by(|&a, &b| vals[a].partial_cmp(&vals[b]).unwrap_or(std::cmp::Ordering::Equal));
    let best = order[0];
    (simplex[best].clone(), vals[best], converged, iters_used)
}

/// Nelder-Mead simplex minimization (matches MATLAB `fminsearch`).
/// Returns `(x_best, f_best)`.
pub fn nelder_mead<F: Fn(&[f64]) -> f64>(
    f: F,
    x0: &[f64],
    step: f64,
    tol: f64,
    max_iter: usize,
) -> (Vec<f64>, f64) {
    let (x, fv, _, _) = nelder_mead_detailed(f, x0, step, tol, max_iter);
    (x, fv)
}

/// Nonlinear inequality-constrained minimizer using sequential quadratic-penalty + Nelder-Mead.
/// Minimizes `obj(x)` subject to `cons(x)[k] <= 0.0` for all `k`.
/// Strictly separates `terminated`, `feasible`, and `converged` (never reporting `converged = true`
/// when `outer_rounds == 0` or when the inner simplex did not converge!).
pub fn minimize_constrained_detailed<F, C>(
    obj: F,
    cons: C,
    x0: &[f64],
    tol: f64,
    outer_rounds: usize,
) -> OptResult
where
    F: Fn(&[f64]) -> f64,
    C: Fn(&[f64]) -> Vec<f64>,
{
    let mut x = x0.to_vec();
    let mut mu = 10.0_f64;
    let mut step = 0.08_f64;
    let n = x.len().max(1);
    let mut total_iters = 0usize;
    let mut last_inner_converged = false;
    let mut last_dx = f64::INFINITY;

    for round in 0..outer_rounds {
        let penalized = |z: &[f64]| -> f64 {
            let fval = obj(z);
            if !fval.is_finite() {
                return 1e30;
            }
            let c = cons(z);
            let mut pen = 0.0;
            for &ci in &c {
                if !ci.is_finite() {
                    return 1e30;
                }
                if ci > 0.0 {
                    pen += ci * ci + 0.1 * ci;
                }
            }
            fval + mu * pen
        };
        let (x_next, _, inner_conv, inner_iters) =
            nelder_mead_detailed(penalized, &x, step, tol * 0.1, 400 * n);
        total_iters += inner_iters;
        last_inner_converged = inner_conv;
        last_dx = x
            .iter()
            .zip(x_next.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        x = x_next;
        mu *= 6.0;
        step *= 0.55;
        if round >= 1 {
            let max_viol = cons(&x).into_iter().fold(0.0_f64, f64::max);
            if inner_conv && max_viol <= tol && last_dx <= 10.0 * tol {
                break;
            }
        }
    }
    let f_best = obj(&x);
    let c_vals = cons(&x);
    let any_nan = c_vals.iter().any(|v| !v.is_finite());
    let max_violation = if any_nan {
        f64::INFINITY
    } else {
        c_vals.into_iter().fold(0.0_f64, f64::max)
    };
    let feasible = f_best.is_finite() && max_violation <= tol;
    let converged = outer_rounds > 0 && feasible && last_inner_converged && last_dx <= 10.0 * tol.max(1e-15);
    OptResult {
        x,
        fval: f_best,
        max_violation,
        feasible,
        converged,
        terminated: true,
        iterations: total_iters,
    }
}

/// Backward-compatible wrapper returning `(x_best, f_best)`.
pub fn minimize_constrained<F, C>(
    obj: F,
    cons: C,
    x0: &[f64],
    tol: f64,
    outer_rounds: usize,
) -> (Vec<f64>, f64)
where
    F: Fn(&[f64]) -> f64,
    C: Fn(&[f64]) -> Vec<f64>,
{
    let r = minimize_constrained_detailed(obj, cons, x0, tol, outer_rounds);
    (r.x, r.fval)
}
