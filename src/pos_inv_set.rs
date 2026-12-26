// SPDX-License-Identifier: MPL-2.0
//! Complete port of Richard Schreier's `PosInvSet/` computational geometry and
//! **sound** Positively Invariant Set (PIS) stability verification suite.
//!
//! Soundness guarantees (resolving P0-1):
//! - Degenerate / lower-dimensional / empty-normal hulls are NEVER certified invariant.
//! - For 2D modulators (`order == 2`), `dsistest` checks the exact 3D piecewise-affine
//!   slabs of the joint state-input prism `P x [-u_max, +u_max]` across ALL quantizer
//!   switching planes (including intermediate switching inputs `u_sw = (th - c·v)/d1` when `D1 != 0`),
//!   evaluating BOTH sides (`th - eps` and `th + eps`) of every switching boundary!
//! - For `order >= 3`, where exact N-D switching-slab vertex enumeration is not performed,
//!   `dsistest` explicitly reports `CertificationStatus::UnknownUnsupportedDimension` and
//!   `is_invariant = false` — NEVER emitting a false mathematical certificate!

use crate::lti::try_partition_abcd;
use crate::math::Matrix;
use crate::simulation::simulate_dsm_abcd_opts;
use crate::utils::ds_quantize_scalar;

/// 2D point type used in `PosInvSet`.
pub type Pt2 = [f64; 2];

/// Rigorous mathematical certification status of a Positively Invariant Set check.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CertificationStatus {
    /// Mathematically verified with conservative rounding margin on every vertex of every
    /// piecewise-affine region of `P x [-umax, umax]`.
    CertifiedInvariant,
    /// Proven NOT positively invariant (counterexample vertex maps strictly outside `P`).
    NotInvariant,
    /// Mapped extreme points lie within the floating-point rounding uncertainty band of a facet,
    /// preventing conservative containment certification.
    UnknownNumericalUncertainty,
    /// Hull is degenerate or truncated (zero area / missing halfspaces / incomplete / non-finite).
    UnknownDegenerate,
    /// Order >= 3 heuristic hull cannot be soundly certified without exact N-D switching-slab enumeration.
    UnknownUnsupportedDimension,
}

impl CertificationStatus {
    pub fn as_str(&self) -> &'static str {
        match self {
            CertificationStatus::CertifiedInvariant => "certified_invariant",
            CertificationStatus::NotInvariant => "not_invariant",
            CertificationStatus::UnknownNumericalUncertainty => "unknown_numerical_uncertainty",
            CertificationStatus::UnknownDegenerate => "unknown_degenerate",
            CertificationStatus::UnknownUnsupportedDimension => "unknown_nd_unverified",
        }
    }
}

/// MATLAB `leftof(p, a, b)`:
/// Signed cross product `(b - a) x (p - a)`; positive if `p` is strictly left of `a -> b`.
#[inline]
pub fn leftof(p: Pt2, a: Pt2, b: Pt2) -> f64 {
    (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0])
}

/// MATLAB `hull2d(pts)`: exact 2D CCW convex hull via Andrew's monotone chain (`O(N log N)`).
pub fn hull2d(pts: &[Pt2]) -> Vec<Pt2> {
    if pts.len() <= 2 {
        return pts.to_vec();
    }
    let mut sorted: Vec<Pt2> = pts
        .iter()
        .copied()
        .filter(|p| p[0].is_finite() && p[1].is_finite())
        .collect();
    sorted.sort_by(|a, b| {
        a[0].partial_cmp(&b[0])
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| a[1].partial_cmp(&b[1]).unwrap_or(std::cmp::Ordering::Equal))
    });
    let mut uniq: Vec<Pt2> = Vec::with_capacity(sorted.len());
    for p in sorted {
        if let Some(last) = uniq.last() {
            if p[0] == last[0] && p[1] == last[1] {
                continue;
            }
        }
        uniq.push(p);
    }
    if uniq.len() <= 2 {
        return uniq;
    }

    let mut lower: Vec<Pt2> = Vec::new();
    for &p in &uniq {
        while lower.len() >= 2 && leftof(p, lower[lower.len() - 2], lower[lower.len() - 1]) <= 0.0 {
            lower.pop();
        }
        lower.push(p);
    }
    let mut upper: Vec<Pt2> = Vec::new();
    for &p in uniq.iter().rev() {
        while upper.len() >= 2 && leftof(p, upper[upper.len() - 2], upper[upper.len() - 1]) <= 0.0 {
            upper.pop();
        }
        upper.push(p);
    }
    lower.pop();
    upper.pop();
    lower.extend(upper);
    lower
}

/// Signed area of a CCW 2D polygon.
pub fn polygon_area_2d(poly: &[Pt2]) -> f64 {
    let n = poly.len();
    if n < 3 {
        return 0.0;
    }
    let mut a = 0.0;
    for i in 0..n {
        let j = (i + 1) % n;
        a += poly[i][0] * poly[j][1] - poly[j][0] * poly[i][1];
    }
    0.5 * a
}

/// MATLAB `outconvex2d(pts, hull)`:
/// Returns `true` for points strictly outside CCW 2D convex polygon `hull`.
pub fn outconvex2d(pts: &[Pt2], hull: &[Pt2], tol: f64) -> Vec<bool> {
    let m = hull.len();
    if m < 3 || polygon_area_2d(hull) <= 1e-12 {
        return vec![true; pts.len()];
    }
    pts.iter()
        .map(|&p| {
            if !p[0].is_finite() || !p[1].is_finite() {
                return true;
            }
            for i in 0..m {
                let a = hull[i];
                let b = hull[(i + 1) % m];
                let edge_len = (b[0] - a[0]).hypot(b[1] - a[1]).max(1e-15);
                if leftof(p, a, b) < -tol * edge_len {
                    return true;
                }
            }
            false
        })
        .collect()
}

/// MATLAB `dscut(poly, normal, offset)`:
/// Clips a CCW 2D convex polygon against `normal[0]*x + normal[1]*y <= offset` (Sutherland-Hodgman).
pub fn dscut_2d(poly: &[Pt2], normal: Pt2, offset: f64) -> Vec<Pt2> {
    let n = poly.len();
    if n == 0 {
        return Vec::new();
    }
    let val = |p: Pt2| -> f64 { normal[0] * p[0] + normal[1] * p[1] - offset };
    let mut out = Vec::new();
    for i in 0..n {
        let a = poly[i];
        let b = poly[(i + 1) % n];
        let fa = val(a);
        let fb = val(b);
        let a_in = fa <= 1e-12;
        let b_in = fb <= 1e-12;
        if a_in && b_in {
            out.push(b);
        } else if a_in && !b_in {
            let t = fa / (fa - fb);
            out.push([a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1])]);
        } else if !a_in && b_in {
            let t = fa / (fa - fb);
            out.push([a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1])]);
            out.push(b);
        }
    }
    hull2d(&out)
}

/// MATLAB `dssplit2d(hull, c_row, d1_u, thresh=0.0)`:
/// Splits a 2D convex polygon along `c_row·x + d1_u == thresh` into `(below_poly, above_poly)`.
pub fn dssplit2d(hull: &[Pt2], c_row: Pt2, d1_u: f64, thresh: f64) -> (Vec<Pt2>, Vec<Pt2>) {
    let rhs = thresh - d1_u;
    let below = dscut_2d(hull, c_row, rhs);
    let above = dscut_2d(hull, [-c_row[0], -c_row[1]], -rhs);
    (below, above)
}

/// MATLAB `dsexpand(hull, factor)`: expands a 2D convex polygon radially about its centroid.
pub fn dsexpand_2d(hull: &[Pt2], factor: f64) -> Vec<Pt2> {
    if hull.is_empty() {
        return Vec::new();
    }
    let n = hull.len() as f64;
    let cx = hull.iter().map(|p| p[0]).sum::<f64>() / n;
    let cy = hull.iter().map(|p| p[1]).sum::<f64>() / n;
    hull.iter()
        .map(|p| [cx + factor * (p[0] - cx), cy + factor * (p[1] - cy)])
        .collect()
}

/// MATLAB `dsmap(pts, abcd, u_val, nlev=2)`: one clock step of `ABCD` at constant input `u_val`.
pub fn dsmap(pts: &[Vec<f64>], abcd: &Matrix, u_val: f64, nlev: usize) -> Vec<Vec<f64>> {
    let Ok((a, b, c, d)) = try_partition_abcd(abcd, 2) else {
        return Vec::new();
    };
    let order = a.rows;
    if c.rows == 0 || b.cols < 2 || d.rows == 0 {
        return Vec::new();
    }
    let b1 = b.col(0);
    let b2 = b.col(1);
    let c_row = c.row(0);
    let d1 = d[(0, 0)];

    pts.iter()
        .map(|x| {
            let mut y = d1 * u_val;
            for j in 0..order {
                y += c_row[j] * x[j];
            }
            let v = ds_quantize_scalar(y, nlev);
            let mut x_next = vec![0.0; order];
            for i in 0..order {
                let mut acc = b1[i] * u_val + b2[i] * v;
                for j in 0..order {
                    acc += a[(i, j)] * x[j];
                }
                x_next[i] = acc;
            }
            x_next
        })
        .collect()
}

pub const MAX_QHULL_3D_POINTS: usize = 4_096;
pub const MAX_QHULL_3D_FACES: usize = 16_384;
/// Maximum uniform quantizer levels supported in PIS slab enumeration / simulation (R3-02).
pub const MAX_PIS_NLEV: usize = 65_536;

/// N-dimensional convex polytope represented by vertices and outward half-spaces `n_k · x <= d_k`.
#[derive(Clone, Debug)]
pub struct ConvexHullNd {
    pub dim: usize,
    pub vertices: Vec<Vec<f64>>,
    pub normals: Vec<Vec<f64>>,
    pub offsets: Vec<f64>,
    pub degenerate: bool,
    pub truncated: bool,
    pub max_input_violation: f64,
}

/// Fallible `qhull(pts)` that rejects empty, non-finite, truncated, or unverified hulls.
pub fn try_qhull(pts: &[Vec<f64>]) -> Result<ConvexHullNd, String> {
    if pts.is_empty() {
        return Err("qhull: point set is empty".to_string());
    }
    let dim = pts[0].len();
    if dim < 2 {
        return Err(format!("qhull: dimension must be >= 2, got {}", dim));
    }
    if pts.iter().any(|p| p.len() != dim || p.iter().any(|v| !v.is_finite())) {
        return Err("qhull: points have inconsistent dimension or non-finite coordinates".to_string());
    }
    if dim == 3 && pts.len() > MAX_QHULL_3D_POINTS {
        return Err(format!(
            "qhull: 3D point count {} exceeds exact hull limit {}",
            pts.len(),
            MAX_QHULL_3D_POINTS
        ));
    }
    let hull = qhull(pts);
    if hull.truncated {
        return Err(format!(
            "qhull: hull truncated or failed input containment check (max_input_violation={:.3e})",
            hull.max_input_violation
        ));
    }
    if hull.degenerate {
        return Err("qhull: point cloud is degenerate (lower-dimensional / collinear / coplanar)".to_string());
    }
    Ok(hull)
}

/// MATLAB `qhull(pts)`: computes vertices and halfspace inequalities `normals[k] · x <= offsets[k]`.
pub fn qhull(pts: &[Vec<f64>]) -> ConvexHullNd {
    if pts.is_empty() {
        return ConvexHullNd {
            dim: 0,
            vertices: Vec::new(),
            normals: Vec::new(),
            offsets: Vec::new(),
            degenerate: true,
            truncated: false,
            max_input_violation: 0.0,
        };
    }
    let dim = pts[0].len();
    if dim == 0 || pts.iter().any(|p| p.len() != dim || p.iter().any(|v| !v.is_finite())) {
        return ConvexHullNd {
            dim,
            vertices: Vec::new(),
            normals: Vec::new(),
            offsets: Vec::new(),
            degenerate: true,
            truncated: false,
            max_input_violation: f64::NAN,
        };
    }
    if dim == 2 {
        let p2: Vec<Pt2> = pts.iter().map(|v| [v[0], v[1]]).collect();
        let h = hull2d(&p2);
        let diam = p2
            .iter()
            .fold([f64::INFINITY, f64::NEG_INFINITY, f64::INFINITY, f64::NEG_INFINITY], |acc, p| {
                [acc[0].min(p[0]), acc[1].max(p[0]), acc[2].min(p[1]), acc[3].max(p[1])]
            });
        let scale = (diam[1] - diam[0]).hypot(diam[3] - diam[2]).max(1e-15);
        let area = polygon_area_2d(&h);
        if h.len() < 3 || area <= 1e-14 * scale * scale {
            return ConvexHullNd {
                dim: 2,
                vertices: h.into_iter().map(|p| vec![p[0], p[1]]).collect(),
                normals: Vec::new(),
                offsets: Vec::new(),
                degenerate: true,
                truncated: false,
                max_input_violation: 0.0,
            };
        }
        let mut normals = Vec::with_capacity(h.len());
        let mut offsets = Vec::with_capacity(h.len());
        for i in 0..h.len() {
            let a = h[i];
            let b = h[(i + 1) % h.len()];
            let dx = b[0] - a[0];
            let dy = b[1] - a[1];
            let len = dx.hypot(dy).max(1e-30);
            let n = vec![dy / len, -dx / len];
            let d = (n[0] * a[0] + n[1] * a[1]).max(n[0] * b[0] + n[1] * b[1]);
            normals.push(n);
            offsets.push(d);
        }
        let mut max_in_viol = 0.0_f64;
        for p in pts {
            for (n, &d) in normals.iter().zip(offsets.iter()) {
                let v = n[0] * p[0] + n[1] * p[1] - d;
                if v > max_in_viol {
                    max_in_viol = v;
                }
            }
        }
        return ConvexHullNd {
            dim: 2,
            vertices: h.into_iter().map(|p| vec![p[0], p[1]]).collect(),
            normals,
            offsets,
            degenerate: false,
            truncated: max_in_viol > 1e-7 * scale,
            max_input_violation: max_in_viol,
        };
    }

    if dim == 3 {
        return qhull_3d(pts);
    }

    // General N-D supporting polytope (dim >= 4) — outer bounding halfspace approximation
    let mut centroid = vec![0.0; dim];
    for p in pts {
        for j in 0..dim {
            centroid[j] += p[j];
        }
    }
    for c in &mut centroid {
        *c /= pts.len() as f64;
    }

    let mut degenerate = pts.len() <= dim;
    for j in 0..dim {
        let lo = pts.iter().map(|p| p[j]).fold(f64::INFINITY, f64::min);
        let hi = pts.iter().map(|p| p[j]).fold(f64::NEG_INFINITY, f64::max);
        if (hi - lo) <= 1e-12 {
            degenerate = true;
        }
    }

    let mut dirs: Vec<Vec<f64>> = Vec::new();
    for i in 0..dim {
        let mut d_pos = vec![0.0; dim];
        d_pos[i] = 1.0;
        let mut d_neg = vec![0.0; dim];
        d_neg[i] = -1.0;
        dirs.push(d_pos);
        dirs.push(d_neg);
    }
    let inv_s2 = std::f64::consts::FRAC_1_SQRT_2;
    for i in 0..dim {
        for j in (i + 1)..dim {
            for &si in &[-1.0, 1.0] {
                for &sj in &[-1.0, 1.0] {
                    let mut d = vec![0.0; dim];
                    d[i] = si * inv_s2;
                    d[j] = sj * inv_s2;
                    dirs.push(d);
                }
            }
        }
    }
    let stride = (pts.len() / 64).max(1);
    for p in pts.iter().step_by(stride) {
        let mut d: Vec<f64> = (0..dim).map(|j| p[j] - centroid[j]).collect();
        let norm = d.iter().map(|v| v * v).sum::<f64>().sqrt();
        if norm > 1e-12 {
            for v in &mut d {
                *v /= norm;
            }
            dirs.push(d);
        }
    }

    let mut normals = Vec::with_capacity(dirs.len());
    let mut offsets = Vec::with_capacity(dirs.len());
    let mut extreme_idx = Vec::new();
    for dir in dirs {
        let mut best_val = f64::NEG_INFINITY;
        let mut best_i = 0usize;
        for (idx, p) in pts.iter().enumerate() {
            let dot: f64 = dir.iter().zip(p.iter()).map(|(a, b)| a * b).sum();
            if dot > best_val {
                best_val = dot;
                best_i = idx;
            }
        }
        normals.push(dir);
        offsets.push(best_val);
        extreme_idx.push(best_i);
    }
    extreme_idx.sort_unstable();
    extreme_idx.dedup();
    let vertices: Vec<Vec<f64>> = extreme_idx.into_iter().map(|i| pts[i].clone()).collect();

    ConvexHullNd {
        dim,
        vertices,
        normals,
        offsets,
        degenerate,
        // dim >= 4 uses a fixed directional template rather than exact V/H enumeration
        truncated: true,
        max_input_violation: 0.0,
    }
}

/// Exact 3D incremental convex hull (beneath-beyond facets) with cached face planes
/// and mandatory post-construction containment verification over all input points.
fn qhull_3d(pts: &[Vec<f64>]) -> ConvexHullNd {
    let n = pts.len();
    if n < 4 {
        return ConvexHullNd {
            dim: 3,
            vertices: pts.to_vec(),
            normals: Vec::new(),
            offsets: Vec::new(),
            degenerate: true,
            truncated: false,
            max_input_violation: 0.0,
        };
    }
    if n > MAX_QHULL_3D_POINTS {
        return ConvexHullNd {
            dim: 3,
            vertices: Vec::new(),
            normals: Vec::new(),
            offsets: Vec::new(),
            degenerate: true,
            truncated: true,
            max_input_violation: f64::INFINITY,
        };
    }

    let sub = |a: &[f64], b: &[f64]| -> [f64; 3] { [a[0] - b[0], a[1] - b[1], a[2] - b[2]] };
    let cross = |u: [f64; 3], v: [f64; 3]| -> [f64; 3] {
        [
            u[1] * v[2] - u[2] * v[1],
            u[2] * v[0] - u[0] * v[2],
            u[0] * v[1] - u[1] * v[0],
        ]
    };
    let dot = |u: [f64; 3], v: [f64; 3]| -> f64 { u[0] * v[0] + u[1] * v[1] + u[2] * v[2] };
    let norm = |u: [f64; 3]| -> f64 { dot(u, u).sqrt() };

    let mut lo = [f64::INFINITY; 3];
    let mut hi = [f64::NEG_INFINITY; 3];
    for p in pts {
        for k in 0..3 {
            lo[k] = lo[k].min(p[k]);
            hi[k] = hi[k].max(p[k]);
        }
    }
    let diam = ((hi[0] - lo[0]).powi(2) + (hi[1] - lo[1]).powi(2) + (hi[2] - lo[2]).powi(2))
        .sqrt()
        .max(1e-30);

    // Pick initial maximally separated pair along widest coordinate axis
    let axis = if (hi[1] - lo[1]) > (hi[0] - lo[0]) && (hi[1] - lo[1]) >= (hi[2] - lo[2]) {
        1
    } else if (hi[2] - lo[2]) > (hi[0] - lo[0]) {
        2
    } else {
        0
    };
    let mut i0 = 0usize;
    let mut i1 = 0usize;
    for i in 1..n {
        if pts[i][axis] < pts[i0][axis] {
            i0 = i;
        }
        if pts[i][axis] > pts[i1][axis] {
            i1 = i;
        }
    }
    if i0 == i1 {
        i1 = (i0 + 1) % n;
    }
    let d01 = sub(&pts[i1], &pts[i0]);
    let mut i2 = 0usize;
    let mut best_d2 = -1.0;
    for i in 0..n {
        if i == i0 || i == i1 {
            continue;
        }
        let area = norm(cross(d01, sub(&pts[i], &pts[i0])));
        if area > best_d2 {
            best_d2 = area;
            i2 = i;
        }
    }
    let n012 = cross(d01, sub(&pts[i2], &pts[i0]));
    let mut i3 = 0usize;
    let mut best_d3 = -1.0;
    for i in 0..n {
        if i == i0 || i == i1 || i == i2 {
            continue;
        }
        let vol = dot(n012, sub(&pts[i], &pts[i0])).abs();
        if vol > best_d3 {
            best_d3 = vol;
            i3 = i;
        }
    }
    if best_d3 <= 1e-13 * diam * diam * diam {
        return ConvexHullNd {
            dim: 3,
            vertices: pts.to_vec(),
            normals: Vec::new(),
            offsets: Vec::new(),
            degenerate: true,
            truncated: false,
            max_input_violation: 0.0,
        };
    }

    let center = [
        0.25 * (pts[i0][0] + pts[i1][0] + pts[i2][0] + pts[i3][0]),
        0.25 * (pts[i0][1] + pts[i1][1] + pts[i2][1] + pts[i3][1]),
        0.25 * (pts[i0][2] + pts[i1][2] + pts[i2][2] + pts[i3][2]),
    ];

    // Store (vertex indices, outward unit normal, plane offset) per face
    let make_face = |mut f: [usize; 3]| -> Option<([usize; 3], [f64; 3], f64)> {
        let mut nv = cross(sub(&pts[f[1]], &pts[f[0]]), sub(&pts[f[2]], &pts[f[0]]));
        let to_c = [
            center[0] - pts[f[0]][0],
            center[1] - pts[f[0]][1],
            center[2] - pts[f[0]][2],
        ];
        if dot(nv, to_c) > 0.0 {
            f.swap(1, 2);
            nv = [-nv[0], -nv[1], -nv[2]];
        }
        let nlen = norm(nv);
        if nlen <= 1e-15 * diam * diam {
            return None;
        }
        let un = [nv[0] / nlen, nv[1] / nlen, nv[2] / nlen];
        let d0 = un[0] * pts[f[0]][0] + un[1] * pts[f[0]][1] + un[2] * pts[f[0]][2];
        let d1 = un[0] * pts[f[1]][0] + un[1] * pts[f[1]][1] + un[2] * pts[f[1]][2];
        let d2 = un[0] * pts[f[2]][0] + un[1] * pts[f[2]][1] + un[2] * pts[f[2]][2];
        Some((f, un, d0.max(d1).max(d2)))
    };

    let mut faces: Vec<([usize; 3], [f64; 3], f64)> = Vec::with_capacity(2 * n);
    for raw in [[i0, i1, i2], [i0, i1, i3], [i1, i2, i3], [i2, i0, i3]] {
        if let Some(fd) = make_face(raw) {
            faces.push(fd);
        }
    }

    let mut order_idx: Vec<usize> = (0..n)
        .filter(|&i| i != i0 && i != i1 && i != i2 && i != i3)
        .collect();
    order_idx.sort_by(|&a, &b| {
        let da = (pts[a][0] - center[0]).powi(2)
            + (pts[a][1] - center[1]).powi(2)
            + (pts[a][2] - center[2]).powi(2);
        let db = (pts[b][0] - center[0]).powi(2)
            + (pts[b][1] - center[1]).powi(2)
            + (pts[b][2] - center[2]).powi(2);
        db.partial_cmp(&da).unwrap_or(std::cmp::Ordering::Equal)
    });

    let vis_tol = 1e-11 * diam;
    let mut truncated = false;
    let mut visible: Vec<bool> = Vec::new();
    let mut edge_set: std::collections::HashSet<(usize, usize)> = std::collections::HashSet::new();
    let mut vis_edges: Vec<(usize, usize)> = Vec::new();

    for p_idx in order_idx {
        let p = &pts[p_idx];
        let p_arr = [p[0], p[1], p[2]];
        visible.clear();
        visible.resize(faces.len(), false);
        let mut any_vis = false;
        for (fi, &(_, un, off)) in faces.iter().enumerate() {
            if dot(un, p_arr) - off > vis_tol {
                visible[fi] = true;
                any_vis = true;
            }
        }
        if !any_vis {
            continue;
        }
        edge_set.clear();
        vis_edges.clear();
        for (fi, &(f, _, _)) in faces.iter().enumerate() {
            if visible[fi] {
                for &(u, v) in &[(f[0], f[1]), (f[1], f[2]), (f[2], f[0])] {
                    edge_set.insert((u, v));
                    vis_edges.push((u, v));
                }
            }
        }
        let mut new_faces: Vec<([usize; 3], [f64; 3], f64)> = Vec::with_capacity(faces.len() + 16);
        for (fi, &fd) in faces.iter().enumerate() {
            if !visible[fi] {
                new_faces.push(fd);
            }
        }
        for &(a, b) in &vis_edges {
            if !edge_set.contains(&(b, a)) {
                if let Some(fd) = make_face([a, b, p_idx]) {
                    new_faces.push(fd);
                }
            }
        }
        faces = new_faces;
        if faces.len() > MAX_QHULL_3D_FACES {
            truncated = true;
            break;
        }
    }

    let mut vert_idx: Vec<usize> = faces.iter().flat_map(|(f, _, _)| f.iter().copied()).collect();
    vert_idx.sort_unstable();
    vert_idx.dedup();
    let vertices: Vec<Vec<f64>> = vert_idx.into_iter().map(|i| pts[i].clone()).collect();

    let mut normals = Vec::with_capacity(faces.len());
    let mut offsets = Vec::with_capacity(faces.len());
    for &(_, un, off) in &faces {
        normals.push(vec![un[0], un[1], un[2]]);
        offsets.push(off);
    }

    // Independent containment check over EVERY input point
    let mut max_input_violation = 0.0_f64;
    for p in pts {
        let p_arr = [p[0], p[1], p[2]];
        for &(_, un, off) in &faces {
            let v = dot(un, p_arr) - off;
            if v > max_input_violation {
                max_input_violation = v;
            }
        }
    }
    if max_input_violation > 1e-7 * diam {
        truncated = true;
    }

    let degenerate = normals.len() < 4;
    ConvexHullNd {
        dim: 3,
        vertices,
        normals,
        offsets,
        degenerate,
        truncated,
        max_input_violation,
    }
}

/// MATLAB `outsideConvex(pts, hull)`: tests N-D points against halfspace polytope `hull`.
pub fn outside_convex(pts: &[Vec<f64>], hull: &ConvexHullNd, tol: f64) -> Vec<bool> {
    if hull.degenerate || hull.normals.is_empty() {
        return vec![true; pts.len()];
    }
    pts.iter()
        .map(|p| {
            if p.len() != hull.dim || p.iter().any(|v| !v.is_finite()) {
                return true;
            }
            for (n, &d) in hull.normals.iter().zip(hull.offsets.iter()) {
                let val: f64 = n.iter().zip(p.iter()).map(|(a, b)| a * b).sum();
                if val > d + tol {
                    return true;
                }
            }
            false
        })
        .collect()
}

/// Result of `dsistest` (sound Positively Invariant Set verification).
#[derive(Clone, Debug)]
pub struct PisTestResult {
    pub certification: CertificationStatus,
    /// `true` ONLY when `certification == CertificationStatus::CertifiedInvariant`!
    pub is_invariant: bool,
    pub max_violation: f64,
    pub tested_points: usize,
    pub outside_count: usize,
}

/// Return `(threshold, level_below, level_above)` for every switching threshold of an `nlev`-level
/// uniform symmetric quantizer with output levels `-(nlev-1), -(nlev-3), ..., +(nlev-1)`.
fn quantizer_transitions(nlev: usize) -> Vec<(f64, f64, f64)> {
    if !(2..=MAX_PIS_NLEV).contains(&nlev) {
        return Vec::new();
    }
    let m_max = (nlev - 1) as isize;
    (0..(nlev - 1))
        .map(|idx| {
            let k = idx as isize;
            let v_lo = (2 * k - m_max) as f64;
            let v_hi = v_lo + 2.0;
            let th = 0.5 * (v_lo + v_hi);
            (th, v_lo, v_hi)
        })
        .collect()
}

/// Scale-invariant enumeration of ALL extreme mapped image points of the exact 3D joint prism
/// `poly x [-u_max, +u_max]` partitioned by ALL quantizer switching planes `c·x + d1·u = th`.
///
/// Soundness properties (resolving F01):
/// - Normalizes input `w = u / u_max in [-1, 1]` with `b1_eff = B1 * u_max`, `d1_eff = D1 * u_max`
///   so input rescaling `(B1 / S, D1 / S, u_max * S)` produces identical geometry with zero
///   absolute coefficient cutoff on `D1`.
/// - Directly enumerates all 3D slab vertices without polygon-area pruning:
///   1. Polygon vertices on caps `w = ±1` (with uncertainty-aware dual branch evaluation near thresholds),
///   2. Edge-threshold intersections along every polygon edge on caps `w = ±1` (both exact quantizer levels
///      and uncertainty-bracketed interpolation parameter `[t - dt, t + dt]`),
///   3. Vertical-edge intersections `(p_i, w_sw)` for every nonzero `d1_eff` (`d1_eff != 0.0`) with
///      both exact quantizer levels and uncertainty-bracketed `[w_sw - dw, w_sw + dw]`.
fn mapped_extremes_2d_joint(
    poly: &[Pt2],
    a: &Matrix,
    b1: &[f64],
    b2: &[f64],
    c_row: &[f64],
    d1: f64,
    u_max: f64,
    nlev: usize,
) -> Vec<Pt2> {
    let transitions = quantizer_transitions(nlev);
    let b1_eff = [b1[0] * u_max, b1[1] * u_max];
    let d1_eff = d1 * u_max;
    if !b1_eff[0].is_finite() || !b1_eff[1].is_finite() || !d1_eff.is_finite() {
        return vec![[f64::NAN, f64::NAN]];
    }
    let w_caps: &[f64] = if u_max == 0.0 { &[0.0] } else { &[-1.0, 1.0] };
    let map_pt = |p: Pt2, w: f64, v_q: f64| -> Pt2 {
        [
            a[(0, 0)] * p[0] + a[(0, 1)] * p[1] + b1_eff[0] * w + b2[0] * v_q,
            a[(1, 0)] * p[0] + a[(1, 1)] * p[1] + b1_eff[1] * w + b2[1] * v_q,
        ]
    };

    let m = poly.len();
    let mut image_pts: Vec<Pt2> = Vec::with_capacity(m * (2 + 4 * transitions.len()));

    // 1. Cap vertices (w = -1, +1) and cap edge-threshold intersections
    for &w in w_caps {
        let d_w = d1_eff * w;
        for i in 0..m {
            let p = poly[i];
            let cp_abs = (c_row[0] * p[0]).abs() + (c_row[1] * p[1]).abs() + d_w.abs();
            let eps_y = 64.0 * f64::EPSILON * cp_abs.max(1.0);
            let yp = c_row[0] * p[0] + c_row[1] * p[1] + d_w;
            image_pts.push(map_pt(p, w, ds_quantize_scalar(yp, nlev)));
            for &(th, v_lo, v_hi) in &transitions {
                if (yp - th).abs() <= eps_y + 1e-12 * th.abs().max(1.0) {
                    image_pts.push(map_pt(p, w, v_lo));
                    image_pts.push(map_pt(p, w, v_hi));
                }
            }

            // Edge p -> q against every threshold on cap w
            let q = poly[(i + 1) % m];
            let yq = c_row[0] * q[0] + c_row[1] * q[1] + d_w;
            let cq_abs = (c_row[0] * q[0]).abs() + (c_row[1] * q[1]).abs() + d_w.abs();
            for &(th, v_lo, v_hi) in &transitions {
                let fa = yp - th;
                let fb = yq - th;
                let scale_y = (cp_abs + cq_abs + th.abs()).max(1.0);
                let tol_y = 64.0 * f64::EPSILON * scale_y;
                if (fa <= tol_y && fb >= -tol_y) || (fa >= -tol_y && fb <= tol_y) {
                    let denom = fa - fb;
                    if denom.abs() > 0.0 {
                        let t = (fa / denom).clamp(0.0, 1.0);
                        let dt = (32.0 * f64::EPSILON * scale_y / denom.abs()).min(1.0);
                        for &tc in &[(t - dt).clamp(0.0, 1.0), (t + dt).clamp(0.0, 1.0)] {
                            let pint = [p[0] + tc * (q[0] - p[0]), p[1] + tc * (q[1] - p[1])];
                            image_pts.push(map_pt(pint, w, v_lo));
                            image_pts.push(map_pt(pint, w, v_hi));
                        }
                    } else {
                        // Entire edge lies on threshold
                        image_pts.push(map_pt(p, w, v_lo));
                        image_pts.push(map_pt(p, w, v_hi));
                        image_pts.push(map_pt(q, w, v_lo));
                        image_pts.push(map_pt(q, w, v_hi));
                    }
                }
            }
        }
    }

    // 2. Vertical edges of prism P x [-1, 1] cut by switching planes for EVERY nonzero d1_eff
    if d1_eff != 0.0 && u_max > 0.0 {
        for &p in poly {
            let cp = c_row[0] * p[0] + c_row[1] * p[1];
            let cp_abs = (c_row[0] * p[0]).abs() + (c_row[1] * p[1]).abs();
            for &(th, v_lo, v_hi) in &transitions {
                let y_min = (cp - d1_eff.abs()) - th;
                let y_max = (cp + d1_eff.abs()) - th;
                let scale_y = (cp_abs + d1_eff.abs() + th.abs()).max(1.0);
                let tol_y = 64.0 * f64::EPSILON * scale_y;
                if y_min <= tol_y && y_max >= -tol_y {
                    let w_raw = (th - cp) / d1_eff;
                    if w_raw.is_finite() {
                        let dw = (32.0 * f64::EPSILON * scale_y / d1_eff.abs()).min(2.0);
                        if w_raw + dw >= -1.0 && w_raw - dw <= 1.0 {
                            let w_lo = (w_raw - dw).clamp(-1.0, 1.0);
                            let w_hi = (w_raw + dw).clamp(-1.0, 1.0);
                            image_pts.push(map_pt(p, w_lo, v_lo));
                            image_pts.push(map_pt(p, w_lo, v_hi));
                            if (w_hi - w_lo).abs() > 0.0 {
                                image_pts.push(map_pt(p, w_hi, v_lo));
                                image_pts.push(map_pt(p, w_hi, v_hi));
                            }
                        }
                    } else {
                        // Extreme ill-conditioning on vertical edge: conservatively include both caps with both levels
                        for &w_cap in &[-1.0, 1.0] {
                            image_pts.push(map_pt(p, w_cap, v_lo));
                            image_pts.push(map_pt(p, w_cap, v_hi));
                        }
                    }
                }
            }
        }
    }

    image_pts
}

/// MATLAB `dsistest(hull, ABCD, umax, nlev=2)`:
/// Sound Positively Invariant Set verifier.
///
/// - Rejects degenerate / truncated / zero-area / empty-normal / non-finite hulls (`UnknownDegenerate`).
/// - Rejects `D2 != 0` algebraic quantizer loops.
/// - For `order == 2`, exhaustively checks EVERY vertex of EVERY piecewise-affine slab in
///   normalized `P x [-1, +1]` (both sides of every threshold + uncertainty-bracketed `w_sw`
///   for every nonzero `D1 * umax`), issuing `CertifiedInvariant` ONLY when `max_violation <= -err_bound`
///   (conservative containment outside worst-case rounding error), `NotInvariant` when
///   `max_violation > err_bound`, and `UnknownNumericalUncertainty` otherwise.
/// - For `order >= 3`, checks sampled vertices to detect counterexamples (`NotInvariant`), and
///   otherwise returns `UnknownUnsupportedDimension` (`is_invariant = false`).
pub fn dsistest(hull: &ConvexHullNd, abcd: &Matrix, umax: f64, nlev: usize) -> PisTestResult {
    if !umax.is_finite()
        || umax < 0.0
        || !(2..=MAX_PIS_NLEV).contains(&nlev)
        || hull.degenerate
        || hull.truncated
        || hull.normals.is_empty()
        || hull.vertices.is_empty()
    {
        return PisTestResult {
            certification: CertificationStatus::UnknownDegenerate,
            is_invariant: false,
            max_violation: f64::NAN,
            tested_points: 0,
            outside_count: 0,
        };
    }
    let Ok((a, b, c, d)) = try_partition_abcd(abcd, 2) else {
        return PisTestResult {
            certification: CertificationStatus::UnknownDegenerate,
            is_invariant: false,
            max_violation: f64::NAN,
            tested_points: 0,
            outside_count: 0,
        };
    };
    let order = a.rows;
    if order != hull.dim || c.rows != 1 || b.cols != 2 || d.rows != 1 || d[(0, 1)] != 0.0 {
        return PisTestResult {
            certification: CertificationStatus::UnknownDegenerate,
            is_invariant: false,
            max_violation: f64::NAN,
            tested_points: 0,
            outside_count: 0,
        };
    }

    let b1 = b.col(0);
    let b2 = b.col(1);
    let c_row = c.row(0);
    let d1 = d[(0, 0)];

    if order == 2 {
        let poly: Vec<Pt2> = hull.vertices.iter().map(|v| [v[0], v[1]]).collect();
        let max_coord = poly
            .iter()
            .fold(0.0_f64, |acc, p| acc.max(p[0].abs()).max(p[1].abs()));
        if poly.len() < 3 || !max_coord.is_finite() || polygon_area_2d(&poly) <= 1e-14 * max_coord.max(1e-15).powi(2) {
            return PisTestResult {
                certification: CertificationStatus::UnknownDegenerate,
                is_invariant: false,
                max_violation: f64::NAN,
                tested_points: 0,
                outside_count: 0,
            };
        }
        let img = mapped_extremes_2d_joint(&poly, &a, &b1, &b2, c_row, d1, umax, nlev);
        let a_norm = a[(0, 0)].abs() + a[(0, 1)].abs() + a[(1, 0)].abs() + a[(1, 1)].abs();
        let b1_eff_norm = (b1[0] * umax).abs() + (b1[1] * umax).abs();
        let b2_norm = (b2[0].abs() + b2[1].abs()) * ((nlev.saturating_sub(1)) as f64);
        let err_bound = 256.0 * f64::EPSILON * (a_norm * max_coord + b1_eff_norm + b2_norm + max_coord).max(1.0);

        let mut max_signed_viol = f64::NEG_INFINITY;
        let mut outside_count = 0usize;
        for p in &img {
            if !p[0].is_finite() || !p[1].is_finite() {
                return PisTestResult {
                    certification: CertificationStatus::NotInvariant,
                    is_invariant: false,
                    max_violation: f64::INFINITY,
                    tested_points: img.len(),
                    outside_count: 1,
                };
            }
            let mut p_viol = f64::NEG_INFINITY;
            for (n, &off) in hull.normals.iter().zip(hull.offsets.iter()) {
                let v = n[0] * p[0] + n[1] * p[1] - off;
                if v > p_viol {
                    p_viol = v;
                }
            }
            if p_viol > err_bound {
                outside_count += 1;
            }
            if p_viol > max_signed_viol {
                max_signed_viol = p_viol;
            }
        }
        let cert = if outside_count > 0 {
            CertificationStatus::NotInvariant
        } else if max_signed_viol <= -err_bound {
            CertificationStatus::CertifiedInvariant
        } else {
            CertificationStatus::UnknownNumericalUncertainty
        };
        return PisTestResult {
            certification: cert,
            is_invariant: cert == CertificationStatus::CertifiedInvariant,
            max_violation: max_signed_viol.max(0.0),
            tested_points: img.len(),
            outside_count,
        };
    }

    // Order >= 3: we can disprove invariance if any vertex maps outside, but NEVER certify true!
    let u_extremes = if umax == 0.0 { vec![0.0] } else { vec![-umax, umax] };
    let mut tested = 0usize;
    let mut max_viol = 0.0_f64;
    let mut outside_count = 0usize;
    for &u in &u_extremes {
        let mapped = dsmap(&hull.vertices, abcd, u, nlev);
        tested += mapped.len();
        for p in &mapped {
            let mut p_viol = 0.0_f64;
            for (n, &off) in hull.normals.iter().zip(hull.offsets.iter()) {
                let v: f64 = n.iter().zip(p.iter()).map(|(ni, pi)| ni * pi).sum::<f64>() - off;
                if v > p_viol {
                    p_viol = v;
                }
            }
            if p_viol > 1e-8 {
                outside_count += 1;
            }
            if p_viol > max_viol {
                max_viol = p_viol;
            }
        }
    }
    let cert = if outside_count > 0 {
        CertificationStatus::NotInvariant
    } else {
        CertificationStatus::UnknownUnsupportedDimension
    };
    PisTestResult {
        certification: cert,
        is_invariant: false, // Never falsely certify order >= 3 without exact N-D switching-slab proof
        max_violation: max_viol,
        tested_points: tested,
        outside_count,
    }
}

/// MATLAB `addPIS(hull, new_pts)`: expands convex hull to enclose `new_pts`.
pub fn add_pis(hull: &ConvexHullNd, new_pts: &[Vec<f64>]) -> ConvexHullNd {
    let mut all = hull.vertices.clone();
    all.extend_from_slice(new_pts);
    qhull(&all)
}

/// Output of `find2dPIS` / `findPIS`.
#[derive(Clone, Debug)]
pub struct PisResult {
    pub hull: ConvexHullNd,
    pub converged: bool,
    pub iterations: usize,
    pub verification: PisTestResult,
    pub area_2d: Option<f64>,
    pub state_bounds: Vec<(f64, f64)>,
}

/// MATLAB `find2dPIS(u, ABCD, nlev=2, max_iter=150)`:
/// Computes and rigorously certifies an exact 2D convex Positively Invariant Set polygon
/// for a 2nd-order modulator under `|u| <= u_max` (including exact `D1 != 0` joint switching planes!).
pub fn find2d_pis(u_max: f64, abcd: &Matrix, nlev: usize, max_iter: usize) -> Result<PisResult, String> {
    if !u_max.is_finite() || u_max < 0.0 {
        return Err(format!("find2dPIS: u_max must be finite and >= 0, got {}", u_max));
    }
    if !(2..=MAX_PIS_NLEV).contains(&nlev) {
        return Err(format!(
            "find2dPIS: nlev must be in 2..={}, got {}",
            MAX_PIS_NLEV, nlev
        ));
    }
    let (a, b, c, d) = try_partition_abcd(abcd, 2)?;
    if a.rows != 2 || c.rows != 1 || b.cols != 2 || d[(0, 1)] != 0.0 {
        return Err(format!(
            "find2dPIS: requires single-quantizer 2nd-order ABCD with D2=0, got {}x{}",
            abcd.rows, abcd.cols
        ));
    }
    let b1 = b.col(0);
    let b2 = b.col(1);
    let c_row = c.row(0);
    let d1 = d[(0, 0)];

    // 1. Seed initial convex polygon from multi-stimulus simulation
    let n_seed = 4096usize;
    let mut seed_pts: Vec<Pt2> = Vec::new();
    for mode in 0..3 {
        let u_vec: Vec<f64> = match mode {
            0 => vec![u_max; n_seed],
            1 => vec![-u_max; n_seed],
            _ => (0..n_seed)
                .map(|t| u_max * (2.0 * std::f64::consts::PI * 0.0031 * (t as f64)).sin())
                .collect(),
        };
        let sim = simulate_dsm_abcd_opts(&u_vec, abcd, nlev, None, true);
        if sim.xmax.iter().any(|&v| !v.is_finite() || v > 1e4) {
            return Err(format!("find2dPIS: modulator appears unstable at u_max={}", u_max));
        }
        for t in 128..n_seed {
            seed_pts.push([sim.xn[0][t], sim.xn[1][t]]);
        }
    }

    let mut poly = dsexpand_2d(&hull2d(&seed_pts), 1.02);
    let init_max = poly
        .iter()
        .fold(0.0_f64, |acc, p| acc.max(p[0].abs()).max(p[1].abs()));
    if poly.len() < 3 || polygon_area_2d(&poly) <= 1e-14 * init_max.max(1e-15).powi(2) {
        return Err("find2dPIS: degenerate 2D state trajectory".to_string());
    }

    let a_norm = a[(0, 0)].abs() + a[(0, 1)].abs() + a[(1, 0)].abs() + a[(1, 1)].abs();
    let b1_eff_norm = (b1[0] * u_max).abs() + (b1[1] * u_max).abs();
    let b2_norm = (b2[0].abs() + b2[1].abs()) * ((nlev.saturating_sub(1)) as f64);

    let mut converged = false;
    let mut iterations = 0usize;

    for iter in 1..=max_iter {
        iterations = iter;
        let pts_nd: Vec<Vec<f64>> = poly.iter().map(|p| vec![p[0], p[1]]).collect();
        let cur_hull = qhull(&pts_nd);
        let chk = dsistest(&cur_hull, abcd, u_max, nlev);
        if chk.is_invariant {
            converged = true;
            break;
        }
        if cur_hull.degenerate || cur_hull.normals.is_empty() {
            return Err("find2dPIS: hull became degenerate during expansion".to_string());
        }

        let max_coord = poly
            .iter()
            .fold(0.0_f64, |acc, p| acc.max(p[0].abs()).max(p[1].abs()));
        let err_bound = 256.0
            * f64::EPSILON
            * (a_norm * max_coord + b1_eff_norm + b2_norm + max_coord).max(1.0);
        let strict_margin = -4.0 * err_bound;

        let n_poly = poly.len() as f64;
        let cx = poly.iter().map(|p| p[0]).sum::<f64>() / n_poly;
        let cy = poly.iter().map(|p| p[1]).sum::<f64>() / n_poly;

        // Inflate ONLY mapped points that are outside or within the rounding band of a facet
        // (preserving existing contractive vertices instead of globally scaling the whole polygon!)
        let mapped = mapped_extremes_2d_joint(&poly, &a, &b1, &b2, c_row, d1, u_max, nlev);
        let mut new_pts = poly.clone();
        let alpha = 1.0e-3_f64;
        let mut added = 0usize;
        for pt in mapped {
            if !pt[0].is_finite() || !pt[1].is_finite() {
                return Err("find2dPIS: non-finite mapped state encountered".to_string());
            }
            let mut p_viol = f64::NEG_INFINITY;
            for (n, &off) in cur_hull.normals.iter().zip(cur_hull.offsets.iter()) {
                let v = n[0] * pt[0] + n[1] * pt[1] - off;
                if v > p_viol {
                    p_viol = v;
                }
            }
            if p_viol > strict_margin {
                added += 1;
                new_pts.push([
                    cx + (1.0 + alpha) * (pt[0] - cx),
                    cy + (1.0 + alpha) * (pt[1] - cy),
                ]);
            }
        }
        if added == 0 {
            poly = dsexpand_2d(&poly, 1.0 + 1e-4);
        } else {
            poly = hull2d(&new_pts);
        }
        if poly
            .iter()
            .any(|p| !p[0].is_finite() || !p[1].is_finite() || p[0].abs() > 1e4 || p[1].abs() > 1e4)
        {
            break;
        }
    }

    let pts_nd: Vec<Vec<f64>> = poly.iter().map(|p| vec![p[0], p[1]]).collect();
    let hull = qhull(&pts_nd);
    let verification = dsistest(&hull, abcd, u_max, nlev);
    let area = polygon_area_2d(&poly);
    let state_bounds = compute_state_bounds(&hull.vertices, 2);

    Ok(PisResult {
        hull,
        converged: converged && verification.is_invariant,
        iterations,
        verification,
        area_2d: Some(area),
        state_bounds,
    })
}

/// MATLAB `findPIS(u, ABCD, nlev=2, max_iter=100)`:
/// Dispatches to exact certified `find2dPIS` for 2nd-order modulators.
/// For `order >= 3`, computes a heuristic empirical bounding polytope and explicitly reports
/// `certification = UnknownUnsupportedDimension` (`is_invariant = false`) — NEVER fabricating a
/// false invariance proof!
pub fn find_pis(u_max: f64, abcd: &Matrix, nlev: usize, max_iter: usize) -> Result<PisResult, String> {
    if !u_max.is_finite() || u_max < 0.0 {
        return Err(format!("findPIS: u_max must be finite and >= 0, got {}", u_max));
    }
    if !(2..=MAX_PIS_NLEV).contains(&nlev) {
        return Err(format!(
            "findPIS: nlev must be in 2..={}, got {}",
            MAX_PIS_NLEV, nlev
        ));
    }
    let (a, b, c, d) = try_partition_abcd(abcd, 2)?;
    let order = a.rows;
    if order == 0 || c.rows != 1 || b.cols != 2 || d[(0, 1)].abs() > 1e-14 {
        return Err("findPIS: requires single-quantizer ABCD with order >= 1 and D2=0".to_string());
    }
    if order == 2 {
        return find2d_pis(u_max, abcd, nlev, max_iter);
    }

    let n_seed = 4096usize;
    let mut pts: Vec<Vec<f64>> = Vec::new();
    for mode in 0..3 {
        let u_vec: Vec<f64> = match mode {
            0 => vec![u_max; n_seed],
            1 => vec![-u_max; n_seed],
            _ => (0..n_seed)
                .map(|t| u_max * (2.0 * std::f64::consts::PI * 0.0029 * (t as f64)).sin())
                .collect(),
        };
        let sim = simulate_dsm_abcd_opts(&u_vec, abcd, nlev, None, true);
        if sim.xmax.iter().any(|&v| !v.is_finite() || v > 1e4) {
            return Err(format!("findPIS: modulator unstable at u_max={}", u_max));
        }
        for t in (128..n_seed).step_by(4) {
            let mut st = Vec::with_capacity(order);
            for i in 0..order {
                st.push(sim.xn[i][t]);
            }
            pts.push(st);
        }
    }

    let mut hull = qhull(&pts);
    if hull.degenerate {
        let verification = dsistest(&hull, abcd, u_max, nlev);
        let state_bounds = compute_state_bounds(&hull.vertices, order);
        return Ok(PisResult {
            hull,
            converged: false,
            iterations: 0,
            verification,
            area_2d: None,
            state_bounds,
        });
    }

    let u_extremes = if u_max == 0.0 { vec![0.0] } else { vec![-u_max, u_max] };
    let mut iterations = 0usize;
    for iter in 1..=max_iter {
        iterations = iter;
        let mut to_add = Vec::new();
        for &u in &u_extremes {
            let mapped = dsmap(&hull.vertices, abcd, u, nlev);
            let out_mask = outside_convex(&mapped, &hull, 1e-6);
            for (pt, &is_out) in mapped.into_iter().zip(out_mask.iter()) {
                if is_out {
                    to_add.push(pt);
                }
            }
        }
        if to_add.is_empty() {
            break;
        }
        if to_add.iter().any(|p| p.iter().any(|&v| !v.is_finite() || v.abs() > 1e4)) {
            break;
        }
        hull = add_pis(&hull, &to_add);
        if hull.degenerate || hull.vertices.len() > 256 {
            break;
        }
    }

    let verification = dsistest(&hull, abcd, u_max, nlev);
    let state_bounds = compute_state_bounds(&hull.vertices, order);
    Ok(PisResult {
        hull,
        converged: false, // Order != 2 is heuristic only; never falsely claim certified convergence
        iterations,
        verification,
        area_2d: None,
        state_bounds,
    })
}

fn compute_state_bounds(vertices: &[Vec<f64>], order: usize) -> Vec<(f64, f64)> {
    let mut bounds = vec![(f64::INFINITY, f64::NEG_INFINITY); order];
    for v in vertices {
        for i in 0..order.min(v.len()) {
            bounds[i].0 = bounds[i].0.min(v[i]);
            bounds[i].1 = bounds[i].1.max(v[i]);
        }
    }
    bounds
}
