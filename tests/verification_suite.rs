// SPDX-License-Identifier: MPL-2.0
//! Independent MATLAB `delsig` parity, numerical robustness, soundness, and
//! Agent-first EDA workflow verification suite.

use sigma_delta_toolbox::agent::{
    catalog_json, dispatch_op, op_schema_json, run_benchmarks, run_pipeline,
};
use sigma_delta_toolbox::demos::{list_demos, run_demo};
use sigma_delta_toolbox::json::{parse_json, Json};
use sigma_delta_toolbox::math::fft::{fft, fft_real, ifft, Radix2Plan};
use sigma_delta_toolbox::math::poly::{poly_from_roots_real, poly_roots_complex, poly_roots_real};
use sigma_delta_toolbox::math::special::{erf, erfc, erfinv, gauss_legendre, Rng};
use sigma_delta_toolbox::plotting::{
    bilogplot_svg, document_ntf, dsi_plot_svg, lollipop_svg, plot_example_spectrum,
    plot_example_spectrum_abcd, plot_pz, plot_usage_svg, FigureStyle,
};
use sigma_delta_toolbox::*;
use std::f64::consts::PI;

/// Strict transfer-function discrepancy helper: FAILS IMMEDIATELY on any non-finite value (P1-21).
fn max_tf_diff(a: &Zpk, b: &Zpk, complex_band: bool) -> f64 {
    let n = 256usize;
    let f_max = if complex_band { 1.0 } else { 0.5 };
    let mut max_err = 0.0_f64;
    for i in 1..n {
        let f = f_max * (i as f64) / (n as f64);
        let z = C64::cis(2.0 * PI * f);
        let va = a.eval_at(z);
        let vb = b.eval_at(z);
        assert!(
            va.is_finite() && vb.is_finite(),
            "max_tf_diff encountered non-finite transfer value at f={}: va={:?}, vb={:?}",
            f,
            va,
            vb
        );
        let err = (va - vb).abs() / (1.0 + va.abs().max(vb.abs()));
        max_err = max_err.max(err);
    }
    max_err
}

fn assert_matrix_close(actual: &Matrix, expected: &[Vec<f64>], tol: f64, label: &str) {
    assert_eq!(
        actual.rows,
        expected.len(),
        "{}: row count mismatch ({} vs {})",
        label,
        actual.rows,
        expected.len()
    );
    for (r, row) in expected.iter().enumerate() {
        assert_eq!(actual.cols, row.len(), "{}: col count mismatch", label);
        for (c, &exp) in row.iter().enumerate() {
            let got = actual[(r, c)];
            assert!(
                (got - exp).abs() <= tol,
                "{}: entry ({},{}) got {:.12} expected {:.12} (diff {:.3e})",
                label,
                r,
                c,
                got,
                exp,
                (got - exp).abs()
            );
        }
    }
}

#[test]
fn test_math_core_accuracy_and_extreme_scales() {
    // 1. Matrix exponential: rotation & Jordan block
    let w = 1.234567;
    let rot = Matrix::from_rows(&[vec![0.0, -w], vec![w, 0.0]]);
    let er = rot.try_expm().unwrap();
    assert!((er[(0, 0)] - w.cos()).abs() < 1e-14);
    assert!((er[(0, 1)] + w.sin()).abs() < 1e-14);
    assert!((er[(1, 0)] - w.sin()).abs() < 1e-14);
    assert!((er[(1, 1)] - w.cos()).abs() < 1e-14);

    let j3 = Matrix::from_rows(&[
        vec![0.0, 1.0, 0.0],
        vec![0.0, 0.0, 1.0],
        vec![0.0, 0.0, 0.0],
    ]);
    let ej = j3.try_expm().unwrap();
    assert!((ej[(0, 2)] - 0.5).abs() < 1e-14);
    assert!((ej[(0, 1)] - 1.0).abs() < 1e-14);

    // P1-2: 1e308 matrix MUST return Err immediately without hanging!
    let huge = Matrix::from_rows(&[vec![1e308, 0.0], vec![1e308, 0.0]]);
    assert!(huge.try_expm().is_err(), "1e308 expm must fail cleanly");

    // P1-16: Scale-invariant LU, SVD, and pinv on 1e-16 * I
    let tiny_eye = Matrix::from_rows(&[vec![1e-16, 0.0], vec![0.0, 1e-16]]);
    let sol = tiny_eye.solve_vec(&[2e-16, 3e-16]).expect("1e-16 * I LU must succeed");
    assert!((sol[0] - 2.0).abs() < 1e-12 && (sol[1] - 3.0).abs() < 1e-12);
    let pinv = tiny_eye.pinv(None);
    assert!((pinv[(0, 0)] - 1e16).abs() / 1e16 < 1e-12);
    assert!((pinv[(1, 1)] - 1e16).abs() / 1e16 < 1e-12);

    // P1-17: Polynomial roots & 2x2 eigenvalues under extreme separation
    let r_sep = poly_roots_real(&[1.0, -1e16, 1.0]);
    assert_eq!(r_sep.len(), 2, "Leading coefficient of [1, -1e16, 1] must be preserved");
    let mut mags: Vec<f64> = r_sep.iter().map(|z| z.re).collect();
    mags.sort_by(|a, b| a.partial_cmp(b).unwrap());
    assert!((mags[0] - 1e-16).abs() / 1e-16 < 1e-12, "small root {:?}", mags[0]);
    assert!((mags[1] - 1e16).abs() / 1e16 < 1e-12, "large root {:?}", mags[1]);

    let r_q = poly_roots_real(&[1.0, 1e8, 1.0]);
    assert_eq!(r_q.len(), 2);
    let mut q_re: Vec<f64> = r_q.iter().map(|z| z.re).collect();
    q_re.sort_by(|a, b| a.partial_cmp(b).unwrap());
    assert!((q_re[0] + 1e8).abs() / 1e8 < 1e-13);
    assert!((q_re[1] + 1e-8).abs() / 1e-8 < 1e-12);

    let d_sep = Matrix::from_rows(&[vec![1e16, 0.0], vec![0.0, 1.0]]);
    let ev = d_sep.try_eigvals().unwrap();
    let mut ev_re: Vec<f64> = ev.iter().map(|z| z.re).collect();
    ev_re.sort_by(|a, b| a.partial_cmp(b).unwrap());
    assert!((ev_re[0] - 1.0).abs() < 1e-12, "lost small eigenvalue of diag(1e16, 1): {:?}", ev_re);
    assert!((ev_re[1] - 1e16).abs() / 1e16 < 1e-12);

    // P1-18: Overflow-safe C64 div and sqrt at 1e308
    let big = C64::new(1e308, 1e308);
    let ratio = big / big;
    assert!(ratio.is_finite() && (ratio - C64::ONE).abs() < 1e-14, "big/big = {:?}", ratio);
    let root = big.sqrt();
    assert!(root.is_finite() && root.re > 0.0 && root.im > 0.0);
    assert!(((root.re / 1e154).powi(2) - (root.im / 1e154).powi(2) - 1.0).abs() < 1e-12);

    // Polynomial roots general complex + real
    let known = vec![
        C64::new(0.7, 0.3),
        C64::new(0.7, -0.3),
        C64::new(0.5, 0.5),
        C64::new(0.5, -0.5),
        C64::from_real(0.6),
    ];
    let p = poly_from_roots_real(&known);
    let found = poly_roots_real(&p);
    assert_eq!(found.len(), known.len());
    for &r in &known {
        let min_d = found.iter().map(|&f| (f - r).abs()).fold(f64::INFINITY, f64::min);
        assert!(min_d < 1e-12, "Root {:?} error {}", r, min_d);
    }

    let cpoly = vec![C64::ONE, C64::new(-1.0, -2.0), C64::new(-1.0, 1.0)];
    let croots = poly_roots_complex(&cpoly);
    for &r in &croots {
        let val = cpoly[0] * r * r + cpoly[1] * r + cpoly[2];
        assert!(val.abs() < 1e-13);
    }

    // FFT / IFFT + Radix2Plan parity
    let plan = Radix2Plan::new(1024);
    let x1024: Vec<C64> = (0..1024)
        .map(|k| C64::new((0.17 * k as f64).sin(), (0.31 * k as f64).cos()))
        .collect();
    let fx_std = fft(&x1024);
    let mut fx_plan = x1024.clone();
    plan.fft_inplace(&mut fx_plan, false);
    for (a, b) in fx_std.iter().zip(fx_plan.iter()) {
        assert!(((*a) - (*b)).abs() < 1e-12);
    }

    for &n in &[1024usize, 300usize, 127usize] {
        let x: Vec<C64> = (0..n)
            .map(|k| C64::new((0.17 * k as f64).sin(), (0.31 * k as f64).cos()))
            .collect();
        let fx = fft(&x);
        let back = ifft(&fx);
        for (a, b) in x.iter().zip(back.iter()) {
            assert!(((*a) - (*b)).abs() < 1e-12, "FFT roundtrip failed for N={}", n);
        }
        let e_time: f64 = x.iter().map(|z| z.norm_sqr()).sum();
        let e_freq: f64 = fx.iter().map(|z| z.norm_sqr()).sum::<f64>() / (n as f64);
        assert!((e_time - e_freq).abs() < 1e-10 * e_time);
    }

    // Special functions
    for &x in &[-3.5, -1.2, -0.3, 0.0, 0.5, 1.8, 3.2] {
        assert!((erf(x) + erfc(x) - 1.0).abs() < 1e-14);
        let y = erf(x);
        if y.abs() < 0.9999 {
            assert!((erfinv(y) - x).abs() < 1e-12);
        }
    }
    let (nodes, weights) = gauss_legendre(8);
    let integral: f64 = nodes.iter().zip(weights.iter()).map(|(&x, &w)| w * x.powi(14)).sum();
    assert!((integral - 2.0 / 15.0).abs() < 1e-14);
}

#[test]
fn test_p0_1_pis_soundness_and_2d_d1_switching() {
    // 1. Astra's exact P0-1 3D degenerate counterexample: x1' = x1 - 2*Q(x1), umax = 0
    let abcd_bad = Matrix::from_rows(&[
        vec![1.0, 0.0, 0.0, 0.0, -2.0],
        vec![0.0, 0.0, 0.0, 0.0, 0.0],
        vec![0.0, 0.0, 0.0, 0.0, 0.0],
        vec![1.0, 0.0, 0.0, 0.0, 0.0],
    ]);
    let pis_bad = find_pis(0.0, &abcd_bad, 2, 1).unwrap();
    assert!(
        !pis_bad.verification.is_invariant,
        "P0-1 regression: non-invariant 3D set must NEVER be certified invariant!"
    );
    assert_ne!(
        pis_bad.verification.certification,
        CertificationStatus::CertifiedInvariant
    );

    // 2. Genuine 3rd-order modulator must explicitly report UnknownUnsupportedDimension (not CertifiedInvariant)
    let ntf3 = synthesize_ntf(3, 64.0, NtfOpt::None, 1.5, 0.0).unwrap();
    let c3 = realize_ntf(&ntf3, Topology::CRFB, None).unwrap();
    let abcd3 = stuff_abcd(&c3.a, &c3.g, &c3.b, &c3.c, Topology::CRFB);
    let pis3 = find_pis(0.3, &abcd3, 2, 10).unwrap();
    assert!(!pis3.verification.is_invariant);
    assert!(matches!(
        pis3.verification.certification,
        CertificationStatus::UnknownUnsupportedDimension
            | CertificationStatus::NotInvariant
            | CertificationStatus::UnknownDegenerate
    ));

    // 3. 2D modulator with nonzero D1: verify interior switching u_sw is tested!
    // System: y = x1 + 2*u, x1' = 0.5*x1 + 0.5*u + 1.5*Q(y), x2' = 0.2*x2
    // Consider box P = [-1, 1] x [-1, 1] with umax = 1:
    // At vertex x = (0, 0): at u = +1 -> y = +2 -> Q = +1 -> x1' = 0 + 0.5 + 1.5 = +2 (outside!)
    // Even if endpoints mapped inside, switching at y = 0 => u_sw = -x1/2 produces Q = +-1.
    // Construct a 2D system where BOTH u = -1 and u = +1 map x=(0,0) INSIDE [-1.1, 1.1],
    // while interior switching u_sw = 0 maps OUTSIDE!
    // x1' = -1.5*u + 1.2*Q(u), x2' = 0.5*x2 with y = u (C = [0, 0], D1 = 1.0, umax = 1.0):
    //   At u = +1: Q = +1 -> x1' = -1.5 + 1.2 = -0.3 (INSIDE [-1, 1]!)
    //   At u = -1: Q = -1 -> x1' = +1.5 - 1.2 = +0.3 (INSIDE [-1, 1]!)
    //   At u = 0+: Q = +1 -> x1' = 0 + 1.2 = +1.2 (OUTSIDE [-1, 1]!)
    let abcd_d1 = Matrix::from_rows(&[
        vec![0.0, 0.0, -1.5, 1.2],
        vec![0.0, 0.5, 0.0, 0.0],
        vec![0.0, 0.0, 1.0, 0.0],
    ]);
    let box_pts = vec![
        vec![-1.0, -1.0],
        vec![1.0, -1.0],
        vec![1.0, 1.0],
        vec![-1.0, 1.0],
    ];
    let hull_box = qhull(&box_pts);
    let check_d1 = dsistest(&hull_box, &abcd_d1, 1.0, 2);
    assert!(
        !check_d1.is_invariant && check_d1.certification == CertificationStatus::NotInvariant,
        "2D dsistest MUST catch interior u_sw violation when D1 != 0! got {:?}",
        check_d1
    );
    assert!(check_d1.max_violation > 0.15);

    // 4. Genuine 2nd-order modulator at |u| <= 0.5 MUST still be soundly CertifiedInvariant!
    let ntf2 = synthesize_ntf(2, 64.0, NtfOpt::None, 1.5, 0.0).unwrap();
    let mut c2 = realize_ntf(&ntf2, Topology::CRFB, None).unwrap();
    c2.b[1] = 0.0;
    c2.b[2] = 0.0;
    let abcd2 = stuff_abcd(&c2.a, &c2.g, &c2.b, &c2.c, Topology::CRFB);
    let pis2 = find2d_pis(0.5, &abcd2, 2, 150).unwrap();
    assert!(pis2.converged && pis2.verification.is_invariant);
    assert_eq!(
        pis2.verification.certification,
        CertificationStatus::CertifiedInvariant
    );
    assert!(pis2.area_2d.unwrap() > 0.1);
}

#[test]
fn test_p1_5_and_p1_6_exact_schreier_ntf0_and_optzeros() {
    // Exact Schreier synthesizeNTF0 pole fixture (order=3, OSR=64, opt=0, H_inf=1.5):
    //   Real pole:    0.669398551
    //   Complex pair: 0.765431294 +- j 0.279312927
    let ntf3 = synthesize_ntf(3, 64.0, NtfOpt::None, 1.5, 0.0).unwrap();
    assert_eq!(ntf3.order(), 3);
    assert!((ntf3.h_inf(false) - 1.5).abs() < 1e-4);
    let expected_poles = [
        C64::from_real(0.669398551),
        C64::new(0.765431294, 0.279312927),
        C64::new(0.765431294, -0.279312927),
    ];
    for ep in &expected_poles {
        let min_d = ntf3
            .poles
            .iter()
            .map(|p| (*p - *ep).abs())
            .fold(f64::INFINITY, f64::min);
        assert!(
            min_d < 1e-5,
            "Schreier synthesizeNTF0 pole {:?} mismatch (min_d = {:.3e}, got {:?})",
            ep,
            min_d,
            ntf3.poles
        );
    }

    // P1-6: Odd-order ds_optzeros(3, 2) MUST equal [-sqrt(3/5), 0, +sqrt(3/5)] (NOT [0, 0, 0]!)
    let z3_opt1 = ds_optzeros(3, 1);
    let z3_opt2 = ds_optzeros(3, 2);
    assert!((z3_opt2[0] + (3.0 / 5.0_f64).sqrt()).abs() < 1e-13);
    assert!(z3_opt2[1].abs() < 1e-13);
    assert!((z3_opt2[2] - (3.0 / 5.0_f64).sqrt()).abs() < 1e-13);
    for (a, b) in z3_opt1.iter().zip(z3_opt2.iter()) {
        assert!((a - b).abs() < 1e-14);
    }

    // Even-order ds_optzeros(4, 2) forces a double zero at 0: [-sqrt(5/7), 0, 0, +sqrt(5/7)]
    let z4_opt2 = ds_optzeros(4, 2);
    assert!((z4_opt2[0] + (5.0 / 7.0_f64).sqrt()).abs() < 1e-12);
    assert!(z4_opt2[1].abs() < 1e-12 && z4_opt2[2].abs() < 1e-12);
    assert!((z4_opt2[3] - (5.0 / 7.0_f64).sqrt()).abs() < 1e-12);

    // Order-3 synthesis with opt=2 and opt=4 must NOT collapse all 3 zeros onto z = 1!
    for opt in [NtfOpt::OptimizedEven, NtfOpt::NumericOptEven] {
        let ntf_o = synthesize_ntf(3, 64.0, opt.clone(), 1.5, 0.0).unwrap();
        let n_complex = ntf_o.zeros.iter().filter(|z| z.im.abs() > 1e-4).count();
        assert_eq!(
            n_complex, 2,
            "Order-3 {:?} must have 1 DC zero + 1 complex conjugate pair, got {:?}",
            opt, ntf_o.zeros
        );
    }

    // Lowpass & bandpass orders + Chebyshev + QNTF + CLANS
    for order in 1..=6 {
        let ntf0 = synthesize_ntf(order, 64.0, NtfOpt::None, 1.5, 0.0).unwrap();
        let ntf1 = synthesize_ntf(order, 64.0, NtfOpt::Optimized, 1.5, 0.0).unwrap();
        assert!(ntf0.is_stable() && ntf1.is_stable());
        assert!((ntf0.h_inf(false) - 1.5).abs() < 2e-3);
        assert!((ntf1.h_inf(false) - 1.5).abs() < 2e-3);
        if order >= 3 {
            let g0 = dbv(rms_gain(&ntf0, 0.0, 0.5 / 64.0, 128));
            let g1 = dbv(rms_gain(&ntf1, 0.0, 0.5 / 64.0, 128));
            assert!(g1 < g0 - 3.5);
        }
    }

    for &(ord, f0) in &[(4, 0.25), (6, 0.25), (8, 0.125)] {
        let ntf_bp = synthesize_ntf(ord, 64.0, NtfOpt::Optimized, 1.5, f0).unwrap();
        assert!(ntf_bp.is_stable());
        assert!((ntf_bp.h_inf(false) - 1.5).abs() < 2e-3);
    }

    let cheb = synthesize_chebyshev_ntf(5, 32.0, 1, 1.5, 0.0).unwrap();
    assert!(cheb.is_stable() && (cheb.h_inf(false) - 1.5).abs() < 2e-3);

    // P1-19: CLANS rejects rmax=0 and meets L1 constraint
    assert!(clans(4, 64.0, 5.0, 0.0, 1).is_err());
    assert!(clans(4, 64.0, 5.0, 1.0, 1).is_err());
    let ntf_c = clans(4, 64.0, 5.0, 0.95, 1).unwrap();
    assert!(ntf_c.is_stable());
    assert!(ntf_c.poles.iter().all(|p| p.abs() <= 0.95 + 1e-6));
    assert!(ntf_l1_norm(&ntf_c, 150) - 1.0 <= 5.05);
}

#[test]
fn test_p1_4_and_p1_11_literal_schreier_topologies_and_realizability() {
    // 1. Literal Schreier stuffABCD fixtures (a=[0.1,0.2], g=[0.3], b=[1,2,3], c=[1,1])
    let a = [0.1, 0.2];
    let g = [0.3];
    let b = [1.0, 2.0, 3.0];
    let c = [1.0, 1.0];

    let abcd_cifb = try_stuff_abcd(&a, &g, &b, &c, Topology::CIFB).unwrap();
    assert_matrix_close(
        &abcd_cifb,
        &[
            vec![1.0, -0.3, 1.0, -0.1],
            vec![1.0, 1.0, 2.0, -0.2],
            vec![0.0, 1.0, 3.0, 0.0],
        ],
        1e-14,
        "CIFB literal Schreier matrix",
    );

    let abcd_crfbd = try_stuff_abcd(&a, &g, &b, &c, Topology::CRFBD).unwrap();
    assert_matrix_close(
        &abcd_crfbd,
        &[
            vec![0.7, -0.3, 0.4, -0.04],
            vec![1.0, 1.0, 2.0, -0.2],
            vec![0.0, 1.0, 3.0, 0.0],
        ],
        1e-14,
        "CRFBD literal Schreier matrix",
    );

    let abcd_crff = try_stuff_abcd(&a, &g, &b, &c, Topology::CRFF).unwrap();
    assert_matrix_close(
        &abcd_crff,
        &[
            vec![0.7, -0.3, 0.4, -1.0],
            vec![1.0, 1.0, 2.0, 0.0],
            vec![0.3, 0.2, 3.4, 0.0], // Schreier addrow modifies both C[0]=0.3 and D1=3.4 (b0 updated to 0.4)!
        ],
        1e-14,
        "CRFF literal Schreier matrix",
    );

    let abcd_ciff = try_stuff_abcd(&a, &g, &b, &c, Topology::CIFF).unwrap();
    assert_matrix_close(
        &abcd_ciff,
        &[
            vec![1.0, -0.3, 1.0, -1.0],
            vec![1.0, 1.0, 2.0, 0.0],
            vec![0.1, 0.2, 3.0, 0.0],
        ],
        1e-14,
        "CIFF literal pure-delaying matrix",
    );

    let abcd_stratos = try_stuff_abcd(&a, &g, &b, &c, Topology::Stratos).unwrap();
    assert_matrix_close(
        &abcd_stratos,
        &[
            vec![0.7, -0.3, 0.4, -1.0],
            vec![1.0, 1.0, 2.0, 0.0],
            vec![0.1, 0.2, 3.0, 0.0],
        ],
        1e-14,
        "Stratos literal non-delaying resonator feedback",
    );

    // CRFFD MUST augment to 4x5 for order 2 with exact Schreier delayed-state row operations!
    let abcd_crffd = try_stuff_abcd(&a, &g, &b, &c, Topology::CRFFD).unwrap();
    assert_matrix_close(
        &abcd_crffd,
        &[
            vec![1.0, -0.3, 0.0, 1.0, -1.0],
            vec![1.0, 0.7, 0.0, 3.0, -1.0],
            vec![0.1, 0.17, 0.0, 3.1, -0.1],
            vec![0.0, 0.0, 1.0, 0.0, 0.0],
        ],
        1e-14,
        "CRFFD literal Schreier 4x5 matrix",
    );
    let mapped_crffd = map_abcd(&abcd_crffd, Topology::CRFFD).unwrap();
    assert!((mapped_crffd.a[0] - 0.1).abs() < 1e-13 && (mapped_crffd.a[1] - 0.2).abs() < 1e-13);
    assert!((mapped_crffd.g[0] - 0.3).abs() < 1e-13);
    assert!((mapped_crffd.b[2] - 3.0).abs() < 1e-13);

    // PFF requires two frequency-separated bands (|theta - theta0| > 0.5):
    // Single-band g=[0.01, 0.04] has n2=0 and must be rejected!
    assert!(
        try_stuff_abcd(
            &[0.1, 0.2, 0.3, 0.4, 0.5],
            &[0.01, 0.04],
            &[1.0, 1.0, 0.0, 0.0, 0.0, 1.0],
            &[1.0; 5],
            Topology::PFF,
        )
        .is_err(),
        "Single-band PFF (n2 == 0) must be rejected per Schreier stuffABCD.m"
    );

    // Dual-band PFF order-6 (g=[0.05, 1.4, 1.6]): Band 1 = 2 states, Band 2 = 4-state cascade entering at state 2!
    let abcd_pff6 = try_stuff_abcd(
        &[0.1, 0.2, 0.3, 0.4, 0.5, 0.6],
        &[0.05, 1.4, 1.6],
        &[1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
        &[1.0, 1.1, 1.2, 1.3, 1.4, 1.5],
        Topology::PFF,
    )
    .unwrap();
    assert!((abcd_pff6[(0, 7)] + 1.0).abs() < 1e-14, "Branch 1 entry at state 0");
    assert!((abcd_pff6[(2, 7)] + 1.2).abs() < 1e-14, "Branch 2 entry at state 2 (-c[2])");
    assert!(abcd_pff6[(4, 7)].abs() < 1e-14, "State 4 is cascaded inside Branch 2, not independent");
    assert!((abcd_pff6[(4, 3)] - 1.4).abs() < 1e-14, "Cascade coupling state 3 -> state 4 (c[4])");

    // 2. P1-11: Unrealizable NTF zeros: [0.5], poles: [0.2] MUST be rejected!
    let bad_ntf = Zpk::discrete(vec![C64::from_real(0.5)], vec![C64::from_real(0.2)], 1.0);
    assert!(realize_ntf(&bad_ntf, Topology::CRFB, None).is_err());
    assert!(realize_ntf(&bad_ntf, Topology::CIFB, None).is_err());
    // Mismatched coefficient lengths MUST be rejected!
    assert!(try_stuff_abcd(&[0.1, 0.2], &[0.3, 0.4], &[1.0, 2.0, 3.0], &[1.0, 1.0], Topology::CRFB).is_err());
    assert!(try_stuff_abcd(&[0.1, 0.2], &[0.3], &[1.0, 2.0], &[1.0, 1.0], Topology::CRFB).is_err());

    // 3. Single-band exact topologies across odd & even orders
    let exact_topologies = [
        Topology::CRFB,
        Topology::CRFBD,
        Topology::CRFF,
        Topology::CRFFD,
        Topology::Stratos,
    ];
    let unity_stf = Zpk::discrete(vec![], vec![], 1.0);
    let delay_stf = Zpk::discrete(vec![], vec![C64::ZERO], 1.0);
    for &order in &[2usize, 3, 4, 5, 6] {
        let ntf = synthesize_ntf(order, 32.0, NtfOpt::Optimized, 1.5, 0.0).unwrap();
        for &form in &exact_topologies {
            let coeffs = realize_ntf(&ntf, form, None)
                .unwrap_or_else(|e| panic!("realizeNTF failed order={} {:?}: {}", order, form, e));
            let abcd = try_stuff_abcd(&coeffs.a, &coeffs.g, &coeffs.b, &coeffs.c, form).unwrap();
            let mapped = map_abcd(&abcd, form).unwrap();
            for i in 0..order {
                assert!((mapped.a[i] - coeffs.a[i]).abs() < 1e-10);
                assert!((mapped.c[i] - coeffs.c[i]).abs() < 1e-10);
            }
            for i in 0..(order / 2) {
                assert!((mapped.g[i] - coeffs.g[i]).abs() < 1e-10);
            }
            for i in 0..=order {
                assert!((mapped.b[i] - coeffs.b[i]).abs() < 1e-10);
            }
            let (ntf_calc, stf_calc) = try_calculate_tf(&abcd, 1.0).unwrap();
            assert!(max_tf_diff(&ntf, &ntf_calc, false) < 1e-8);
            let target_stf = if form == Topology::CRFFD {
                &delay_stf
            } else {
                &unity_stf
            };
            assert!(max_tf_diff(target_stf, &stf_calc, false) < 1e-8);
        }

        // CIFB & CIFF: exact for opt=0, and exact poles + Schreier g=Im(z)^2 for opt=1
        let ntf0 = synthesize_ntf(order, 32.0, NtfOpt::None, 1.5, 0.0).unwrap();
        for &form in &[Topology::CIFB, Topology::CIFF] {
            let c0 = realize_ntf(&ntf0, form, None).unwrap();
            let abcd0 = try_stuff_abcd(&c0.a, &c0.g, &c0.b, &c0.c, form).unwrap();
            let (ntf_c, stf_c) = try_calculate_tf(&abcd0, 1.0).unwrap();
            assert!(max_tf_diff(&ntf0, &ntf_c, false) < 1e-8);
            assert!(max_tf_diff(&unity_stf, &stf_c, false) < 1e-8);

            let c1 = realize_ntf(&ntf, form, None).unwrap();
            assert!(!c1.warnings.is_empty(), "CIFB/CIFF opt=1 should emit zero-shift warning");
            let abcd1 = try_stuff_abcd(&c1.a, &c1.g, &c1.b, &c1.c, form).unwrap();
            let m1 = map_abcd(&abcd1, form).unwrap();
            for i in 0..order {
                assert!((m1.a[i] - c1.a[i]).abs() < 1e-10);
            }
        }
    }
}

#[test]
fn test_p1_7_and_p1_8_ct_left_limit_and_eld_verification() {
    // 1. Astra's exact P1-7 counterexample: ABCDc=[[0,0,0],[0,0,1]], tdac=[0,1]
    // Under Schreier left-limit y[n] = y_c(n^-), direct pulse [0,1] is active at k=1^- (NOT k=0^-),
    // so D2 = 0 and extra_states = 1 (pure z^-1 delay)!
    let abcd_direct = Matrix::from_rows(&[vec![0.0, 0.0, 0.0], vec![0.0, 0.0, 1.0]]);
    let m01 = map_c_to_d(&abcd_direct, &[(0.0, 1.0)]).unwrap();
    assert_eq!(m01.extra_states, 1, "[0,1] direct feedthrough requires 1 delay state");
    assert_eq!(m01.abcd_d[(2, 3)].abs() < 1e-14, true, "D2 must be 0 under left-limit sampling");
    assert!((m01.abcd_d[(2, 1)] - 1.0).abs() < 1e-14, "Cd[0, 1] must equal 1.0 (z^-1)");

    // [1, 2] direct feedthrough -> active at k = 2^- (z^-2, extra_states = 2)
    let m12 = map_c_to_d(&abcd_direct, &[(1.0, 2.0)]).unwrap();
    assert_eq!(m12.extra_states, 2);
    assert!(m12.abcd_d[(3, 1)].abs() < 1e-14);
    assert!((m12.abcd_d[(3, 2)] - 1.0).abs() < 1e-14);

    // Multi-period [0.5, 2.5] -> active at BOTH k = 1^- and k = 2^-!
    let m_multi = map_c_to_d(&abcd_direct, &[(0.5, 2.5)]).unwrap();
    assert_eq!(m_multi.extra_states, 2);
    assert!((m_multi.abcd_d[(3, 1)] - 1.0).abs() < 1e-14);
    assert!((m_multi.abcd_d[(3, 2)] - 1.0).abs() < 1e-14);

    // pulse() matches left-limit convention identically
    let (ac, bc, cc, dc) = partition_abcd(&abcd_direct, 2);
    let p_res = try_pulse(&ac, &bc, &cc, &dc, &[(0.0, 1.0), (0.5, 2.5)], 1.0, 5).unwrap();
    let yv: Vec<f64> = p_res.iter().map(|m| m[(0, 1)]).collect();
    assert_eq!(yv, vec![0.0, 1.0, 1.0, 0.0, 0.0]);

    // 2. Astra's P1-8 counterexample: unsupported multi-cycle ELD [1.5, 2.5] MUST return Err!
    let ntf3 = synthesize_ntf(3, 64.0, NtfOpt::Optimized, 1.5, 0.0).unwrap();
    assert!(
        realize_ntf_ct(&ntf3, CtTopology::FB, (1.5, 2.5)).is_err(),
        "realizeNTF_ct must reject unsupported multi-cycle ELD [1.5, 2.5]"
    );

    // 3. Supported NRZ, RZ, HRZ, and single-ELD [0.5, 1.5] match target NTF to < 1e-7
    for &form in &[CtTopology::FB, CtTopology::FF] {
        for &tdac in &[(0.0, 1.0), (0.0, 0.5), (0.5, 1.0), (0.5, 1.5)] {
            let ct = realize_ntf_ct(&ntf3, form, tdac).unwrap();
            assert!(ct.ntf_max_err < 1e-7);
            let mapped = map_c_to_d(&ct.abcd_c, &ct.tdac2).unwrap();
            let (ntf_chk, _) = try_calculate_tf(&mapped.abcd_d, 1.0).unwrap();
            assert!(max_tf_diff(&ntf3, &ntf_chk, false) < 1e-7);
        }
    }

    let lcbp = design_lcbp(3, 64.0, 1, 1.5, 0.25, (0.0, 1.0), CtTopology::FB).unwrap();
    assert!(max_tf_diff(&lcbp.ntf_target, &lcbp.ntf_achieved, false) < 1e-7);
}

#[test]
fn test_p1_9_p1_12_p1_20_p2_1_scaling_simulation_and_predict_snr() {
    // 1. P1-9: scaleABCD rejects unstable umax=100 and xlim=0!
    let abcd1 = Matrix::from_rows(&[vec![1.0, 1.0, -1.0], vec![1.0, 1.0, 0.0]]);
    assert!(
        scale_abcd(&abcd1, 2, 0.0, &[1.0], None, Some(100.0), 1000).is_err(),
        "scaleABCD must reject unstable umax=100"
    );
    assert!(
        scale_abcd(&abcd1, 2, 0.0, &[0.0], None, None, 1000).is_err(),
        "scaleABCD must reject xlim=0"
    );

    // 2. P2-1: simulateDSM records post-update state xn[t] = x[t+1] matching Schreier!
    let abcd_acc = Matrix::from_rows(&[vec![1.0, 1.0, 0.0], vec![0.0, 0.0, 0.0]]);
    let sim_acc = try_simulate_dsm_abcd_opts(&[1.0, 1.0, 1.0], &abcd_acc, 2, None, true).unwrap();
    assert_eq!(sim_acc.xn[0], vec![1.0, 2.0, 3.0], "Post-update xn timing mismatch");

    // Reject nonzero D2 algebraic loop in scalar simulateDSM
    let abcd_d2 = Matrix::from_rows(&[vec![1.0, 1.0, -1.0], vec![1.0, 0.0, 0.5]]);
    assert!(try_simulate_dsm_abcd_opts(&[0.0; 10], &abcd_d2, 2, None, false).is_err());

    // 3. P1-20: state blowup with zero output C=[0] MUST report simulation_within_limits: false!
    let blowup_args = parse_json(
        r#"{"ABCD":[[2,1,0],[0,0,0]],"u":[1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1]}"#,
    )
    .unwrap();
    let blowup_out = dispatch_op("simulateDSM", &blowup_args);
    assert_eq!(blowup_out.get("ok").unwrap().as_bool(), Some(true));
    assert_eq!(
        blowup_out.get("result").unwrap().get("simulation_within_limits").unwrap().as_bool(),
        Some(false),
        "State blowup must set simulation_within_limits = false"
    );

    // 4. P1-12: predictSNR at OSR = 10000 must integrate the actual [0, 5e-5] band (NOT 277 dB!)
    let ntf_1st = Zpk::discrete(vec![C64::ONE], vec![C64::from_real(0.5)], 1.0);
    let pred_10k = try_predict_snr(&ntf_1st, 10_000.0, Some(&[-20.0]), 0.0).unwrap();
    let snr_10k = pred_10k.snr[0];
    assert!(
        snr_10k.is_finite() && snr_10k > 80.0 && snr_10k < 110.0,
        "predictSNR(OSR=10000) returned nonsensical SNR = {:.2} dB (expected ~90-98 dB)",
        snr_10k
    );
    // Scaling check: doubling OSR on 1st-order NTF increases SNR by +9.03 dB!
    let pred_20k = try_predict_snr(&ntf_1st, 20_000.0, Some(&[-20.0]), 0.0).unwrap();
    let gain_oct = pred_20k.snr[0] - snr_10k;
    assert!(
        (gain_oct - 9.03).abs() < 0.2,
        "1st-order OSR doubling should yield +9.03 dB, got {:.3} dB",
        gain_oct
    );

    // 5. Bit-exact ABCD vs NTF + measured scaleABCD + simulateSNR/predictSNR agreement
    let osr = 32.0;
    let ntf5 = synthesize_ntf(5, osr, NtfOpt::Optimized, 1.5, 0.0).unwrap();
    let coeffs = realize_ntf(&ntf5, Topology::CRFB, None).unwrap();
    let abcd_u = try_stuff_abcd(&coeffs.a, &coeffs.g, &coeffs.b, &coeffs.c, Topology::CRFB).unwrap();

    let n = 8192usize;
    let u: Vec<f64> = (0..n)
        .map(|t| 0.45 * (2.0 * PI * 43.0 / (n as f64) * (t as f64)).sin())
        .collect();
    let sim_abcd = try_simulate_dsm_abcd_opts(&u, &abcd_u, 2, None, false).unwrap();
    let sim_ntf = try_simulate_dsm_ntf_opts(&u, &ntf5, 2, None, false).unwrap();
    assert_eq!(sim_abcd.v, sim_ntf.v);

    let scaled = scale_abcd(&abcd_u, 2, 0.0, &[1.0], None, None, 16384).unwrap();
    assert!(scaled.valid_trials > 0);
    for &xm in &scaled.xmax_after {
        assert!((xm - 1.0).abs() < 1e-6, "Measured xmax_after = {}", xm);
    }
    let amps = [-60.0, -40.0, -20.0, -10.0, -6.0, -4.0, -3.0, -2.0, -1.0];
    let sim_snr = try_simulate_snr(&ModulatorSpec::Abcd(scaled.abcd_scaled), osr, Some(&amps), 0.0, 2, None, 13).unwrap();
    let pred_snr = try_predict_snr(&ntf5, osr, Some(&amps), 0.0).unwrap();
    assert!(sim_snr.peak_snr > 80.0 && sim_snr.peak_snr < 88.0);
    assert!(pred_snr.peak_snr > 76.0 && pred_snr.peak_snr < 81.0);
    // Schreier's DC Gaussian describing-function model (predictSNR.m, F08) predicts 77.98 dB @ -6 dB
    // vs sinusoidal simulateSNR 83.45 dB @ -4 dB on 5th-order 1-bit OSR=32 (5.47 dB conservative gap)
    assert!(
        (sim_snr.peak_snr - pred_snr.peak_snr).abs() < 6.5,
        "sim peak {:.2} @ {:.1} dB vs pred peak {:.2} @ {:.1} dB\nsim={:?}\npred={:?}",
        sim_snr.peak_snr,
        sim_snr.peak_amp,
        pred_snr.peak_snr,
        pred_snr.peak_amp,
        sim_snr.snr,
        pred_snr.snr
    );
}

#[test]
fn test_p1_10_p1_15_complex_gain_and_lti_singularities() {
    // P1-10: Complex gain k = j preserved through ComplexTf -> Zpk -> Json -> Zpk
    let ctf_j = ComplexTf {
        num: vec![C64::I],
        den: vec![C64::ONE],
        ts: 1.0,
    };
    let zpk_j = ctf_j.to_zpk();
    assert!((zpk_j.k - C64::I).abs() < 1e-14, "Complex gain j lost: {:?}", zpk_j.k);
    assert!((zpk_j.eval_at(C64::ONE) - C64::I).abs() < 1e-14);
    let roundtrip = Json::from_zpk(&zpk_j).as_zpk().unwrap();
    assert!((roundtrip.k - C64::I).abs() < 1e-14);

    // Asymmetric real-I/Q quadrature modulator with nonzero complex image gain ISTF = 0.5*j
    let abcd_asym = Matrix::from_rows(&[
        vec![0.5, 0.0, 0.0, 0.0, 0.0, 0.0],
        vec![0.0, 0.5, 0.0, 0.0, 0.0, 0.0],
        vec![0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        vec![0.0, 0.0, 1.0, 0.0, 0.0, 0.0], // y_i has +1 * u_r -> du_img = +0.5*j!
    ]);
    let q_asym = try_calculate_qtf_real(&abcd_asym, 1.0, 1.0).unwrap();
    assert!(
        (q_asym.istf.eval_at(C64::ONE) - C64::new(0.0, 0.5)).abs() < 1e-12,
        "Asymmetric I/Q complex image gain lost: {:?}",
        q_asym.istf.eval_at(C64::ONE)
    );

    // Standard QNTF realization + mapQtoR matched check
    let qntf = synthesize_qntf(4, 32.0, 0.0625, -60.0, -25.0, 1).unwrap();
    let qreal = realize_qntf(&qntf, "FB").unwrap();
    let qtfs = try_calculate_qtf_complex(&qreal.abcd_q, 1.0).unwrap();
    assert!(max_tf_diff(&qntf, &qtfs.ntf, true) < 1e-8);
    let qtfs_r = try_calculate_qtf_real(&qreal.abcd_r, 1.0, 1.0).unwrap();
    assert!(max_tf_diff(&qntf, &qtfs_r.ntf, true) < 1e-8);
    assert!(qtfs_r.intf.h_inf(true) < 1e-8);

    // P1-15: impL1 returns L1 = 1 - 1/NTF impulse vector; removable 0/0 = 1; unit-circle pole h_inf = Inf
    let ntf1 = Zpk::discrete(vec![C64::ONE], vec![C64::ZERO], 1.0); // 1 - z^-1 => L1 = -z^-1/(1-z^-1) = -z^-1 - z^-2 - ...
    let h_l1 = imp_l1(&ntf1, 4);
    assert_eq!(h_l1.len(), 5);
    assert!(h_l1[0].abs() < 1e-14);
    for k in 1..=4 {
        assert!((h_l1[k] + 1.0).abs() < 1e-13, "impL1(1-z^-1)[{}] = {}", k, h_l1[k]);
    }
    let rem = Zpk::discrete(vec![C64::ONE], vec![C64::ONE], 1.0);
    assert!((rem.eval_at(C64::ONE) - C64::ONE).abs() < 1e-14, "(z-1)/(z-1) at z=1 must be 1");
    let pole_uc = Zpk::discrete(vec![], vec![C64::ONE], 1.0);
    assert!(pole_uc.h_inf(false).is_infinite(), "Unit-circle pole must report infinite h_inf");
}

#[test]
fn test_p1_13_bipolar_ms_weighted_dw_esl_and_qesl() {
    // 1. Astra's exact P1-13 bipolar simulateMS check: M=4, v=[-4,-2,0,2,4]
    let v_bip = [-4, -2, 0, 2, 4];
    let ms = try_simulate_ms(&v_bip, 4, None, 0.0, None, None, None, 1).unwrap();
    assert_eq!(ms.y_dac, vec![-4.0, -2.0, 0.0, 2.0, 4.0]);

    // Invalid parity (odd code for even W=4) rejected!
    assert!(try_simulate_ms(&[1], 4, None, 0.0, None, None, None, 1).is_err());

    // Weighted nominal elements dw = [1, 1, 2, 2] (W = 6), bipolar codes [-6, -4, -2, 0, 2, 4, 6]
    let ms_w = try_simulate_ms(&[-6, -4, -2, 0, 2, 4, 6], 4, None, 0.0, Some(&[1, 1, 2, 2]), None, None, 1).unwrap();
    assert_eq!(ms_w.y_dac, vec![-6.0, -4.0, -2.0, 0.0, 2.0, 4.0, 6.0]);

    // Unattainable nominal weight (dw = [2, 2], W = 4, target_w = 1 <=> v = -2) rejected!
    assert!(try_simulate_ms(&[-2], 2, None, 0.0, Some(&[2, 2]), None, None, 1).is_err());

    // Legacy unipolar simulateESL: accepts 0..=4 and rejects negative values!
    let esl = try_simulate_esl(&[0, 1, 2, 3, 4], None, 4, None, None).unwrap();
    assert_eq!(esl.y_dac, vec![0.0, 1.0, 2.0, 3.0, 4.0]);
    assert!(try_simulate_esl(&[-1, 2], None, 4, None, None).is_err());

    // simulateQESL rejects mismatched v_re / v_im lengths!
    let mtf = default_dwa_mtf();
    assert!(try_simulate_qesl(&[1, 2, 3], &[1, 2], 4, &mtf, None, None).is_err());

    // DWA spectral shaping effectiveness under 1% mismatch (bipolar)
    let osr = 32.0;
    let m = 16usize;
    let n_fft = 8192usize;
    let sig_bin = 43usize;
    let ntf = synthesize_ntf(3, osr, NtfOpt::Optimized, 2.0, 0.0).unwrap();
    let u: Vec<f64> = (0..n_fft)
        .map(|t| 0.5 * (m as f64) * (2.0 * PI * (sig_bin as f64) / (n_fft as f64) * (t as f64)).sin())
        .collect();
    let sim = try_simulate_dsm_ntf_opts(&u, &ntf, m + 1, None, false).unwrap();
    let v_bipolar: Vec<i32> = sim.v.iter().map(|&v| v.round() as i32).collect();

    let mut rng = Rng::from_seed(99);
    let elem_vals: Vec<f64> = (0..m).map(|_| 1.0 + 0.01 * rng.normal()).collect();
    let dwa = try_simulate_ms(&v_bipolar, m, Some(&default_dwa_mtf()), 0.0, None, Some(&elem_vals), None, 1).unwrap();

    let y_therm: Vec<f64> = v_bipolar
        .iter()
        .map(|&vb| {
            let cnt = ((vb + m as i32) / 2) as usize;
            elem_vals
                .iter()
                .enumerate()
                .map(|(i, &w)| if i < cnt { w } else { -w })
                .sum::<f64>()
        })
        .collect();
    let win = ds_hann(n_fft);
    let f2_bin = ((0.5 / osr) * (n_fft as f64)).round() as usize;
    let snr_of = |sig: &[f64]| -> f64 {
        let mean = sig.iter().sum::<f64>() / (sig.len() as f64);
        let w: Vec<f64> = sig.iter().zip(win.iter()).map(|(&s, &wi)| (s - mean) * wi).collect();
        calculate_snr(&fft_real(&w)[1..=f2_bin], sig_bin - 1, 1)
    };
    assert!(snr_of(&dwa.y_dac) > snr_of(&y_therm) + 18.0);
}

#[test]
fn test_p1_14_hbf_schreier_roles_complex_response_and_mode3() {
    let fp = 0.2;
    let delta = 1e-5;
    let hbf = design_hbf(fp, delta).unwrap();
    assert!(hbf.achieved_ripple <= delta);
    // Schreier role check: f1 is outer prototype (small length n1), f2 is inner subfilter (length n2)
    assert_eq!(hbf.f1.len(), hbf.n1);
    assert_eq!(hbf.f2.len(), hbf.n2);
    assert!(hbf.n1 <= 6);

    // Exact halfband complementarity H(f) + H(0.5 - f) == 1
    for i in 0..=50 {
        let f = 0.25 * (i as f64) / 50.0;
        let z1 = C64::cis(2.0 * PI * f);
        let z2 = C64::cis(2.0 * PI * (0.5 - f));
        let h = eval_f1(&hbf.f1, &hbf.f2, &[z1, z2]);
        assert!(((h[0] + h[1]) - C64::ONE).abs() < 1e-12);
    }

    // Complex response & exact linear-phase group delay check (not magnitude alone!)
    let n = 512usize;
    let mut imp = vec![0.0; n];
    imp[0] = 1.0;
    let h_time = try_simulate_hbf(&imp, &hbf.f1, &hbf.f2, 0).unwrap();
    let h_spec = fft_real(&h_time);
    let total_delay = ((2 * hbf.n1 - 1) * (2 * hbf.n2 - 1)) as f64;
    for k in 0..=100 {
        let f = (k as f64) / (n as f64);
        let h_zero_phase = eval_f1(&hbf.f1, &hbf.f2, &[C64::cis(2.0 * PI * f)])[0];
        let expected_causal = h_zero_phase * C64::cis(-2.0 * PI * f * total_delay);
        assert!(
            (expected_causal - h_spec[k]).abs() < 1e-11,
            "HBF complex phase/group-delay mismatch at k={}",
            k
        );
    }

    // P1-14 mode 2 (even decimation) vs mode 3 (odd decimation) and mode 4 error!
    let x6 = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
    let y0 = try_simulate_hbf(&x6, &hbf.f1, &hbf.f2, 0).unwrap();
    let y2 = try_simulate_hbf(&x6, &hbf.f1, &hbf.f2, 2).unwrap();
    let y3 = try_simulate_hbf(&x6, &hbf.f1, &hbf.f2, 3).unwrap();
    assert_eq!(y2.len(), 3);
    assert_eq!(y3.len(), 3);
    assert_eq!(y2, vec![y0[0], y0[2], y0[4]]);
    assert_eq!(y3, vec![y0[1], y0[3], y0[5]]);
    assert!(try_simulate_hbf(&x6, &hbf.f1, &hbf.f2, 4).is_err());
}

#[test]
fn test_p1_1_p1_3_p1_22_p2_2_p2_3_p2_4_p2_7_p3_1_cli_and_hardening() {
    // 1. P1-1: All Astra-reproduced abort inputs return ok: false without panicking!
    let bad_cases = [
        ("calculateTF", r#"{"ABCD":[]}"#),
        ("stuffABCD", r#"{"a":[]}"#),
        ("realizeQNTF", r#"{"ntf":{"zeros":[],"poles":[0],"k":1}}"#),
        ("simulateQSNR", r#"{"ntf":{"zeros":[],"poles":[],"k":1},"osr":32,"k":8}"#),
        ("simulateSNR", r#"{"ABCD":[[1,1,-1],[1,0,0]],"f0":2,"k":8}"#),
        ("synthesizeNTF", r#"{"order":"bad"}"#),
        ("synthesizeNTF", r#"{"order":3.5}"#),
    ];
    for (op, raw) in bad_cases {
        let j = parse_json(raw).unwrap();
        let resp = dispatch_op(op, &j);
        // Zero-order simulateQSNR is valid and handled without panic; all others must be ok: false
        if op != "simulateQSNR" {
            assert_eq!(
                resp.get("ok").unwrap().as_bool(),
                Some(false),
                "Expected ok:false for {} {}",
                op,
                raw
            );
        } else {
            assert_eq!(resp.get("ok").unwrap().as_bool(), Some(true));
        }
    }

    // 20,000 nested arrays rejected cleanly by MAX_JSON_DEPTH (no stack overflow!)
    let deep = format!("{}{}", "[".repeat(20_000), "]".repeat(20_000));
    assert!(parse_json(&deep).is_err());

    // P2-2: Strict RFC 8259 JSON grammar
    assert!(parse_json("01").is_err());
    assert!(parse_json("1.").is_err());
    assert!(parse_json("1e999").is_err());
    assert!(parse_json("{\"a\":1,\"a\":2}").is_err());
    assert!(parse_json("\"bad\x01ctrl\"").is_err());
    let emoji = parse_json(r#""\uD83D\uDE00""#).unwrap();
    assert_eq!(emoji.as_str(), Some("😀"));

    // P1-3: Lossless round-trip JSON formatting for 1e-16!
    let eval_in = parse_json(r#"{"tf":{"zeros":[],"poles":[],"k":1e-16},"f":[0.1]}"#).unwrap();
    let eval_out = dispatch_op("evalTF", &eval_in);
    let ser = eval_out.to_string_compact();
    let reparsed = parse_json(&ser).unwrap();
    let h0 = reparsed.get("result").unwrap().get("H").unwrap().as_c64_vec().unwrap()[0];
    assert!(
        (h0.re - 1e-16).abs() < 1e-30,
        "1e-16 truncated during JSON roundtrip: got {:?}",
        h0
    );

    // P1-22: Filesystem write blocked in default dispatch_op
    let fs_in = parse_json(r#"{"tf":{"zeros":[1],"poles":[0],"k":1},"svg_out":"/tmp/should_not_write.svg"}"#).unwrap();
    let fs_out = dispatch_op("plotPZ", &fs_in);
    assert_eq!(fs_out.get("ok").unwrap().as_bool(), Some(false));
    assert_eq!(
        fs_out.get("error").unwrap().get("code").unwrap().as_str(),
        Some("FS_WRITE_DISABLED")
    );

    // P2-3: Machine-readable JSON Schema
    let sch = op_schema_json(Some("simulateDSM"));
    assert_eq!(sch.get("ok").unwrap().as_bool(), Some(true));
    assert!(sch.get("schema").unwrap().get("oneOf").is_some());

    // P2-4: Pipeline rejects duplicate step IDs & supports array indexing + return_outputs pruning
    let dup_pipe = parse_json(
        r#"{"steps":[{"id":"s1","op":"ds_f1f2","args":{}},{"id":"s1","op":"ds_f1f2","args":{}}]}"#,
    )
    .unwrap();
    assert_eq!(run_pipeline(&dup_pipe).get("ok").unwrap().as_bool(), Some(false));

    let idx_pipe = parse_json(
        r#"{
            "steps": [
                {"id":"s1","op":"ds_optzeros","args":{"n":3,"opt":1}},
                {"id":"s2","op":"db_convert","args":{"x":"$s1.zeros[2]","mode":"dbv"}}
            ],
            "return_outputs": ["s2"]
        }"#,
    )
    .unwrap();
    let idx_out = run_pipeline(&idx_pipe);
    assert_eq!(idx_out.get("ok").unwrap().as_bool(), Some(true));
    assert!(idx_out.get("outputs").unwrap().get("s1").is_none());
    assert!(idx_out.get("outputs").unwrap().get("s2").is_some());

    // P2-7: 1st-order DT edaFlow omits empty g[], and CT edaFlow emits real parameter real arrays!
    let eda1 = dispatch_op("edaFlow", &parse_json(r#"{"order":1,"osr":64,"form":"CRFB"}"#).unwrap());
    assert_eq!(eda1.get("ok").unwrap().as_bool(), Some(true));
    let va1 = eda1.get("result").unwrap().get("veriloga_param_fragment").unwrap().as_str().unwrap();
    assert!(!va1.contains("real g["), "1st-order DT Verilog-A must not declare empty g[]");
    assert_eq!(eda1.get("result").unwrap().get("ntf_verified").unwrap().as_bool(), Some(true));

    let eda_ct = dispatch_op("edaFlow", &parse_json(r#"{"order":3,"osr":64,"domain":"CT","form":"FB","tdac":[0.5,1.5],"nlev":16}"#).unwrap());
    assert_eq!(eda_ct.get("ok").unwrap().as_bool(), Some(true));
    let va_ct = eda_ct.get("result").unwrap().get("veriloga_param_fragment").unwrap().as_str().unwrap();
    assert!(va_ct.contains("parameter real abcdc_flat"));

    // P3-1: circ_smooth Hann weighting + large window no panic; plotPZ clipping indicator
    let cs = circ_smooth(&[1.0, 0.0, 0.0, 0.0, 0.0], 21);
    assert_eq!(cs.len(), 5);
    assert!(cs.iter().all(|v| v.is_finite()));
    let distant = Zpk::discrete(vec![C64::from_real(3.5)], vec![C64::from_real(2.5)], 1.0);
    let pz_svg = plot_pz(&distant, "Clipped Test", &FigureStyle::default());
    assert!(pz_svg.contains("clipped"), "plotPZ must indicate clipped poles/zeros");
}

#[test]
fn test_all_14_demos_pipeline_plotting_and_benchmarks() {
    for (name, _) in list_demos() {
        let out = run_demo(name, true).unwrap_or_else(|e| panic!("Demo {} failed: {}", name, e));
        assert!(!out.name.is_empty());
        for (fname, svg) in &out.svgs {
            assert!(svg.starts_with("<svg"), "Invalid SVG {} in {}", fname, name);
            assert!(svg.ends_with("</svg>"));
        }
    }

    let cat = catalog_json();
    assert!(cat.get("operations_count").unwrap().as_usize().unwrap() >= 45);

    let pipe_json = parse_json(
        r#"{
            "steps": [
                { "id": "s1", "op": "synthesizeNTF", "args": { "order": 4, "osr": 32, "opt": 1, "H_inf": 1.5 } },
                { "id": "s2", "op": "realizeNTF", "args": { "ntf": "$s1.ntf", "form": "CRFF" } },
                { "id": "s3", "op": "scaleABCD", "args": { "ABCD": "$s2.ABCD", "nlev": 2, "xlim": 1.0, "N_sim": 8192 } },
                { "id": "s4", "op": "calculateTF", "args": { "ABCD": "$s3.ABCD" } },
                { "id": "s5", "op": "simulateSNR", "args": { "ABCD": "$s3.ABCD", "osr": 32, "amp": [-40, -10, -4], "k": 12 } }
            ]
        }"#,
    )
    .unwrap();
    let pipe_out = run_pipeline(&pipe_json);
    assert_eq!(pipe_out.get("ok").unwrap().as_bool(), Some(true), "Pipeline failed: {}", pipe_out.to_string_pretty());

    let ntf = synthesize_ntf(3, 64.0, NtfOpt::Optimized, 1.5, 0.0).unwrap();
    let coeffs = realize_ntf(&ntf, Topology::CRFB, None).unwrap();
    let abcd = stuff_abcd(&coeffs.a, &coeffs.g, &coeffs.b, &coeffs.c, Topology::CRFB);
    let style = FigureStyle::default();
    assert!(plot_pz(&ntf, "PZ", &style).starts_with("<svg"));
    assert!(document_ntf(&ntf, None, 64.0, 0.0, false, &style).svg.starts_with("<svg"));
    assert!(plot_example_spectrum(&ntf, 1, 64.0, 0.0, &style).svg.starts_with("<svg"));
    assert!(plot_example_spectrum_abcd(&abcd, 1, 64.0, 0.0, &style).svg.starts_with("<svg"));
    assert!(lollipop_svg(&[0.0, 1.0, 2.0], &[1.0, -0.5, 0.25], "imp", &style).starts_with("<svg"));
    assert!(plot_usage_svg(&[vec![1, 0, 1], vec![0, 1, 0]], 3, "u", &style).starts_with("<svg"));
    assert!(dsi_plot_svg(&[[0.0, 0.0], [1.0, 0.0], [0.5, 1.0]], None, "pis", &style).starts_with("<svg"));
    assert!(bilogplot_svg(&[0.2, 0.24, 0.26, 0.3], &[-20.0, -60.0, -60.0, -20.0], 0.25, "bp", &style).starts_with("<svg"));

    let b = run_benchmarks();
    assert_eq!(b.get("ok").unwrap().as_bool(), Some(true));
}

#[test]
fn test_astra_round2_f01_through_f20_regressions() {
    // =========================================================================
    // F01: 2D dsistest & find2dPIS scale-invariance under arbitrary D1 * umax
    // =========================================================================
    // Witness: x1' = 0.5*x1 - 1e-15*u + 0.6*Q(1e-15*u), x2' = 0.5*x2, umax = 1e15.
    // At x = (-1, 0), u = +1e15 gives x1' = -0.9 in [-1,1], u = -1e15 gives x1' = +1.1 (outside),
    // and interior switch u = 0+ gives x1' = +0.1 while x = (+1, 0), u = 0+ gives x1' = +1.1 (outside!).
    // Even tighter: x1' = 0.5*x1 - 0.65e-15*u + 0.6*Q(1e-15*u), umax = 1e15 on [-1, 1]^2:
    //   At x1 = +1, u = +1e15 -> 0.5 - 0.65 + 0.6 = +0.45 (INSIDE!)
    //   At x1 = +1, u = -1e15 -> 0.5 + 0.65 - 0.6 = +0.55 (INSIDE!)
    //   At x1 = +1, u = 0+    -> 0.5 + 0 + 0.6    = +1.10 (OUTSIDE by 0.10!)
    let abcd_f01 = Matrix::from_rows(&[
        vec![0.5, 0.0, -0.65e-15, 0.6],
        vec![0.0, 0.5, 0.0, 0.25],
        vec![0.0, 0.0, 1.0e-15, 0.0],
    ]);
    let box_pts = vec![
        vec![-1.0, -1.0],
        vec![1.0, -1.0],
        vec![1.0, 1.0],
        vec![-1.0, 1.0],
    ];
    let box_hull = qhull(&box_pts);
    let chk_f01 = dsistest(&box_hull, &abcd_f01, 1.0e15, 2);
    assert!(
        !chk_f01.is_invariant && chk_f01.certification == CertificationStatus::NotInvariant,
        "F01 regression: dsistest missed D1=1e-15, umax=1e15 interior switching! got {:?}",
        chk_f01
    );
    assert!(chk_f01.max_violation > 0.09);

    // Input-unit rescaling invariance: (B1 * S, D1 * S, umax / S) must match!
    let abcd_f01_unit = Matrix::from_rows(&[
        vec![0.5, 0.0, -0.65, 0.6],
        vec![0.0, 0.5, 0.0, 0.25],
        vec![0.0, 0.0, 1.0, 0.0],
    ]);
    let chk_f01_unit = dsistest(&box_hull, &abcd_f01_unit, 1.0, 2);
    assert_eq!(chk_f01.is_invariant, chk_f01_unit.is_invariant);
    assert!((chk_f01.max_violation - chk_f01_unit.max_violation).abs() < 1e-12);

    // find2dPIS on abcd_f01 MUST expand past x1 = 1.2 (since 0.5*x1 + 0.6 <= x1 => x1 >= 1.2) and certify!
    let pis_f01 = find2d_pis(1.0e15, &abcd_f01, 2, 120).unwrap();
    assert!(pis_f01.verification.is_invariant);
    assert_eq!(
        pis_f01.verification.certification,
        CertificationStatus::CertifiedInvariant
    );
    let max_x1 = pis_f01
        .hull
        .vertices
        .iter()
        .map(|v| v[0])
        .fold(f64::NEG_INFINITY, f64::max);
    assert!(max_x1 >= 1.2 - 1e-9, "F01 find2dPIS max_x1 = {} < 1.2", max_x1);

    // =========================================================================
    // F02: Exact Schreier stuffABCD.m & mapABCD.m across CRFBD (n>2) & PFF
    // =========================================================================
    let crfbd3 = try_stuff_abcd(
        &[0.1, 0.2, 0.3],
        &[0.1],
        &[1.0, 2.0, 3.0, 4.0],
        &[1.0, 1.1, 1.2],
        Topology::CRFBD,
    )
    .unwrap();
    assert_matrix_close(
        &crfbd3,
        &[
            vec![1.0, 0.0, 0.0, 1.0, -0.1],
            vec![1.0, 0.89, -0.1, 2.7, -0.27],
            vec![0.0, 1.1, 1.0, 3.0, -0.3],
            vec![0.0, 0.0, 1.2, 4.0, 0.0],
        ],
        1e-13,
        "F02 CRFBD order-3 Schreier matrix",
    );
    let m_crfbd3 = map_abcd(&crfbd3, Topology::CRFBD).unwrap();
    for (got, exp) in m_crfbd3.a.iter().zip([0.1, 0.2, 0.3]) {
        assert!((got - exp).abs() < 1e-13);
    }
    for (got, exp) in m_crfbd3.b.iter().zip([1.0, 2.0, 3.0, 4.0]) {
        assert!((got - exp).abs() < 1e-13);
    }

    let pff5 = try_stuff_abcd(
        &[0.1, 0.2, 0.3, 0.4, 0.5],
        &[0.1, 1.5],
        &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        &[1.0, 1.1, 1.2, 1.3, 1.4],
        Topology::PFF,
    )
    .unwrap();
    let expected_b2 = [-1.0, 0.0, 0.0, -1.3, 0.0, 0.0];
    for (r, &eb) in expected_b2.iter().enumerate() {
        assert!(
            (pff5[(r, 6)] - eb).abs() < 1e-13,
            "F02 PFF B2[{}] got {} expected {}",
            r,
            pff5[(r, 6)],
            eb
        );
    }
    let m_pff5 = map_abcd(&pff5, Topology::PFF).unwrap();
    for (got, exp) in m_pff5.a.iter().zip([0.1, 0.2, 0.3, 0.4, 0.5]) {
        assert!((got - exp).abs() < 1e-12);
    }
    for (got, exp) in m_pff5.b.iter().zip([1.0, 2.0, 3.0, 4.0, 5.0, 6.0]) {
        assert!((got - exp).abs() < 1e-12);
    }
    for (got, exp) in m_pff5.c.iter().zip([1.0, 1.1, 1.2, 1.3, 1.4]) {
        assert!((got - exp).abs() < 1e-12);
    }

    // Dual-band PFF realizeNTF + stuffABCD + calculateTF roundtrip (odd order 5 & even order 6)
    let pff_ntf5 = Zpk::discrete(
        vec![
            C64::ONE,
            C64::cis(0.2),
            C64::cis(-0.2),
            C64::cis(1.4),
            C64::cis(-1.4),
        ],
        vec![
            C64::from_real(0.5),
            C64::new(0.6, 0.2),
            C64::new(0.6, -0.2),
            C64::new(0.1, 0.7),
            C64::new(0.1, -0.7),
        ],
        1.0,
    );
    let pff_c5 = realize_ntf(&pff_ntf5, Topology::PFF, None).unwrap();
    let pff_abcd5 = try_stuff_abcd(&pff_c5.a, &pff_c5.g, &pff_c5.b, &pff_c5.c, Topology::PFF).unwrap();
    let (pff_ntf5_calc, pff_stf5_calc) = try_calculate_tf(&pff_abcd5, 1.0).unwrap();
    assert!(max_tf_diff(&pff_ntf5, &pff_ntf5_calc, false) < 1e-8);
    assert!(max_tf_diff(&Zpk::discrete(vec![], vec![], 1.0), &pff_stf5_calc, false) < 1e-8);

    let pff_ntf6 = Zpk::discrete(
        vec![
            C64::cis(0.15),
            C64::cis(-0.15),
            C64::cis(1.2),
            C64::cis(-1.2),
            C64::cis(1.5),
            C64::cis(-1.5),
        ],
        vec![
            C64::new(0.7, 0.15),
            C64::new(0.7, -0.15),
            C64::new(0.2, 0.65),
            C64::new(0.2, -0.65),
            C64::new(0.05, 0.75),
            C64::new(0.05, -0.75),
        ],
        1.0,
    );
    let pff_c6 = realize_ntf(&pff_ntf6, Topology::PFF, None).unwrap();
    let pff_abcd6 = try_stuff_abcd(&pff_c6.a, &pff_c6.g, &pff_c6.b, &pff_c6.c, Topology::PFF).unwrap();
    let (pff_ntf6_calc, pff_stf6_calc) = try_calculate_tf(&pff_abcd6, 1.0).unwrap();
    assert!(max_tf_diff(&pff_ntf6, &pff_ntf6_calc, false) < 1e-8);
    assert!(max_tf_diff(&Zpk::discrete(vec![], vec![], 1.0), &pff_stf6_calc, false) < 1e-8);

    // =========================================================================
    // F03: Zero-panic JSON \uXXXX multi-byte escape, bquantize nsd, plotExampleSpectrum f0
    // =========================================================================
    assert!(
        parse_json("{\"x\":\"\\u0😀\"}").is_err(),
        "F03: malformed \\u escape containing multi-byte UTF-8 must return Err without panic"
    );
    let bq_bad = dispatch_op(
        "bquantize",
        &parse_json(r#"{"x":[0.33],"nsd":9223372036854775807}"#).unwrap(),
    );
    assert_eq!(bq_bad.get("ok").unwrap().as_bool(), Some(false));

    let pes_bad = dispatch_op(
        "plotExampleSpectrum",
        &parse_json(r#"{"ntf":{"zeros":[1],"poles":[0],"k":1},"osr":32,"f0":2}"#).unwrap(),
    );
    assert_eq!(pes_bad.get("ok").unwrap().as_bool(), Some(false));

    // =========================================================================
    // F04: Hard CPU/memory resource caps across CLI/agent ops
    // =========================================================================
    let rmsg_bad = dispatch_op(
        "rmsGain",
        &parse_json(r#"{"tf":{"zeros":[1],"poles":[0],"k":1},"f1":0,"f2":0.01,"n":9223372036854775807}"#).unwrap(),
    );
    assert_eq!(rmsg_bad.get("ok").unwrap().as_bool(), Some(false));

    let c2d_bad = dispatch_op(
        "mapCtoD",
        &parse_json(r#"{"ABCDc":[[0,0,0],[0,0,1]],"tdac":[0,5000]}"#).unwrap(),
    );
    assert_eq!(c2d_bad.get("ok").unwrap().as_bool(), Some(false));

    let therm_bad = dispatch_op(
        "ds_therm",
        &parse_json(r#"{"v":[0,1,2,3],"M":10000000}"#).unwrap(),
    );
    assert_eq!(therm_bad.get("ok").unwrap().as_bool(), Some(false));

    // =========================================================================
    // F05: Non-finite float rejection (zero silent null serialization)
    // =========================================================================
    assert!(Json::try_from_f64_vec(&[1.0, f64::NAN], "x").is_err());
    assert!(Json::try_from_f64_vec(&[1.0, f64::INFINITY], "x").is_err());
    let stuff_ovf = dispatch_op(
        "stuffABCD",
        &parse_json(r#"{"a":[1,1],"g":[0],"b":[1e308,1e308,0],"c":[2,1]}"#).unwrap(),
    );
    assert_eq!(stuff_ovf.get("ok").unwrap().as_bool(), Some(false));
    assert!(!stuff_ovf.to_string_compact().contains(":null"));

    let hbf_ovf = dispatch_op(
        "simulateHBF",
        &parse_json(r#"{"x":[1e308,1e308,1e308],"f1":[1e308],"f2":[1e308]}"#).unwrap(),
    );
    assert_eq!(hbf_ovf.get("ok").unwrap().as_bool(), Some(false));

    // =========================================================================
    // F06: IEEE-754 exponent scaling in C64::Div, SVD, 2x2 eig, and evalTF pole vs overflow
    // =========================================================================
    let q_direct = C64::from_real(1e308) / C64::new(0.5, -0.5);
    assert!(
        (q_direct.re - 1e308).abs() / 1e308 < 1e-12
            && (q_direct.im - 1e308).abs() / 1e308 < 1e-12
    );
    let eval_big = dispatch_op(
        "evalTF",
        &parse_json(r#"{"tf":{"zeros":[],"poles":[{"re":0.5,"im":-0.5}],"k":1e308},"f":[0]}"#).unwrap(),
    );
    assert_eq!(eval_big.get("ok").unwrap().as_bool(), Some(true));
    let h_big = eval_big.get("result").unwrap().get("H").unwrap().as_c64_vec().unwrap()[0];
    // At f=0 (z=1), z - (0.5 - 0.5j) = 0.5 + 0.5j, so 1e308 / (0.5 + 0.5j) = 1e308 - j*1e308
    assert!((h_big.re - 1e308).abs() / 1e308 < 1e-12 && (h_big.im + 1e308).abs() / 1e308 < 1e-12);
    assert_eq!(
        eval_big.get("result").unwrap().get("is_pole").unwrap().as_arr().unwrap()[0].as_bool(),
        Some(false)
    );

    let eval_pole = dispatch_op(
        "evalTF",
        &parse_json(r#"{"tf":{"zeros":[],"poles":[1],"k":1},"f":[0]}"#).unwrap(),
    );
    assert_eq!(eval_pole.get("ok").unwrap().as_bool(), Some(true));
    assert!(matches!(
        eval_pole.get("result").unwrap().get("H").unwrap().as_arr().unwrap()[0],
        Json::Null
    ));
    assert_eq!(
        eval_pole.get("result").unwrap().get("is_pole").unwrap().as_arr().unwrap()[0].as_bool(),
        Some(true)
    );

    let eval_ovf = dispatch_op(
        "evalTF",
        &parse_json(r#"{"tf":{"zeros":[3],"poles":[0.1],"k":1e308},"f":[0.5]}"#).unwrap(),
    );
    assert_eq!(eval_ovf.get("ok").unwrap().as_bool(), Some(false));
    assert_eq!(
        eval_ovf.get("error").unwrap().get("code").unwrap().as_str(),
        Some("NUMERICAL_OVERFLOW")
    );

    // Off-diagonal unbalanced 2x2 matrix [[0, 1e200], [1e-200, 0]] -> eigenvalues +-1 => NTF = (z^2 - 1)/z^2
    let abcd_unbal = Matrix::from_rows(&[
        vec![0.0, 1e200, 0.0, -1e200],
        vec![1e-200, 0.0, 0.0, 0.0],
        vec![0.0, 1.0, 0.0, 0.0],
    ]);
    let (ntf_unbal, _) = try_calculate_tf(&abcd_unbal, 1.0).unwrap();
    let target_unbal = Zpk::discrete(
        vec![C64::ONE, C64::from_real(-1.0)],
        vec![C64::ZERO, C64::ZERO],
        1.0,
    );
    assert!(max_tf_diff(&ntf_unbal, &target_unbal, false) < 1e-11);

    // Subnormal SVD at 1e-310
    let sub_eye = Matrix::from_rows(&[vec![1e-310, 0.0], vec![0.0, 1e-310]]);
    let (sub_x, sub_rank, _) = sub_eye.lstsq_vec_info(&[2e-310, 3e-310]);
    assert_eq!(sub_rank, 2);
    assert!((sub_x[0] - 2.0).abs() < 1e-12 && (sub_x[1] - 3.0).abs() < 1e-12);

    // =========================================================================
    // F07: scaleABCD full-length umax validation across 100% of trial amplitudes
    // =========================================================================
    let abcd_marginal = Matrix::from_rows(&[vec![1.0001, 0.015, 0.0], vec![0.0, 0.0, 0.0]]);
    if let Ok(sc_m) = scale_abcd(&abcd_marginal, 2, 0.0, &[1.0], None, None, 100_000) {
        assert_eq!(sc_m.valid_trials, 6);
        assert!(sc_m.xmax_after[0] <= 1.0 + 1e-6);
    }

    // =========================================================================
    // F08: Exact Schreier predictSNR DC branch identity (10-digit fixture match)
    // =========================================================================
    let ntf_pred = Zpk::discrete(vec![C64::ONE], vec![C64::from_real(0.5)], 1.0);
    let pred_dc = try_predict_snr(&ntf_pred, 64.0, Some(&[-1.0]), 0.0).unwrap();
    assert!(
        (pred_dc.sigma_e2[0] - 0.1570599799).abs() < 1e-9,
        "F08 sigma_e2 got {:.12} expected 0.1570599799",
        pred_dc.sigma_e2[0]
    );
    assert!(
        (pred_dc.k1[0] - 0.9454245760).abs() < 1e-8,
        "F08 k1 got {:.12} expected 0.9454245760",
        pred_dc.k1[0]
    );

    // =========================================================================
    // F09: Rigorous repeated-pole L1 tail bound & OptResult converged semantics
    // =========================================================================
    let ntf_rep = Zpk::discrete(vec![C64::ZERO; 3], vec![C64::from_real(0.9); 3], 1.0);
    let (l1_4, tail_4) = ntf_l1_norm_with_tail(&ntf_rep, 4);
    assert!((l1_4 - 15.85).abs() < 1e-12);
    assert!(
        tail_4 >= 984.15 - 1e-10 && (l1_4 + tail_4 - 1000.0).abs() < 1e-9,
        "F09 repeated-pole tail_4 got {} (l1 + tail = {}, exact = 1000.0)",
        tail_4,
        l1_4 + tail_4
    );

    let zero_rounds = math::optimize::minimize_constrained_detailed(
        |x| x[0] * x[0],
        |x| vec![x[0] - 1.0],
        &[2.0],
        1e-6,
        0,
    );
    assert!(
        !zero_rounds.converged,
        "F09: outer_rounds=0 must never report converged=true"
    );

    // =========================================================================
    // F10: Exact pole-coincidence & high-Q peak detection in h_inf / DocumentNTF
    // =========================================================================
    let near_cancel = Zpk::discrete(
        vec![C64::from_real(1.0000000000001)],
        vec![C64::ONE],
        1.0,
    );
    assert!(
        near_cancel.h_inf(false).is_infinite(),
        "F10: non-identical pole at z=1 must have infinite h_inf"
    );
    let doc_nc = document_ntf(&near_cancel, None, 64.0, 0.0, false, &FigureStyle::default());
    assert!(doc_nc.h_inf.is_infinite());

    let p_hq = C64::new(0.7139294171343951, 0.7002162432785624); // |p| ≈ 1 - 1e-6 at off-grid angle
    let tf_hq_complex = Zpk::discrete(vec![C64::ZERO], vec![p_hq], 1.0);
    let hinf_hq = tf_hq_complex.h_inf(true);
    let exact_hq = 1.0 / (1.0 - p_hq.abs());
    assert!(
        (hinf_hq - exact_hq).abs() / exact_hq < 1e-4,
        "F10 high-Q h_inf got {} expected {}",
        hinf_hq,
        exact_hq
    );

    // =========================================================================
    // F11: 3D qhull capacity & exact containment of 1200 Fibonacci-sphere points
    // =========================================================================
    let n_fib = 1200usize;
    let golden = PI * (3.0 - 5.0_f64.sqrt());
    let fib_pts: Vec<Vec<f64>> = (0..n_fib)
        .map(|i| {
            let y = 1.0 - 2.0 * (i as f64 + 0.5) / (n_fib as f64);
            let r = (1.0 - y * y).max(0.0).sqrt();
            let phi = golden * (i as f64);
            vec![r * phi.cos(), y, r * phi.sin()]
        })
        .collect();
    let fib_hull = try_qhull(&fib_pts).unwrap();
    assert!(!fib_hull.degenerate && !fib_hull.truncated);
    assert!(
        fib_hull.max_input_violation < 1e-9,
        "F11 3D qhull dropped sphere points! max_input_violation = {}",
        fib_hull.max_input_violation
    );
    for p in &fib_pts {
        for (n, &b) in fib_hull.normals.iter().zip(fib_hull.offsets.iter()) {
            let dot = n[0] * p[0] + n[1] * p[1] + n[2] * p[2];
            assert!(dot <= b + 1e-9);
        }
    }

    // =========================================================================
    // F12: Near-unity H_inf = 1.0001 in synthesizeNTF
    // =========================================================================
    let ntf_near1 = synthesize_ntf(1, 64.0, NtfOpt::None, 1.0001, 0.0).unwrap();
    let expected_p1 = 2.0 / 1.0001 - 1.0;
    assert!(
        (ntf_near1.poles[0].re - expected_p1).abs() < 1e-6,
        "F12 pole got {} expected {}",
        ntf_near1.poles[0].re,
        expected_p1
    );

    // =========================================================================
    // F13: Real conjugacy validation & arbitrary real NTF simulation (order 9, zeros at 0.5)
    // =========================================================================
    let non_real_sim = dispatch_op(
        "simulateDSM",
        &parse_json(r#"{"ntf":{"zeros":[{"re":0,"im":1}],"poles":[0],"k":1},"u":[0.1,-0.2,0.3]}"#).unwrap(),
    );
    assert_eq!(non_real_sim.get("ok").unwrap().as_bool(), Some(false));

    let non_real_ms = dispatch_op(
        "simulateMS",
        &parse_json(r#"{"v":[-2,0,2],"M":2,"mtf":{"zeros":[{"re":0,"im":1}],"poles":[0],"k":1}}"#).unwrap(),
    );
    assert_eq!(non_real_ms.get("ok").unwrap().as_bool(), Some(false));

    // Arbitrary 9th-order FIR NTF H(z) = ((z - 0.5)/z)^9 (NOT unit-circle zeros -> CRFB fails, SOS succeeds!)
    let ntf9 = Zpk::discrete(vec![C64::from_real(0.5); 9], vec![C64::ZERO; 9], 1.0);
    let u9: Vec<f64> = (0..64).map(|k| 0.25 * (0.2 * k as f64).sin()).collect();
    let sim9 = try_simulate_dsm_ntf_opts(&u9, &ntf9, 2, None, false).unwrap();
    assert_eq!(sim9.v.len(), 64);

    // =========================================================================
    // F14: Sub-femtosecond dt scale invariance in pulse()
    // =========================================================================
    let abcd_direct = Matrix::from_rows(&[vec![0.0, 0.0, 0.0], vec![0.0, 0.0, 1.0]]);
    let (ac, bc, cc, dc) = partition_abcd(&abcd_direct, 2);
    let p_fs = try_pulse(&ac, &bc, &cc, &dc, &[(0.0, 0.0), (0.0, 1e-15)], 1e-15, 3).unwrap();
    let yv_fs: Vec<f64> = p_fs.iter().map(|m| m[(0, 1)]).collect();
    assert_eq!(yv_fs, vec![0.0, 1.0, 0.0]);

    // =========================================================================
    // F15: Inter-grid passband ripple certification in designHBF
    // =========================================================================
    let delta_tight = 7.858277886463316e-6;
    let hbf_tight = design_hbf(0.24, delta_tight).unwrap();
    let mut check_freqs: Vec<f64> = (0..=10_000).map(|i| 0.24 * (i as f64) / 10_000.0).collect();
    check_freqs.push(0.052213277148571144);
    let check_z: Vec<C64> = check_freqs.iter().map(|&f| C64::cis(2.0 * PI * f)).collect();
    let h_vals = eval_f1(&hbf_tight.f1, &hbf_tight.f2, &check_z);
    for (&f, &hv) in check_freqs.iter().zip(h_vals.iter()) {
        let rip = (1.0 - hv.re).abs();
        assert!(
            rip <= delta_tight,
            "F15 designHBF exceeded target delta {} at f={}: ripple={}",
            delta_tight,
            f,
            rip
        );
    }

    // =========================================================================
    // F16: Accurate per-operation Draft 2020-12 JSON Schemas
    // =========================================================================
    let s_db = op_schema_json(Some("db_convert"));
    assert_eq!(
        s_db.get("schema").unwrap().get("properties").unwrap().get("x").unwrap().get("type").unwrap().as_str(),
        Some("number")
    );
    let s_rms = op_schema_json(Some("rmsGain"));
    assert_eq!(
        s_rms.get("schema").unwrap().get("properties").unwrap().get("f1").unwrap().get("type").unwrap().as_str(),
        Some("number")
    );
    assert_eq!(
        s_rms.get("schema").unwrap().get("properties").unwrap().get("f2").unwrap().get("type").unwrap().as_str(),
        Some("number")
    );
    let s_sc = op_schema_json(Some("scaleABCD"));
    assert_eq!(
        s_sc.get("schema").unwrap().get("properties").unwrap().get("f").unwrap().get("type").unwrap().as_str(),
        Some("number")
    );
    assert!(s_sc.get("schema").unwrap().get("properties").unwrap().get("xlim").unwrap().get("oneOf").is_some());
    let s_pz = op_schema_json(Some("plotPZ"));
    assert_eq!(
        s_pz.get("schema").unwrap().get("properties").unwrap().get("title").unwrap().get("type").unwrap().as_str(),
        Some("string")
    );
    let s_esl = op_schema_json(Some("ESLselect"));
    assert_eq!(
        s_esl.get("schema").unwrap().get("properties").unwrap().get("v").unwrap().get("type").unwrap().as_str(),
        Some("integer")
    );

    // =========================================================================
    // F17: Multi-segment $step(.field|[idx])* reference grammar & return_outputs check
    // =========================================================================
    let bad_ref_1 = parse_json(
        r#"{"steps":[{"id":"s1","op":"ds_optzeros","args":{"n":3,"opt":1}},{"id":"s2","op":"db_convert","args":{"x":"$s1.zeros[0][1]"}}]}"#,
    )
    .unwrap();
    assert_eq!(run_pipeline(&bad_ref_1).get("ok").unwrap().as_bool(), Some(false));

    let bad_ref_2 = parse_json(
        r#"{"steps":[{"id":"s1","op":"ds_optzeros","args":{"n":3,"opt":1}},{"id":"s2","op":"db_convert","args":{"x":"$s1.zeros[0]garbage"}}]}"#,
    )
    .unwrap();
    assert_eq!(run_pipeline(&bad_ref_2).get("ok").unwrap().as_bool(), Some(false));

    let bad_ret = parse_json(
        r#"{"steps":[{"id":"s1","op":"ds_optzeros","args":{"n":3,"opt":1}}],"return_outputs":["missing"]}"#,
    )
    .unwrap();
    assert_eq!(run_pipeline(&bad_ret).get("ok").unwrap().as_bool(), Some(false));

    let good_2d = parse_json(
        r#"{
            "steps": [
                {"id":"s1","op":"synthesizeNTF","args":{"order":2,"osr":32}},
                {"id":"s2","op":"realizeNTF","args":{"ntf":"$s1.ntf","form":"CRFB"}},
                {"id":"s3","op":"db_convert","args":{"x":"$s2.ABCD[0][2]","mode":"dbv"}}
            ],
            "return_outputs": ["s3"]
        }"#,
    )
    .unwrap();
    assert_eq!(run_pipeline(&good_2d).get("ok").unwrap().as_bool(), Some(true));

    // =========================================================================
    // F20: Normalized periodic Hann circ_smooth identity at n_smooth = 2
    // =========================================================================
    let cs2 = circ_smooth(&[1.0, 0.0, 0.0, 0.0], 2);
    for (got, exp) in cs2.iter().zip([1.0, 0.0, 0.0, 0.0]) {
        assert!((got - exp).abs() < 1e-14, "F20 circ_smooth(n=2) got {:?}", cs2);
    }
}

#[test]
fn test_astra_round3_r3_01_through_r3_10_regressions() {
    // =========================================================================
    // R3-01: mapABCD(CRFFD) output-state gain `yscale` & scaled state roundtrip
    // =========================================================================
    let r3_01 = dispatch_op(
        "mapABCD",
        &parse_json(
            r#"{"form":"CRFFD","ABCD":[[1,-0.3,0,1,-1],[1,0.7,0,3,-1],[0.1,0.17,0,3.1,-0.1],[0,0,2,0,0]]}"#,
        )
        .unwrap(),
    );
    assert_eq!(r3_01.get("ok").unwrap().as_bool(), Some(true));
    let r3_01_res = r3_01.get("result").unwrap();
    let a_got = r3_01_res.get("a").unwrap().as_f64_vec().unwrap();
    let b_got = r3_01_res.get("b").unwrap().as_f64_vec().unwrap();
    assert!((a_got[0] - 0.2).abs() < 1e-13 && (a_got[1] - 0.4).abs() < 1e-13, "R3-01 a={:?}", a_got);
    assert!(
        (b_got[0] - 1.0).abs() < 1e-13
            && (b_got[1] - 2.0).abs() < 1e-13
            && (b_got[2] - 6.0).abs() < 1e-13,
        "R3-01 b={:?}",
        b_got
    );

    // Full stuffABCD -> arbitrary non-unit diagonal state scaling (including CRFFD delay state!) -> mapABCD -> stuffABCD
    let apply_state_scale = |abcd: &Matrix, s: &[f64]| -> Matrix {
        let n_st = s.len();
        assert_eq!(abcd.rows, n_st + 1);
        let mut out = abcd.clone();
        for r in 0..n_st {
            for col in 0..n_st {
                out[(r, col)] = s[r] * abcd[(r, col)] / s[col];
            }
            for col in n_st..abcd.cols {
                out[(r, col)] = s[r] * abcd[(r, col)];
            }
        }
        for col in 0..n_st {
            out[(n_st, col)] = abcd[(n_st, col)] / s[col];
        }
        out
    };

    for &form in &[
        Topology::CRFB,
        Topology::CRFBD,
        Topology::CIFB,
        Topology::CRFF,
        Topology::CRFFD,
        Topology::CIFF,
        Topology::Stratos,
    ] {
        for &(a_ref, g_ref, b_ref, c_ref, scales) in &[
            (
                &[0.12_f64, 0.27][..],
                &[0.25_f64][..],
                &[0.8_f64, 1.4, 2.3][..],
                &[1.0_f64, 1.0][..],
                &[0.5_f64, 0.25, 0.4][..],
            ),
            (
                &[0.09_f64, 0.21, 0.38][..],
                &[0.18_f64][..],
                &[0.7_f64, 1.1, 1.9, 2.6][..],
                &[1.0_f64, 1.1, 0.9][..],
                &[0.6_f64, 0.35, 0.8, 0.3][..],
            ),
        ] {
            let abcd0 = try_stuff_abcd(a_ref, g_ref, b_ref, c_ref, form).unwrap();
            let n_st = abcd0.rows - 1;
            let abcd_s = apply_state_scale(&abcd0, &scales[..n_st]);
            let rec = map_abcd(&abcd_s, form).unwrap();
            let abcd_re = try_stuff_abcd(&rec.a, &rec.g, &rec.b, &rec.c, form).unwrap();
            let (ntf0, stf0) = try_calculate_tf(&abcd0, 1.0).unwrap();
            let (ntf_re, stf_re) = try_calculate_tf(&abcd_re, 1.0).unwrap();
            assert!(
                max_tf_diff(&ntf0, &ntf_re, false) < 1e-11,
                "Scaled NTF mismatch for {:?}",
                form
            );
            assert!(
                max_tf_diff(&stf0, &stf_re, false) < 1e-11,
                "Scaled STF mismatch for {:?}",
                form
            );
        }
    }

    // =========================================================================
    // R3-02: Pre-allocation nlev cap, weighted-DP work budget, and ZPK MAX_ORDER
    // =========================================================================
    let pis_huge_nlev = dispatch_op(
        "find2dPIS",
        &parse_json(r#"{"ABCD":[[0.5,0,1,0],[0,0.25,1,0],[0,0,0,0]],"umax":1,"max_iter":0,"nlev":9223372036854775807}"#).unwrap(),
    );
    assert_eq!(pis_huge_nlev.get("ok").unwrap().as_bool(), Some(false));
    assert_eq!(
        pis_huge_nlev.get("error").unwrap().get("code").unwrap().as_str(),
        Some("INVALID_ARG")
    );

    let mut ms_args = std::collections::BTreeMap::new();
    ms_args.insert("M".into(), Json::from_usize(8));
    ms_args.insert("dw".into(), Json::Arr(vec![Json::from_usize(4095); 8]));
    ms_args.insert("v".into(), Json::Arr(vec![Json::from_i64(0); 2000]));
    let ms_over_dp = dispatch_op("simulateMS", &Json::Obj(ms_args));
    assert_eq!(ms_over_dp.get("ok").unwrap().as_bool(), Some(false));
    assert_eq!(
        ms_over_dp.get("error").unwrap().get("code").unwrap().as_str(),
        Some("INVALID_ARG")
    );

    let ntf33 = Zpk::discrete(vec![C64::from_real(0.5); 33], vec![C64::ZERO; 33], 1.0);
    let mut sim33_args = std::collections::BTreeMap::new();
    sim33_args.insert("ntf".into(), Json::from_zpk(&ntf33));
    sim33_args.insert("u".into(), Json::from_f64_vec(&[0.1]));
    let sim33 = dispatch_op("simulateDSM", &Json::Obj(sim33_args));
    assert_eq!(sim33.get("ok").unwrap().as_bool(), Some(false));
    assert_eq!(
        sim33.get("error").unwrap().get("code").unwrap().as_str(),
        Some("INVALID_ARG")
    );

    // =========================================================================
    // R3-03: Narrow high-forcing CT pulse [0, 1e-16] with Bc = 1e16, dt = 1
    // =========================================================================
    let r3_03 = dispatch_op(
        "pulse",
        &parse_json(r#"{"ABCDc":[[0,0,10000000000000000],[1,0,0]],"tdac":[0,1e-16],"dt":1,"n_samples":3}"#).unwrap(),
    );
    assert_eq!(r3_03.get("ok").unwrap().as_bool(), Some(true));
    let yv_03 = r3_03.get("result").unwrap().get("y_v").unwrap().as_f64_vec().unwrap();
    assert!((yv_03[0] - 0.0).abs() < 1e-12);
    assert!((yv_03[1] - 1.0).abs() < 1e-12, "R3-03 y_v={:?}", yv_03);
    assert!((yv_03[2] - 1.0).abs() < 1e-12, "R3-03 y_v={:?}", yv_03);

    // =========================================================================
    // R3-04: Component-preserving C64::Div, exponent-tracked ZPK eval, scaled rmsGain
    // =========================================================================
    let r3_04_a = dispatch_op(
        "evalTF",
        &parse_json(r#"{"tf":{"zeros":[],"poles":[0],"k":{"re":1e308,"im":1e-308}},"f":[0]}"#).unwrap(),
    );
    assert_eq!(r3_04_a.get("ok").unwrap().as_bool(), Some(true));
    let h_04a = r3_04_a.get("result").unwrap().get("H").unwrap().as_c64_vec().unwrap()[0];
    assert!((h_04a.re - 1e308).abs() / 1e308 < 1e-12);
    assert!((h_04a.im - 1e-308).abs() / 1e-308 < 1e-12, "Lost 1e-308 im part: {:?}", h_04a);

    let r3_04_b = dispatch_op(
        "evalTF",
        &parse_json(r#"{"tf":{"zeros":[-1e308,-1],"poles":[0,-5e307],"k":1e10},"f":[0]}"#).unwrap(),
    );
    assert_eq!(r3_04_b.get("ok").unwrap().as_bool(), Some(true));
    let h_04b = r3_04_b.get("result").unwrap().get("H").unwrap().as_c64_vec().unwrap()[0];
    assert!((h_04b.re - 4.0e10).abs() / 4.0e10 < 1e-12, "R3-04b got {:?}", h_04b);

    let r3_04_c1 = dispatch_op(
        "rmsGain",
        &parse_json(r#"{"tf":{"zeros":[],"poles":[],"k":1e154},"f1":0,"f2":0.5,"n":100}"#).unwrap(),
    );
    assert_eq!(r3_04_c1.get("ok").unwrap().as_bool(), Some(true));
    let g_hi = r3_04_c1.get("result").unwrap().get("rms_gain").unwrap().as_f64().unwrap();
    assert!((g_hi - 1e154).abs() / 1e154 < 1e-12);

    let r3_04_c2 = dispatch_op(
        "rmsGain",
        &parse_json(r#"{"tf":{"zeros":[],"poles":[],"k":1e-200},"f1":0,"f2":0.5,"n":100}"#).unwrap(),
    );
    assert_eq!(r3_04_c2.get("ok").unwrap().as_bool(), Some(true));
    let g_lo = r3_04_c2.get("result").unwrap().get("rms_gain").unwrap().as_f64().unwrap();
    assert!((g_lo - 1e-200).abs() / 1e-200 < 1e-12);

    // =========================================================================
    // R3-05: Zero unexpected nulls under ok:true in DocumentNTF & simulateDSM
    // =========================================================================
    let doc_1e308 = dispatch_op(
        "DocumentNTF",
        &parse_json(r#"{"ntf":{"zeros":[],"poles":[],"k":1e308}}"#).unwrap(),
    );
    assert_eq!(doc_1e308.get("ok").unwrap().as_bool(), Some(true));
    let ib_6160 = doc_1e308
        .get("result")
        .unwrap()
        .get("inband_rms_gain_db")
        .unwrap()
        .as_f64()
        .unwrap();
    assert!((ib_6160 - 6160.0).abs() < 1e-9, "Expected 6160 dB, got {}", ib_6160);

    let sim_ovf = dispatch_op(
        "simulateDSM",
        &parse_json(r#"{"ABCD":[[1e308,1,0],[0,0,0]],"u":[1,1,1,1],"record_states":true}"#).unwrap(),
    );
    assert_eq!(sim_ovf.get("ok").unwrap().as_bool(), Some(false));
    assert_eq!(
        sim_ovf.get("error").unwrap().get("code").unwrap().as_str(),
        Some("NUMERICAL_OVERFLOW")
    );
    assert!(!sim_ovf.to_string_compact().contains(":null"));

    // =========================================================================
    // R3-06: Finite near-unit pole p = 0.9999999999999999 has finite H_inf = 2^53
    // =========================================================================
    let doc_near_uc = dispatch_op(
        "DocumentNTF",
        &parse_json(r#"{"ntf":{"zeros":[0],"poles":[0.9999999999999999],"k":1}}"#).unwrap(),
    );
    assert_eq!(doc_near_uc.get("ok").unwrap().as_bool(), Some(true));
    let doc_res = doc_near_uc.get("result").unwrap();
    assert_eq!(doc_res.get("h_inf_is_infinite").unwrap().as_bool(), Some(false));
    let hinf_2p53 = doc_res.get("h_inf").unwrap().as_f64().unwrap();
    assert!(
        (hinf_2p53 - 9007199254740992.0).abs() / 9007199254740992.0 < 1e-12,
        "R3-06 h_inf got {} expected 9007199254740992",
        hinf_2p53
    );

    // =========================================================================
    // R3-07: Bidirectional Schema / Runtime consistency (simulateQSNR, xlim=1e-12, Complex {})
    // =========================================================================
    let qsnr_sch_env = op_schema_json(Some("simulateQSNR"));
    let qsnr_sch = qsnr_sch_env.get("schema").unwrap();
    assert!(qsnr_sch.get("required").is_none());
    assert!(qsnr_sch.get("properties").unwrap().get("ABCDq").is_some());
    assert!(qsnr_sch.get("properties").unwrap().get("ntf").is_some());
    assert!(qsnr_sch.get("oneOf").is_some());

    let qsnr_abcdq = dispatch_op(
        "simulateQSNR",
        &parse_json(r#"{"ABCDq":[[1,1,-1],[1,1,0]],"k":10,"amp":[-6],"osr":16}"#).unwrap(),
    );
    assert_eq!(qsnr_abcdq.get("ok").unwrap().as_bool(), Some(true));
    let qsnr_both = dispatch_op(
        "simulateQSNR",
        &parse_json(r#"{"ABCDq":[[1,1,-1],[1,1,0]],"ntf":{"zeros":[1],"poles":[0],"k":1},"k":10,"amp":[-6],"osr":16}"#).unwrap(),
    );
    assert_eq!(qsnr_both.get("ok").unwrap().as_bool(), Some(false));

    // Complex {} rejected at runtime AND has minProperties: 1 in schema
    assert!(parse_json("{}").unwrap().as_c64().is_err());
    let c_def = qsnr_sch.get("$defs").unwrap().get("Complex").unwrap().get("oneOf").unwrap().as_arr().unwrap();
    assert_eq!(c_def[2].get("minProperties").unwrap().as_usize(), Some(1));

    // scaleABCD xlim = 1e-12 succeeds and schema uses exclusiveMinimum: 0.0
    let sc_sch = op_schema_json(Some("scaleABCD"));
    let xlim_oneof = sc_sch
        .get("schema")
        .unwrap()
        .get("properties")
        .unwrap()
        .get("xlim")
        .unwrap()
        .get("oneOf")
        .unwrap()
        .as_arr()
        .unwrap();
    assert_eq!(xlim_oneof[0].get("exclusiveMinimum").unwrap().as_f64(), Some(0.0));
    let sc_1e12 = dispatch_op(
        "scaleABCD",
        &parse_json(r#"{"ABCD":[[1,1,-1],[1,0,0]],"xlim":1e-12,"N_sim":1024}"#).unwrap(),
    );
    assert_eq!(sc_1e12.get("ok").unwrap().as_bool(), Some(true));
    let xm_1e12 = sc_1e12.get("result").unwrap().get("xmax_after").unwrap().as_f64_vec().unwrap()[0];
    assert!(xm_1e12 <= 1e-12 * (1.0 + 1e-5));

    // =========================================================================
    // R3-08: Memory-bounded streaming simulateQSNR at k=19 (524,288-sample FFT, 5 amps)
    // =========================================================================
    let qsnr_k19 = dispatch_op(
        "simulateQSNR",
        &parse_json(
            r#"{"ntf":{"zeros":[1],"poles":[0.5],"k":1},"osr":2,"f0":0,"k":19,"amp":[-30,-25,-20,-15,-10]}"#,
        )
        .unwrap(),
    );
    assert_eq!(qsnr_k19.get("ok").unwrap().as_bool(), Some(true));
    let pk_k19 = qsnr_k19.get("result").unwrap().get("peak_snr").unwrap().as_f64().unwrap();
    assert!(pk_k19.is_finite() && pk_k19 > -5.0, "R3-08 peak_snr={}", pk_k19);

    // =========================================================================
    // R3-09: Qualified monolithic f64 realization envelope + direct-ABCD validation
    // =========================================================================
    // 1. Tight regime (order=8, osr=64, opt=1, H_inf=1.15): < 1e-7 direct-ABCD error
    let r3_09_tight = parse_json(
        r#"{"steps":[
            {"id":"s","op":"synthesizeNTF","args":{"order":8,"osr":64,"opt":1,"H_inf":1.15}},
            {"id":"r","op":"realizeNTF","args":{"ntf":"$s.ntf","form":"CRFB"}}
        ],"return_outputs":["r"]}"#,
    )
    .unwrap();
    let r3_09_tight_out = run_pipeline(&r3_09_tight);
    assert_eq!(r3_09_tight_out.get("ok").unwrap().as_bool(), Some(true));
    assert!(
        r3_09_tight_out.get("outputs").unwrap().get("r").unwrap().get("ntf_max_err").unwrap().as_f64().unwrap()
            < 1e-7
    );

    // 2. Extended monolithic regime (order=12, osr=64, opt=1, H_inf=1.5): <= 1e-4 direct-ABCD error + coeff_spread
    let r3_09_ext = parse_json(
        r#"{"steps":[
            {"id":"s","op":"synthesizeNTF","args":{"order":12,"osr":64,"opt":1,"H_inf":1.5}},
            {"id":"r","op":"realizeNTF","args":{"ntf":"$s.ntf","form":"CRFB"}}
        ],"return_outputs":["r"]}"#,
    )
    .unwrap();
    let r3_09_ext_out = run_pipeline(&r3_09_ext);
    assert_eq!(
        r3_09_ext_out.get("ok").unwrap().as_bool(),
        Some(true),
        "R3-09 order=12 H_inf=1.5 failed: {}",
        r3_09_ext_out.to_string_pretty()
    );
    let r_res = r3_09_ext_out.get("outputs").unwrap().get("r").unwrap();
    assert!(r_res.get("ntf_max_err").unwrap().as_f64().unwrap() <= 1e-4);
    assert!(r_res.get("coeff_spread").unwrap().as_f64().unwrap() > 1e8);

    // 3. Out-of-envelope ill-conditioned combination (order=12, osr=64, opt=1, H_inf=1.1, coeff_spread > 1e14):
    // direct-from-ABCD independent validator catches > 1e-4 breakdown and rejects cleanly without leaking "s"!
    let r3_09_ill = parse_json(
        r#"{"steps":[
            {"id":"s","op":"synthesizeNTF","args":{"order":12,"osr":64,"opt":1,"H_inf":1.1}},
            {"id":"r","op":"realizeNTF","args":{"ntf":"$s.ntf","form":"CRFB"}}
        ],"return_outputs":["r"]}"#,
    )
    .unwrap();
    let r3_09_ill_out = run_pipeline(&r3_09_ill);
    assert_eq!(r3_09_ill_out.get("ok").unwrap().as_bool(), Some(false));
    assert!(r3_09_ill_out.get("outputs").unwrap().get("s").is_none());

    // =========================================================================
    // R3-10: Failed pipeline strictly honors return_outputs filter on every exit path
    // =========================================================================
    let r3_10_pipe = parse_json(
        r#"{"steps":[
            {"id":"s","op":"bquantize","args":{"x":[1],"nsd":2}},
            {"id":"t","op":"db_convert","args":{"x":"$s.values[0][1]"}}
        ],"return_outputs":["t"]}"#,
    )
    .unwrap();
    let r3_10_out = run_pipeline(&r3_10_pipe);
    assert_eq!(r3_10_out.get("ok").unwrap().as_bool(), Some(false));
    assert!(
        r3_10_out.get("outputs").unwrap().get("s").is_none(),
        "R3-10: excluded step 's' leaked into failed pipeline outputs: {}",
        r3_10_out.to_string_compact()
    );
}

#[test]
fn test_astra_round4_r4_01_through_r4_06_regressions() {
    // =========================================================================
    // R4-01: PFF mapABCD -> stuffABCD closure under arbitrary diagonal state scaling
    // =========================================================================
    // 1. Astra's exact order-3 scaled PFF pipeline (`T = diag(1, 2, 1)` on `a=[.1,.2,.3], g=[1.5]`)
    let r4_01_pipe = parse_json(
        r#"{
          "steps": [
            {
              "id": "m",
              "op": "mapABCD",
              "args": {
                "form": "PFF",
                "ABCD": [
                  [1,0,0,1,-1],
                  [0,-0.5,-3,-5,-2],
                  [0,0.5,1,3,0],
                  [0.1,0.25,0.3,4.9,0]
                ]
              }
            },
            {
              "id": "s",
              "op": "stuffABCD",
              "args": {
                "form": "PFF",
                "a": "$m.a",
                "g": "$m.g",
                "b": "$m.b",
                "c": "$m.c"
              }
            }
          ]
        }"#,
    )
    .unwrap();
    let r4_01_out = run_pipeline(&r4_01_pipe);
    assert_eq!(
        r4_01_out.get("ok").unwrap().as_bool(),
        Some(true),
        "R4-01 scaled PFF pipeline failed: {}",
        r4_01_out.to_string_pretty()
    );
    let restuffed = r4_01_out
        .get("outputs")
        .unwrap()
        .get("s")
        .unwrap()
        .get("ABCD")
        .unwrap()
        .as_matrix()
        .unwrap();
    assert_matrix_close(
        &restuffed,
        &[
            vec![1.0, 0.0, 0.0, 1.0, -1.0],
            vec![0.0, -0.5, -3.0, -5.0, -2.0],
            vec![0.0, 0.5, 1.0, 3.0, 0.0],
            vec![0.1, 0.25, 0.3, 4.9, 0.0],
        ],
        1e-13,
        "R4-01 restuffed scaled PFF matrix",
    );

    // 2. General PFF stuff -> non-unit diagonal state scaling -> map -> stuff across orders 3, 4, 5, 6
    let apply_state_scale = |abcd: &Matrix, s: &[f64]| -> Matrix {
        let n_st = s.len();
        let mut out = abcd.clone();
        for r in 0..n_st {
            for col in 0..n_st {
                out[(r, col)] = s[r] * abcd[(r, col)] / s[col];
            }
            for col in n_st..abcd.cols {
                out[(r, col)] = s[r] * abcd[(r, col)];
            }
        }
        for col in 0..n_st {
            out[(n_st, col)] = abcd[(n_st, col)] / s[col];
        }
        out
    };
    let pff_cases: &[(&[f64], &[f64], &[f64], &[f64], &[f64])] = &[
        (
            &[0.1, 0.2, 0.3],
            &[1.5],
            &[1.0, 2.0, 3.0, 4.0],
            &[1.0, 1.0, 1.0],
            &[0.7, 2.3, 0.4],
        ),
        (
            &[0.1, 0.2, 0.3, 0.4],
            &[0.08, 1.6],
            &[1.0, 0.5, 1.2, 0.8, 2.0],
            &[1.0, 1.0, 1.0, 1.0],
            &[0.5, 1.9, 0.3, 2.7],
        ),
        (
            &[0.1, 0.2, 0.3, 0.4, 0.5],
            &[0.1, 1.5],
            &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
            &[1.0, 1.1, 1.2, 1.3, 1.4],
            &[0.4, 2.5, 0.6, 3.1, 0.35],
        ),
        (
            &[0.1, 0.2, 0.3, 0.4, 0.5, 0.6],
            &[0.05, 1.4, 1.7],
            &[1.0, 0.2, 1.0, 0.3, 0.4, 0.5, 1.0],
            &[1.0; 6],
            &[1.5, 0.4, 2.2, 0.5, 3.0, 0.25],
        ),
    ];
    for &(a_p, g_p, b_p, c_p, sc_p) in pff_cases {
        let abcd0 = try_stuff_abcd(a_p, g_p, b_p, c_p, Topology::PFF).unwrap();
        let abcd_s = apply_state_scale(&abcd0, sc_p);
        let mapped = map_abcd(&abcd_s, Topology::PFF).unwrap();
        let abcd_re = try_stuff_abcd(&mapped.a, &mapped.g, &mapped.b, &mapped.c, Topology::PFF).unwrap();
        assert_matrix_close(&abcd_re, &abcd_s.to_rows(), 1e-12, "Scaled PFF exact matrix round-trip");
        let (ntf0, stf0) = try_calculate_tf(&abcd0, 1.0).unwrap();
        let (ntf_re, stf_re) = try_calculate_tf(&abcd_re, 1.0).unwrap();
        assert!(max_tf_diff(&ntf0, &ntf_re, false) < 1e-11);
        assert!(max_tf_diff(&stf0, &stf_re, false) < 1e-11);
    }

    // =========================================================================
    // R4-02: FMA double-double |p|^2 - 1 on strictly stable complex near-unit pole
    // =========================================================================
    let r4_02 = dispatch_op(
        "DocumentNTF",
        &parse_json(
            r#"{"ntf":{"zeros":[0],"poles":[{"re":0.8937730673635247,"im":0.4485194578338784}],"k":1},"quadrature":true}"#,
        )
        .unwrap(),
    );
    assert_eq!(r4_02.get("ok").unwrap().as_bool(), Some(true));
    let r4_02_res = r4_02.get("result").unwrap();
    assert_eq!(r4_02_res.get("h_inf_is_infinite").unwrap().as_bool(), Some(false));
    let hinf_02 = r4_02_res.get("h_inf").unwrap().as_f64().unwrap();
    let expected_02 = 1.6785087763426268e16_f64;
    assert!(
        (hinf_02 - expected_02).abs() / expected_02 < 1e-12,
        "R4-02 h_inf got {:.16e} expected {:.16e}",
        hinf_02,
        expected_02
    );

    // =========================================================================
    // R4-03: Near-Nyquist narrowband order-8 bandpass (f0=0.45, OSR=256) + accuracy_tier
    // =========================================================================
    let r4_03_pipe = parse_json(
        r#"{"steps":[
            {"id":"s","op":"synthesizeNTF","args":{"order":8,"osr":256,"opt":1,"H_inf":1.5,"f0":0.45}},
            {"id":"r","op":"realizeNTF","args":{"ntf":"$s.ntf","form":"CRFB"}}
        ],"return_outputs":["r"]}"#,
    )
    .unwrap();
    let r4_03_out = run_pipeline(&r4_03_pipe);
    assert_eq!(r4_03_out.get("ok").unwrap().as_bool(), Some(true));
    let r4_03_r = r4_03_out.get("outputs").unwrap().get("r").unwrap();
    let err_03 = r4_03_r.get("ntf_max_err").unwrap().as_f64().unwrap();
    let tier_03 = r4_03_r.get("accuracy_tier").unwrap().as_str().unwrap();
    assert!(err_03 <= 1e-4);
    if err_03 <= 1e-7 {
        assert_eq!(tier_03, "tight_1e7");
    } else {
        assert_eq!(tier_03, "standard_1e4");
    }

    // =========================================================================
    // R4-04: Independent component exponents across ZPK root-factor normalization
    // =========================================================================
    let r4_04_pole = dispatch_op(
        "evalTF",
        &parse_json(r#"{"tf":{"zeros":[],"poles":[{"re":-1,"im":5e-324}],"k":1e308},"f":[0]}"#).unwrap(),
    );
    assert_eq!(r4_04_pole.get("ok").unwrap().as_bool(), Some(true));
    let h_04p = r4_04_pole.get("result").unwrap().get("H").unwrap().as_c64_vec().unwrap()[0];
    assert!((h_04p.re - 5e307).abs() / 5e307 < 1e-12);
    let expected_im = 1e308 * (5e-324_f64) / 4.0;
    assert!(
        (h_04p.im - expected_im).abs() / expected_im < 1e-12,
        "R4-04 pole im got {:e} expected {:e}",
        h_04p.im,
        expected_im
    );

    let r4_04_zero = dispatch_op(
        "evalTF",
        &parse_json(r#"{"tf":{"zeros":[{"re":-1e308,"im":1e-308}],"poles":[],"k":1},"f":[0]}"#).unwrap(),
    );
    assert_eq!(r4_04_zero.get("ok").unwrap().as_bool(), Some(true));
    let h_04z = r4_04_zero.get("result").unwrap().get("H").unwrap().as_c64_vec().unwrap()[0];
    assert!((h_04z.re - 1e308).abs() / 1e308 < 1e-12);
    assert!(
        (h_04z.im + 1e-308).abs() / 1e-308 < 1e-12,
        "R4-04 zero im got {:e} expected -1e-308",
        h_04z.im
    );

    // =========================================================================
    // R4-05: Exact ABCD state-count limits in BOTH schema and runtime (reject 34- and 49-state)
    // =========================================================================
    let sim_sch = op_schema_json(Some("simulateDSM"));
    let abcd_sch = sim_sch
        .get("schema")
        .unwrap()
        .get("properties")
        .unwrap()
        .get("ABCD")
        .unwrap();
    assert_eq!(abcd_sch.get("maxItems").unwrap().as_usize(), Some(34)); // max 33 states => 34 rows
    assert_eq!(
        abcd_sch.get("items").unwrap().get("maxItems").unwrap().as_usize(),
        Some(35)
    );

    for &bad_states in &[34usize, 49usize] {
        let abcd_bad = Matrix::zeros(bad_states + 1, bad_states + 2);
        let mut args = std::collections::BTreeMap::new();
        args.insert("ABCD".into(), Json::from_matrix(&abcd_bad));
        args.insert("u".into(), Json::from_f64_vec(&[0.0]));
        let resp = dispatch_op("simulateDSM", &Json::Obj(args));
        assert_eq!(
            resp.get("ok").unwrap().as_bool(),
            Some(false),
            "{}-state ABCD must be rejected by simulateDSM",
            bad_states
        );
    }
    // 33-state ABCD (e.g. 32nd-order CRFFD) is accepted!
    let mut abcd_33 = Matrix::zeros(34, 35);
    abcd_33[(33, 32)] = 1.0;
    let mut args33 = std::collections::BTreeMap::new();
    args33.insert("ABCD".into(), Json::from_matrix(&abcd_33));
    args33.insert("u".into(), Json::from_f64_vec(&[0.0]));
    assert_eq!(dispatch_op("simulateDSM", &Json::Obj(args33)).get("ok").unwrap().as_bool(), Some(true));

    // =========================================================================
    // R4-06: Pipeline-retained memory accounting into simulateQSNR
    // =========================================================================
    let r4_06_pipe = parse_json(
        r#"{
          "steps":[
            {"id":"h","op":"ds_hann","args":{"n":1000000}},
            {
              "id":"q",
              "op":"simulateQSNR",
              "args":{
                "ntf":{"zeros":[1],"poles":[0.5],"k":1},
                "osr":2,
                "f0":0,
                "k":19,
                "amp":[-30,-25,-20,-15,-10]
              }
            }
          ],
          "return_outputs":["h","q"]
        }"#,
    )
    .unwrap();
    let r4_06_out = run_pipeline(&r4_06_pipe);
    assert_eq!(r4_06_out.get("ok").unwrap().as_bool(), Some(true));
}

#[test]
fn test_astra_round5_r5_01_through_r5_03_regressions() {
    use sigma_delta_toolbox::agent::{dispatch_op, run_pipeline};
    use sigma_delta_toolbox::json::parse_json;

    // =========================================================================
    // R5-01: Small nonzero poles & rotated near-unit complex poles in `h_inf`
    // =========================================================================
    // 1. Astra reproduction #1: H(z) = z / (z - 1e-10) -> peak at z = 1 is 1 / (1 - 1e-10) ≈ 1.0000000001
    let doc_small = dispatch_op(
        "DocumentNTF",
        &parse_json(r#"{"ntf":{"zeros":[0],"poles":[1e-10],"k":1}}"#).unwrap(),
    );
    assert_eq!(doc_small.get("ok").unwrap().as_bool(), Some(true), "{:?}", doc_small);
    let res_small = doc_small.get("result").unwrap();
    assert_eq!(res_small.get("h_inf_is_infinite").unwrap().as_bool(), Some(false));
    let ntf_small = Zpk::discrete(vec![C64::ZERO], vec![C64::from_real(1e-10)], 1.0);
    assert!(
        (ntf_small.h_inf(false) - 1.0 / (1.0 - 1e-10)).abs() < 1e-15,
        "small-pole h_inf mismatch: {}",
        ntf_small.h_inf(false)
    );
    // Additional tiny real & complex poles across sub-1e-10..1e-150 scales + huge finite zero/pole
    for &rp in &[1e-6_f64, -1e-10, 1e-20, 1e-150] {
        let tf_t = Zpk::discrete(vec![C64::ZERO], vec![C64::new(rp, rp * 0.5)], 1.0);
        let h_t = tf_t.h_inf(true);
        let r_true = rp.hypot(rp * 0.5);
        assert!(
            h_t.is_finite() && (h_t - 1.0 / (1.0 - r_true)).abs() <= 1e-13,
            "tiny pole {} failed: {}",
            rp,
            h_t
        );
    }
    let tf_huge = Zpk::discrete(
        vec![C64::new(1.5e308, 1.5e308)],
        vec![C64::new(1.5e308, -1.5e308)],
        1.0,
    );
    assert!((tf_huge.h_inf(true) - 1.0).abs() < 1e-12);

    // 2. Astra reproduction #2: rotated near-unit complex pole 0.9885605855918884 + j*0.1508242971613738
    // 80-digit reference: 1 / (1 - |p|) = 7609958756653121.65 (must NOT overshoot by +14.83% to 8.738e15!)
    let p_rot = C64::new(0.9885605855918884, 0.1508242971613738);
    let tf_rot = Zpk::discrete(vec![C64::ZERO], vec![p_rot], 1.0);
    let h_rot = tf_rot.h_inf(true);
    let ref_rot = 7609958756653121.65_f64;
    let rel_err_rot = (h_rot - ref_rot).abs() / ref_rot;
    assert!(
        rel_err_rot < 1e-12,
        "rotated near-unit pole h_inf {} vs ref {} (rel_err={:.3e})",
        h_rot,
        ref_rot,
        rel_err_rot
    );
    let doc_rot = dispatch_op(
        "DocumentNTF",
        &parse_json(
            r#"{"ntf":{"zeros":[0],"poles":[{"re":0.9885605855918884,"im":0.1508242971613738}],"k":1},"quadrature":true}"#,
        )
        .unwrap(),
    );
    assert_eq!(doc_rot.get("ok").unwrap().as_bool(), Some(true), "{:?}", doc_rot);

    // 3. Sweep 24 rotated near-unit poles around the full circle at radius `1 - 1.5*EPS`
    let r_near = 1.0 - 2.0 * f64::EPSILON;
    for k_ang in 1..24 {
        let th = 2.0 * PI * (k_ang as f64) / 24.0 + 0.031_7;
        let pk = C64::new(r_near * th.cos(), r_near * th.sin());
        // Exact ~106-bit radial gap `|1 - |pk|| = |pk.re^2 + pk.im^2 - 1| / (1 + |pk|)`
        let x2_hi = pk.re * pk.re;
        let x2_lo = pk.re.mul_add(pk.re, -x2_hi);
        let y2_hi = pk.im * pk.im;
        let y2_lo = pk.im.mul_add(pk.im, -y2_hi);
        let s1 = x2_hi + y2_hi;
        let v1 = s1 - x2_hi;
        let e1 = (x2_hi - (s1 - v1)) + (y2_hi - v1);
        let s2 = s1 - 1.0;
        let v2 = s2 - s1;
        let e2 = (s1 - (s2 - v2)) + (-1.0 - v2);
        let delta2 = s2 + (e1 + e2 + x2_lo + y2_lo);
        if delta2 != 0.0 {
            let expected = (1.0 + pk.abs()) / delta2.abs();
            let got = Zpk::discrete(vec![C64::ZERO], vec![pk], 1.0).h_inf(true);
            let rel = (got - expected).abs() / expected;
            assert!(
                rel < 1e-11,
                "angle idx {}: got={} expected={} rel={:.3e}",
                k_ang,
                got,
                expected,
                rel
            );
        }
    }

    // =========================================================================
    // R5-02: Truthful CIFB/CIFF accuracy tiers & effective_ntf_max_err reporting
    // =========================================================================
    for form_name in ["CIFB", "CIFF"] {
        let pipe_ci = parse_json(&format!(
            r#"{{
              "steps": [
                {{"id":"n","op":"synthesizeNTF","args":{{"order":2,"osr":8,"H_inf":1.5,"opt":1}}}},
                {{"id":"r","op":"realizeNTF","args":{{"ntf":"$n.ntf","form":"{}"}}}}
              ],
              "return_outputs": ["r"]
            }}"#,
            form_name
        ))
        .unwrap();
        let out_ci = run_pipeline(&pipe_ci);
        assert_eq!(out_ci.get("ok").unwrap().as_bool(), Some(true), "{:?}", out_ci);
        let r_obj = out_ci.get("outputs").unwrap().get("r").unwrap();
        assert_eq!(r_obj.get("zeros_shifted").unwrap().as_bool(), Some(true));
        let req_err = r_obj.get("ntf_max_err").unwrap().as_f64().unwrap();
        let eff_err = r_obj.get("effective_ntf_max_err").unwrap().as_f64().unwrap();
        assert!(req_err > 1e-2, "{} expected shifted deviation > 1e-2, got {}", form_name, req_err);
        assert_eq!(
            r_obj.get("accuracy_tier").unwrap().as_str(),
            Some("topology_shifted"),
            "{} must NOT claim standard_1e4 when ntf_max_err={}",
            form_name,
            req_err
        );
        assert!(eff_err <= 1e-7, "{} effective_ntf_max_err={}", form_name, eff_err);
        assert_eq!(
            r_obj.get("effective_accuracy_tier").unwrap().as_str(),
            Some("tight_1e7")
        );

        // When opt=0 (zeros at z=1, no shift!), CIFB/CIFF must report zeros_shifted=false and tight_1e7!
        let pipe_ci_unshifted = parse_json(&format!(
            r#"{{
              "steps": [
                {{"id":"n","op":"synthesizeNTF","args":{{"order":2,"osr":8,"H_inf":1.5,"opt":0}}}},
                {{"id":"r","op":"realizeNTF","args":{{"ntf":"$n.ntf","form":"{}"}}}}
              ],
              "return_outputs": ["r"]
            }}"#,
            form_name
        ))
        .unwrap();
        let out_un = run_pipeline(&pipe_ci_unshifted);
        assert_eq!(out_un.get("ok").unwrap().as_bool(), Some(true));
        let r_un = out_un.get("outputs").unwrap().get("r").unwrap();
        assert_eq!(r_un.get("zeros_shifted").unwrap().as_bool(), Some(false));
        assert_eq!(r_un.get("accuracy_tier").unwrap().as_str(), Some("tight_1e7"));
    }

    // =========================================================================
    // R5-03: Strict 128 MiB sweep + pipeline workspace budget enforcement &
    //        zero-allocation streaming real-ABCD `simulateSNR` parity
    // =========================================================================
    // 1. Astra reproduction #1: 4 x ds_hann(1_000_000) + simulateQSNR(k=19) MUST reject (`ok: false`)
    //    when 0 workers fit in the 128 MiB workspace budget!
    let r5_03_exceed_pipe = parse_json(
        r#"{
          "steps": [
            {"id":"h1","op":"ds_hann","args":{"n":1000000}},
            {"id":"h2","op":"ds_hann","args":{"n":1000000}},
            {"id":"h3","op":"ds_hann","args":{"n":1000000}},
            {"id":"h4","op":"ds_hann","args":{"n":1000000}},
            {
              "id":"q",
              "op":"simulateQSNR",
              "args":{
                "ntf":{"zeros":[1],"poles":[0.5],"k":1},
                "osr":2,"f0":0,"k":19,
                "amp":[-30,-25,-20,-15,-10]
              }
            }
          ],
          "return_outputs":["h1","h2","h3","h4","q"]
        }"#,
    )
    .unwrap();
    let r5_03_exceed_out = run_pipeline(&r5_03_exceed_pipe);
    assert_eq!(
        r5_03_exceed_out.get("ok").unwrap().as_bool(),
        Some(false),
        "expected workspace budget rejection when 0 workers fit!"
    );

    // Direct library enforcement check for both `try_simulate_qsnr_with_mem_hint` and `try_simulate_snr_with_mem_hint`
    let q_ntf1 = Zpk::discrete(vec![C64::ONE], vec![C64::from_real(0.5)], 1.0);
    let err_q = sigma_delta_toolbox::simulation::try_simulate_qsnr_with_mem_hint(
        &QModulatorSpec::Ntf(q_ntf1.clone()),
        2.0,
        Some(&[-20.0, -10.0]),
        0.0,
        2,
        None,
        19,
        100 * 1024 * 1024,
    )
    .unwrap_err();
    assert!(err_q.contains("128.00 MiB"), "unexpected error: {}", err_q);

    let abcd_1st = Matrix::from_rows(&[vec![1.0, 1.0, -1.0], vec![1.0, 0.0, 0.0]]);
    let err_s = sigma_delta_toolbox::simulation::try_simulate_snr_with_mem_hint(
        &ModulatorSpec::Abcd(abcd_1st.clone()),
        2.0,
        Some(&[-20.0, -10.0]),
        0.0,
        2,
        None,
        19,
        100 * 1024 * 1024,
    )
    .unwrap_err();
    assert!(err_s.contains("128.00 MiB"), "unexpected error: {}", err_s);

    // Also verify excessive retained pipeline store (> 128 MiB across steps alone) rejects cleanly
    let pipe_5h = parse_json(
        r#"{
          "steps": [
            {"id":"h1","op":"ds_hann","args":{"n":1000000}},
            {"id":"h2","op":"ds_hann","args":{"n":1000000}},
            {"id":"h3","op":"ds_hann","args":{"n":1000000}},
            {"id":"h4","op":"ds_hann","args":{"n":1000000}},
            {"id":"h5","op":"ds_hann","args":{"n":1000000}}
          ],
          "return_outputs":["h1","h2","h3","h4","h5"]
        }"#,
    )
    .unwrap();
    assert_eq!(run_pipeline(&pipe_5h).get("ok").unwrap().as_bool(), Some(false));

    // 2. Verify streaming real-ABCD `simulateSNR` matches explicit `simulateDSM` + `ds_hann` + FFT
    //    and handles Astra's k=20 ABCD case cleanly without temporary `sim.v`/`sim.y` arrays!
    let snr_abcd_k14 = sigma_delta_toolbox::simulation::try_simulate_snr(
        &ModulatorSpec::Abcd(abcd_1st.clone()),
        32.0,
        Some(&[-20.0, -10.0, -6.0]),
        0.0,
        2,
        None,
        14,
    )
    .unwrap();
    let n_fft = 1usize << 14;
    let u_ref: Vec<f64> = (0..(n_fft + 100))
        .map(|t| undbv(-10.0) * (2.0 * PI * snr_abcd_k14.test_freq * (t as f64)).sin())
        .collect();
    let sim_ref = try_simulate_dsm_abcd_opts(&u_ref, &abcd_1st, 2, None, false).unwrap();
    let win_ref = sigma_delta_toolbox::utils::ds_hann(n_fft);
    let mut spec_ref: Vec<C64> = (0..n_fft)
        .map(|i| C64::from_real(sim_ref.v[100 + i] * win_ref[i]))
        .collect();
    sigma_delta_toolbox::math::fft::Radix2Plan::new(n_fft).fft_inplace(&mut spec_ref, false);
    let f2_bin = ((0.5 / 32.0 * (n_fft as f64)).round() as usize).min(n_fft / 2 - 1);
    let test_bin = (snr_abcd_k14.test_freq * (n_fft as f64)).round() as usize;
    let snr_ref = sigma_delta_toolbox::utils::calculate_snr(&spec_ref[1..=f2_bin], test_bin - 1, 1);
    assert!(
        (snr_abcd_k14.snr[1] - snr_ref).abs() < 1e-5,
        "streaming ABCD SNR {} vs reference {}",
        snr_abcd_k14.snr[1],
        snr_ref
    );

    let r5_03_abcd_k20 = dispatch_op(
        "simulateSNR",
        &parse_json(
            r#"{"ABCD":[[1,1,-1],[1,0,0]],"osr":2,"f0":0,"k":20,"amp":[-30,-25,-20,-15,-10]}"#,
        )
        .unwrap(),
    );
    assert_eq!(r5_03_abcd_k20.get("ok").unwrap().as_bool(), Some(true), "{:?}", r5_03_abcd_k20);

    // =========================================================================
    // P3: PFF 16-ULP rounding slack around [-1, 1] (`1 - 0.5*g*c`)
    // =========================================================================
    // `g*c = 4.0 + 16*EPS` -> `arg = -1.0 - 8*EPS` (accepted within 16-ULP slack),
    // whereas `g*c = 4.0 + 1e-9` -> `arg = -1.0 - 5e-10` (rejected outside 16-ULP slack!)
    let ok_pff_ulp = sigma_delta_toolbox::realization::try_stuff_abcd(
        &[0.1, 0.2, 0.3, 0.4],
        &[0.0, 4.0 + 16.0 * f64::EPSILON],
        &[1.0, 0.0, 0.0, 0.0, 1.0],
        &[1.0, 1.0, 1.0, 1.0],
        Topology::PFF,
    );
    assert!(ok_pff_ulp.is_ok(), "16-ULP boundary slack should succeed: {:?}", ok_pff_ulp);
    let err_pff_oob = sigma_delta_toolbox::realization::try_stuff_abcd(
        &[0.1, 0.2, 0.3, 0.4],
        &[0.0, 4.0 + 1e-9],
        &[1.0, 0.0, 0.0, 0.0, 1.0],
        &[1.0, 1.0, 1.0, 1.0],
        Topology::PFF,
    );
    assert!(err_pff_oob.is_err(), "5e-10 overshoot outside [-1,1] must reject!");
}

#[test]
fn test_astra_round6_r6_01_and_r6_02_regressions() {
    use sigma_delta_toolbox::agent::{dispatch_op, run_pipeline};
    use sigma_delta_toolbox::json::parse_json;

    // =========================================================================
    // R6-01: Near-cancelling pole/zero local angular coordinate peak search
    // =========================================================================
    // 1. Astra 1st-order quadrature counterexample:
    //    a = (0.6000000000000001, 0.8), b = (0.6, 0.7999999999999999)
    //    Exact 100-digit analytic norm: sqrt(2) = 1.4142135623730950488...
    let a0 = C64::new(0.6000000000000001, 0.8);
    let b0 = C64::new(0.6, 0.7999999999999999);
    let tf_1st = Zpk::discrete(vec![a0], vec![b0], 1.0);
    let got_1st = tf_1st.h_inf(true);
    let ref_sqrt2 = std::f64::consts::SQRT_2;
    let rel_1st = (got_1st - ref_sqrt2).abs() / ref_sqrt2;
    assert!(
        rel_1st < 1e-13,
        "R6-01 1st-order near-cancelling h_inf={} vs sqrt(2)={} (rel={:.3e})",
        got_1st,
        ref_sqrt2,
        rel_1st
    );
    let doc_q = dispatch_op(
        "DocumentNTF",
        &parse_json(
            r#"{"ntf":{"zeros":[{"re":0.6000000000000001,"im":0.8}],"poles":[{"re":0.6,"im":0.7999999999999999}],"k":1},"quadrature":true}"#,
        )
        .unwrap(),
    );
    assert_eq!(doc_q.get("ok").unwrap().as_bool(), Some(true), "{:?}", doc_q);
    let h_inf_q = doc_q
        .get("result")
        .unwrap()
        .get("h_inf")
        .unwrap()
        .as_f64()
        .unwrap();
    assert!((h_inf_q - ref_sqrt2).abs() < 1e-13);

    // 2. Real 2nd-order conjugate-pair counterpart (quadrature: false)
    let tf_2nd_real = Zpk::discrete(vec![a0, a0.conj()], vec![b0, b0.conj()], 1.0);
    let got_2nd = tf_2nd_real.h_inf(false);
    let rel_2nd = (got_2nd - ref_sqrt2).abs() / ref_sqrt2;
    assert!(
        rel_2nd < 1e-13,
        "R6-01 real 2nd-order conjugate-pair h_inf={} vs sqrt(2)={} (rel={:.3e})",
        got_2nd,
        ref_sqrt2,
        rel_2nd
    );

    // 3. Family of analytic 1st-order `(z - a) / (z - b)` fixtures (`||H||_inf = (|1 - a*conj(b)| + |a - b|) / (1 - |b|^2)`)
    //    and real conjugate-pair counterparts across gaps from `1e-4` down to `1e-16`!
    let dd_one_minus_norm2 = |p: C64| -> f64 {
        let x2_hi = p.re * p.re;
        let x2_lo = p.re.mul_add(p.re, -x2_hi);
        let y2_hi = p.im * p.im;
        let y2_lo = p.im.mul_add(p.im, -y2_hi);
        let s1 = x2_hi + y2_hi;
        let v1 = s1 - x2_hi;
        let e1 = (x2_hi - (s1 - v1)) + (y2_hi - v1);
        let s2 = 1.0 - s1;
        let v2 = s2 - 1.0;
        let e2 = (1.0 - (s2 - v2)) + (-s1 - v2);
        s2 + (e2 - e1 - x2_lo - y2_lo)
    };
    let dd_one_minus_ab_conj = |a: C64, b: C64| -> C64 {
        // 1 - (a_x + j a_y)(b_x - j b_y) = (1 - a_x*b_x - a_y*b_y) + j*(a_x*b_y - a_y*b_x)
        let p1 = a.re * b.re;
        let e1 = a.re.mul_add(b.re, -p1);
        let p2 = a.im * b.im;
        let e2 = a.im.mul_add(b.im, -p2);
        let s1 = p1 + p2;
        let v1 = s1 - p1;
        let es1 = (p1 - (s1 - v1)) + (p2 - v1);
        let s2 = 1.0 - s1;
        let v2 = s2 - 1.0;
        let es2 = (1.0 - (s2 - v2)) + (-s1 - v2);
        let re = s2 + (es2 - es1 - e1 - e2);

        let q1 = a.re * b.im;
        let eq1 = a.re.mul_add(b.im, -q1);
        let q2 = a.im * b.re;
        let eq2 = a.im.mul_add(b.re, -q2);
        let im = (q1 - q2) + (eq1 - eq2);
        C64::new(re, im)
    };

    for &gap in &[1e-4_f64, 1e-8, 1e-12, 1e-15, 2.0 * f64::EPSILON] {
        for &(th, tang_mult, rad_mult) in &[
            (0.23_f64, 0.7_f64, 1.3_f64),
            (0.927_295_218, -1.1, 0.4),
            (1.91, 2.5, -0.5),
            (2.87, -0.35, 1.8),
        ] {
            let (st, ct) = th.sin_cos();
            let b = C64::new((1.0 - gap) * ct, (1.0 - gap) * st);
            let denom = dd_one_minus_norm2(b);
            if denom <= 0.0 {
                continue;
            }
            let a = C64::new(
                (1.0 - rad_mult * gap) * ct - (tang_mult * gap) * st,
                (1.0 - rad_mult * gap) * st + (tang_mult * gap) * ct,
            );
            let num = dd_one_minus_ab_conj(a, b).abs() + (a - b).abs();
            let exact_1st = num / denom;
            let got = Zpk::discrete(vec![a], vec![b], 1.0).h_inf(true);
            let rel = (got - exact_1st).abs() / exact_1st;
            assert!(
                rel < 1e-10,
                "1st-order analytic fixture failed (gap={:.1e}, th={}): got={} exact={} rel={:.3e}",
                gap,
                th,
                got,
                exact_1st,
                rel
            );

            // Real conjugate-pair counterpart (well-separated from real axis so conjugate factor ratio ≈ 1)
            if th > 0.2 && th < PI - 0.2 {
                let got_real = Zpk::discrete(vec![a, a.conj()], vec![b, b.conj()], 1.0).h_inf(false);
                // Conjugate factor ratio at `e^{j th}` is `|e^{j th} - conj(a)| / |e^{j th} - conj(b)|`
                let uz = C64::new(ct, st);
                let conj_ratio = (uz - a.conj()).abs() / (uz - b.conj()).abs();
                let approx_2nd = exact_1st * conj_ratio;
                let rel2 = (got_real - approx_2nd).abs() / approx_2nd;
                assert!(
                    rel2 < 1e-5,
                    "2nd-order real near-cancelling fixture failed (gap={:.1e}, th={}): got={} approx={} rel={:.3e}",
                    gap,
                    th,
                    got_real,
                    approx_2nd,
                    rel2
                );
            }
        }
    }

    // =========================================================================
    // R6-02: Explicit structural `zeros_shifted` tracking across OSR 128..256
    // =========================================================================
    for form_name in ["CIFB", "CIFF"] {
        for &osr_val in &[128.0_f64, 129.0, 160.0, 192.0, 224.0, 256.0] {
            let pipe = parse_json(&format!(
                r#"{{
                  "steps": [
                    {{"id":"n","op":"synthesizeNTF","args":{{"order":2,"osr":{},"H_inf":1.5,"opt":1}}}},
                    {{"id":"r","op":"realizeNTF","args":{{"ntf":"$n.ntf","form":"{}"}}}}
                  ],
                  "return_outputs": ["r"]
                }}"#,
                osr_val, form_name
            ))
            .unwrap();
            let out = run_pipeline(&pipe);
            assert_eq!(
                out.get("ok").unwrap().as_bool(),
                Some(true),
                "{} at OSR={} unexpectedly failed: {:?}",
                form_name,
                osr_val,
                out
            );
            let r_obj = out.get("outputs").unwrap().get("r").unwrap();
            assert_eq!(
                r_obj.get("zeros_shifted").unwrap().as_bool(),
                Some(true),
                "{} at OSR={} must report zeros_shifted=true",
                form_name,
                osr_val
            );
            let req_err = r_obj.get("ntf_max_err").unwrap().as_f64().unwrap();
            let eff_err = r_obj.get("effective_ntf_max_err").unwrap().as_f64().unwrap();
            let tier = r_obj.get("accuracy_tier").unwrap().as_str().unwrap();
            let eff_tier = r_obj.get("effective_accuracy_tier").unwrap().as_str().unwrap();
            assert!(eff_err <= 1e-7, "{} OSR={} eff_err={}", form_name, osr_val, eff_err);
            assert_eq!(eff_tier, "tight_1e7");
            if req_err > 1e-4 {
                assert_eq!(tier, "topology_shifted");
            } else if req_err > 1e-7 {
                assert_eq!(tier, "standard_1e4");
            } else {
                assert_eq!(tier, "tight_1e7");
            }
        }

        // Already-shifted `Re(z) = 1.0` input to CIFB/CIFF must report `zeros_shifted == false`!
        let already_shifted = Zpk::discrete(
            vec![C64::new(1.0, 0.05), C64::new(1.0, -0.05)],
            vec![C64::new(0.8, 0.2), C64::new(0.8, -0.2)],
            1.0,
        );
        let c_unshifted = realize_ntf(&already_shifted, Topology::from_str(form_name).unwrap(), None).unwrap();
        assert!(!c_unshifted.zeros_shifted);
        assert_eq!(c_unshifted.accuracy_tier, Some("tight_1e7"));
    }
}

#[test]
fn test_astra_round7_r7_01_and_r7_02_regressions() {
    use sigma_delta_toolbox::agent::dispatch_op;
    use sigma_delta_toolbox::json::parse_json;

    // =========================================================================
    // R7-01: Extreme small / subnormal & extreme large finite poles/zeros in `h_inf`
    //        (both sides of `sqrt(f64::MIN_POSITIVE)` ~ 1.5e-154 and `sqrt(f64::MAX)` ~ 1.34e154)
    // =========================================================================
    for &(pole_val, expected_h, rel_tol) in &[
        (1e-150_f64, 1.0_f64, 1e-15_f64),
        (1e-155, 1.0, 1e-15),
        (1e-160, 1.0, 1e-15),
        (1e-200, 1.0, 1e-15),
        (1e-310, 1.0, 1e-15),
        (5e-324, 1.0, 1e-15),
        (1e150, 1e-150, 1e-14),
        (1e155, 1e-155, 1e-14),
        (1e250, 1e-250, 1e-14),
        (1.5e308, 1.0 / 1.5e308, 1e-14),
    ] {
        let tf = Zpk::discrete(vec![C64::ZERO], vec![C64::from_real(pole_val)], 1.0);
        let h = tf.h_inf(false);
        assert!(h.is_finite(), "pole {} overflowed: {}", pole_val, h);
        let rel = (h - expected_h).abs() / expected_h;
        assert!(
            rel <= rel_tol,
            "pole {}: got={} expected={} rel={:.3e}",
            pole_val,
            h,
            expected_h,
            rel
        );
        // Also verify DocumentNTF CLI path succeeds with `ok: true`!
        let doc = dispatch_op(
            "DocumentNTF",
            &parse_json(&format!(
                r#"{{"ntf":{{"zeros":[0],"poles":[{:e}],"k":1}}}}"#,
                pole_val
            ))
            .unwrap(),
        );
        assert_eq!(
            doc.get("ok").unwrap().as_bool(),
            Some(true),
            "DocumentNTF failed for pole {:e}: {:?}",
            pole_val,
            doc
        );
    }

    // Also test a near-unit pole paired with extreme-scale auxiliary zeros/poles (`1e-310` and `1.5e308`)
    let tf_mixed = Zpk::discrete(
        vec![C64::new(5e-324, 5e-324), C64::new(1.5e308, 1.5e308)],
        vec![
            C64::new(0.6, 0.7999999999999999),
            C64::new(1.5e308, -1.5e308),
        ],
        1.0,
    );
    assert!(tf_mixed.h_inf(true).is_finite());

    // =========================================================================
    // R7-02: Strict half-band `f in [0, 0.5]` (`theta in [0, pi]`) domain boundaries
    //        approaching both DC (`+1`) and Nyquist (`-1`) from outside and inside `[0, pi]`
    // =========================================================================
    // 1. Astra counterexample: lower-half-plane pole `0.9999999999999999 - j*1e-15` (OUTSIDE `[0, 0.5]`)
    //    Half-band (`quadrature: false`) supremum MUST occur at DC `z = +1`: `1 / |1 - p| ≈ 993893418617262.72`
    let p_dc_out = C64::new(0.9999999999999999, -1e-15);
    let doc_dc_out = dispatch_op(
        "DocumentNTF",
        &parse_json(
            r#"{"ntf":{"zeros":[0],"poles":[{"re":0.9999999999999999,"im":-1e-15}],"k":1},"quadrature":false}"#,
        )
        .unwrap(),
    );
    assert_eq!(doc_dc_out.get("ok").unwrap().as_bool(), Some(true), "{:?}", doc_dc_out);
    let got_dc_out = doc_dc_out
        .get("result")
        .unwrap()
        .get("h_inf")
        .unwrap()
        .as_f64()
        .unwrap();
    let ref_dc_out = 993893418617262.72_f64;
    let rel_dc_out = (got_dc_out - ref_dc_out).abs() / ref_dc_out;
    assert!(
        rel_dc_out < 1e-12,
        "out-of-band DC pole half-band h_inf={} vs ref={} (rel={:.3e})",
        got_dc_out,
        ref_dc_out,
        rel_dc_out
    );
    // Whereas full-circle (`quadrature: true`) MUST capture the lower-half-plane resonance `~9.007e15`!
    let got_dc_full = Zpk::discrete(vec![C64::ZERO], vec![p_dc_out], 1.0).h_inf(true);
    assert!(
        got_dc_full > 8.5e15,
        "quadrature:true must capture full-circle peak, got {}",
        got_dc_full
    );

    // 2. Approaching DC from INSIDE `[0, 0.5]` (`+j*1e-15`): half-band MUST capture in-band resonance `~9.007e15`!
    let p_dc_in = C64::new(0.9999999999999999, 1e-15);
    let got_dc_in = Zpk::discrete(vec![C64::ZERO], vec![p_dc_in], 1.0).h_inf(false);
    assert!(
        (got_dc_in - got_dc_full).abs() / got_dc_full < 1e-13,
        "in-band DC pole half-band h_inf={} vs full={}",
        got_dc_in,
        got_dc_full
    );

    // 3. Approaching Nyquist (`z = -1`, `theta = pi`) from OUTSIDE (`-j*1e-15`) and INSIDE (`+j*1e-15`) `[0, 0.5]`
    let p_nyq_out = C64::new(-0.9999999999999999, -1e-15);
    let got_nyq_out = Zpk::discrete(vec![C64::ZERO], vec![p_nyq_out], 1.0).h_inf(false);
    assert!(
        (got_nyq_out - ref_dc_out).abs() / ref_dc_out < 1e-12,
        "out-of-band Nyquist pole half-band h_inf={} vs ref={}",
        got_nyq_out,
        ref_dc_out
    );
    let p_nyq_in = C64::new(-0.9999999999999999, 1e-15);
    let got_nyq_in = Zpk::discrete(vec![C64::ZERO], vec![p_nyq_in], 1.0).h_inf(false);
    assert!(
        (got_nyq_in - got_dc_full).abs() / got_dc_full < 1e-13,
        "in-band Nyquist pole half-band h_inf={} vs full={}",
        got_nyq_in,
        got_dc_full
    );

    // 4. Lower-half-plane exact unit-circle pole `(0, -1)` must be finite (`1/sqrt(2)`..`1.0`) on half-band `[0, 0.5]`
    //    and infinite on full-circle `quadrature: true`!
    let tf_neg_j = Zpk::discrete(vec![C64::ZERO], vec![C64::new(0.0, -1.0)], 1.0);
    assert!((tf_neg_j.h_inf(false) - 1.0 / std::f64::consts::SQRT_2).abs() < 1e-14);
    assert!(!tf_neg_j.h_inf(true).is_finite());
}

#[test]
fn test_astra_round8_r8_01_complex_gain_magnitude_regressions() {
    use sigma_delta_toolbox::agent::dispatch_op;
    use sigma_delta_toolbox::json::parse_json;

    // 1. Subnormal complex gain `k = (5e-324, 5e-324)` amplified by near-unit pole `0.9999999999999999`:
    //    `|k| / (1 - p) = sqrt(2) * 2^-1074 / 2^-53 = sqrt(2) * 2^-1021 = 6.293459255965435e-308`
    //    (must NOT prematurely round `|k|` in `f64` to `5e-324`, which gave `4.450147717014403e-308`!)
    let k_sub = C64::new(5e-324, 5e-324);
    let tf_sub = Zpk::discrete_complex(vec![C64::ZERO], vec![C64::from_real(0.9999999999999999)], k_sub);
    let expected_sub = 6.293459255965435e-308_f64;
    for quad in [false, true] {
        let h_sub = tf_sub.h_inf(quad);
        let rel = (h_sub - expected_sub).abs() / expected_sub;
        assert!(
            rel < 1e-14,
            "R8-01 subnormal complex gain (quad={}): got={:e} expected={:e} rel={:.3e}",
            quad,
            h_sub,
            expected_sub,
            rel
        );
        let doc = dispatch_op(
            "DocumentNTF",
            &parse_json(&format!(
                r#"{{"ntf":{{"zeros":[0],"poles":[0.9999999999999999],"k":{{"re":5e-324,"im":5e-324}}}},"quadrature":{}}}"#,
                quad
            ))
            .unwrap(),
        );
        assert_eq!(doc.get("ok").unwrap().as_bool(), Some(true), "{:?}", doc);
        let cli_h = doc.get("result").unwrap().get("h_inf").unwrap().as_f64().unwrap();
        assert!(((cli_h - expected_sub).abs() / expected_sub) < 1e-14);
    }

    // 2. Large complex gain `k = (1.5e308, 1.5e308)` (`|k| > f64::MAX`) balanced by pole `(1.5e308, 1.5e308)`:
    //    `|H(e^{j theta})| = |k| / |e^{j theta} - p| -> 1.0` in binary64 (must NOT fail with NUMERICAL_OVERFLOW!)
    let k_big = C64::new(1.5e308, 1.5e308);
    let tf_big = Zpk::discrete_complex(vec![C64::ZERO], vec![k_big], k_big);
    for quad in [false, true] {
        let h_big = tf_big.h_inf(quad);
        assert!(
            (h_big - 1.0).abs() < 1e-14,
            "R8-01 large complex gain (quad={}): got={} expected=1.0",
            quad,
            h_big
        );
        let doc = dispatch_op(
            "DocumentNTF",
            &parse_json(&format!(
                r#"{{"ntf":{{"zeros":[0],"poles":[{{"re":1.5e308,"im":1.5e308}}],"k":{{"re":1.5e308,"im":1.5e308}}}},"quadrature":{}}}"#,
                quad
            ))
            .unwrap(),
        );
        assert_eq!(doc.get("ok").unwrap().as_bool(), Some(true), "{:?}", doc);
        let cli_h = doc.get("result").unwrap().get("h_inf").unwrap().as_f64().unwrap();
        assert!((cli_h - 1.0).abs() < 1e-14);
        let svg_str = doc.get("result").unwrap().get("svg").unwrap().as_str().unwrap();
        assert!(!svg_str.contains("NaN"), "SVG contained NaN: {}", &svg_str[..300.min(svg_str.len())]);
    }
}

#[test]
fn test_astra_round9_r9_01_rms_gain_extended_scale_regressions() {
    use sigma_delta_toolbox::agent::dispatch_op;
    use sigma_delta_toolbox::json::parse_json;

    // 1. Astra R9-01 reproduction #1: H(z) = 1e308 * (1 - z^-1), f in [0, 0.5], n = 100
    //    Sampled peak at f = 0.5 is 2e308 > f64::MAX, yet exact RMS is sqrt(2) * 1e308 = 1.4142135623730951e308!
    let tf1 = Zpk::discrete(vec![C64::ONE], vec![C64::ZERO], 1e308);
    let g1 = rms_gain(&tf1, 0.0, 0.5, 100);
    let expected1 = std::f64::consts::SQRT_2 * 1e308;
    assert!(
        g1.is_finite() && ((g1 - expected1).abs() / expected1) < 1e-14,
        "R9-01 fixture 1 library rms_gain={} vs expected={}",
        g1,
        expected1
    );
    let cli1 = dispatch_op(
        "rmsGain",
        &parse_json(r#"{"tf":{"zeros":[1],"poles":[0],"k":1e308},"f1":0,"f2":0.5,"n":100}"#)
            .unwrap(),
    );
    assert_eq!(cli1.get("ok").unwrap().as_bool(), Some(true), "{:?}", cli1);
    let cli_g1 = cli1
        .get("result")
        .unwrap()
        .get("rms_gain")
        .unwrap()
        .as_f64()
        .unwrap();
    assert!(((cli_g1 - expected1).abs() / expected1) < 1e-14);

    // 2. Astra R9-01 reproduction #2: H(z) = (8e307 + j*8e307) * (1 + z^-1), f in [0, 0.5], n = 2
    //    At f = 0, |H(1)| = 1.6 * sqrt(2) * 1e308 = 2.2627e308 > f64::MAX; at f = 0.5, |H(-1)| = 0;
    //    exact 2-point RMS is 1.6e308!
    let tf2 = Zpk::discrete_complex(vec![C64::from_real(-1.0)], vec![C64::ZERO], C64::new(8e307, 8e307));
    let g2 = rms_gain(&tf2, 0.0, 0.5, 2);
    assert!(
        g2.is_finite() && ((g2 - 1.6e308).abs() / 1.6e308) < 1e-14,
        "R9-01 fixture 2 library rms_gain={} vs 1.6e308",
        g2
    );
    let cli2 = dispatch_op(
        "rmsGain",
        &parse_json(
            r#"{"tf":{"zeros":[-1],"poles":[0],"k":{"re":8e307,"im":8e307}},"f1":0,"f2":0.5,"n":2}"#,
        )
        .unwrap(),
    );
    assert_eq!(cli2.get("ok").unwrap().as_bool(), Some(true), "{:?}", cli2);
    let cli_g2 = cli2
        .get("result")
        .unwrap()
        .get("rms_gain")
        .unwrap()
        .as_f64()
        .unwrap();
    assert!(((cli_g2 - 1.6e308).abs() / 1.6e308) < 1e-14);

    // 3. Genuine pole on the grid & genuinely unrepresentable RMS (> f64::MAX) MUST still report overflow/infinity!
    let tf_pole = Zpk::discrete(vec![C64::ZERO], vec![C64::ONE], 1.0);
    assert!(!rms_gain(&tf_pole, 0.0, 0.5, 10).is_finite());
    let cli_ovf = dispatch_op(
        "rmsGain",
        &parse_json(r#"{"tf":{"zeros":[-1],"poles":[0],"k":1.7e308},"f1":0,"f2":0.5,"n":2}"#)
            .unwrap(),
    );
    assert_eq!(cli_ovf.get("ok").unwrap().as_bool(), Some(false));
    assert_eq!(
        cli_ovf.get("error").unwrap().get("code").unwrap().as_str(),
        Some("NUMERICAL_OVERFLOW")
    );

    // 4. Also verify evalTF complex `mag_db` handles `(1.5e308, 1.5e308)` without `hypot` overflow
    //    and `(5e-324, 5e-324)` without `3.01 dB` subnormal rounding!
    let ev_big = dispatch_op(
        "evalTF",
        &parse_json(r#"{"tf":{"zeros":[],"poles":[],"k":{"re":1.5e308,"im":1.5e308}},"f":[0.0]}"#)
            .unwrap(),
    );
    assert_eq!(ev_big.get("ok").unwrap().as_bool(), Some(true), "{:?}", ev_big);
    let ev_sub = dispatch_op(
        "evalTF",
        &parse_json(r#"{"tf":{"zeros":[],"poles":[],"k":{"re":5e-324,"im":5e-324}},"f":[0.0]}"#)
            .unwrap(),
    );
    assert_eq!(ev_sub.get("ok").unwrap().as_bool(), Some(true), "{:?}", ev_sub);
    let db_sub = ev_sub.get("result").unwrap().get("mag_db").unwrap().as_arr().unwrap()[0]
        .as_f64()
        .unwrap();
    let expected_db_sub = 20.0 * (std::f64::consts::SQRT_2.log10() - 1074.0 * std::f64::consts::LOG10_2);
    assert!((db_sub - expected_db_sub).abs() < 1e-11);
}
