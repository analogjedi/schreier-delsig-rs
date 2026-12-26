// SPDX-License-Identifier: MPL-2.0
//! Executable Rust demonstration workflows inspired by Richard Schreier's MATLAB Delta Sigma
//! Toolbox (`delsig`) demos and design examples.
//!
//! Note on provenance: demo IDs (`dsdemo1..8`, `dsexample1..4`, `demoLPandBP`, `demo22mash`) are
//! organized by subsystem to exercise every major module of this crate and are not guaranteed to
//! reproduce the exact script numbering or parameters of every historical MATLAB `delsig` release.

use crate::continuous_time::{design_lcbp, map_c_to_d, realize_ntf_ct, CtTopology};
use crate::filters::{design_hbf, try_simulate_hbf};
use crate::json::Json;
use crate::lti::{ntf_l1_norm, rms_gain, Zpk};
use crate::math::fft::fft_real;
use crate::math::special::Rng;
use crate::math::C64;
use crate::mismatch::{default_dwa_mtf, try_simulate_ms, try_simulate_mxs};
use crate::plotting::{
    document_ntf, dsi_plot_svg, plot_example_spectrum, plot_snr_svg, plot_usage_svg, FigureStyle,
};
use crate::pos_inv_set::{find2d_pis, Pt2};
use crate::realization::{
    map_abcd, realize_ntf, realize_qntf, scale_abcd, try_calculate_qtf_complex, try_calculate_tf,
    try_stuff_abcd, Topology,
};
use crate::simulation::{
    try_predict_snr, try_simulate_dsm_ntf_opts, try_simulate_qsnr, try_simulate_snr, ModulatorSpec,
    QModulatorSpec,
};
use crate::synthesis::{
    clans, synthesize_chebyshev_ntf, synthesize_ntf, synthesize_qntf, NtfOpt,
};
use crate::utils::{calculate_snr, dbv, ds_f1f2, ds_hann};
use std::collections::BTreeMap;
use std::f64::consts::PI;
use std::time::Instant;

/// Structured output from any demo/example script, ready for Agent consumption or SVG export.
#[derive(Clone, Debug)]
pub struct DemoOutput {
    pub name: String,
    pub description: String,
    pub elapsed_ms: f64,
    pub data: Json,
    /// Optional SVG plot outputs keyed by figure filename (e.g. `"ntf.svg"`).
    pub svgs: BTreeMap<String, String>,
}

pub fn list_demos() -> Vec<(&'static str, &'static str)> {
    vec![
        ("dsdemo1", "NTF synthesis: lowpass (opt=0,1), Chebyshev, bandpass, and CLANS"),
        ("dsdemo2", "DSM time-domain simulation, output spectrum, simulateSNR vs predictSNR"),
        ("dsdemo3", "Coefficient realization (CRFB), dynamic range scaling (scaleABCD)"),
        ("dsdemo4", "Multi-bit bipolar DAC mismatch shaping (Thermometer vs DWA vs 2nd-order MTF vs MXS)"),
        ("dsdemo5", "2D Positively Invariant Sets (find2dPIS & sound dsistest verification)"),
        ("dsdemo6", "Hardware-efficient Saramaki CSD halfband filter (designHBF & simulateHBF)"),
        ("dsdemo7", "Continuous-time modulator synthesis (realizeNTF_ct, mapCtoD, NRZ/RZ/ELD)"),
        ("dsdemo8", "Ideal continuous-time LC resonator bandpass modulator (designLCBP)"),
        ("dsexample1", "End-to-end 5th-order discrete-time lowpass modulator (OSR=32, CRFB)"),
        ("dsexample2", "End-to-end 8th-order discrete-time bandpass modulator (f0=1/8, OSR=64)"),
        ("dsexample3", "End-to-end 3rd-order continuous-time modulator with 0.5-cycle ELD"),
        ("dsexample4", "End-to-end 4th-order quadrature complex bandpass modulator"),
        ("demoLPandBP", "Side-by-side lowpass vs bandpass modulator comparison"),
        ("demo22mash", "2-2 MASH cascaded modulator with digital noise cancellation"),
    ]
}

pub fn run_demo(name: &str, generate_svg: bool) -> Result<DemoOutput, String> {
    let t0 = Instant::now();
    let style = FigureStyle::default();
    let mut svgs = BTreeMap::new();
    let mut m = BTreeMap::new();

    let (canonical, desc) = match name.to_ascii_lowercase().as_str() {
        "dsdemo1" => {
            let ntf_lp0 = synthesize_ntf(5, 32.0, NtfOpt::None, 1.5, 0.0)?;
            let ntf_lp1 = synthesize_ntf(5, 32.0, NtfOpt::Optimized, 1.5, 0.0)?;
            let ntf_cheb = synthesize_chebyshev_ntf(5, 32.0, 1, 1.5, 0.0)?;
            let ntf_bp = synthesize_ntf(8, 64.0, NtfOpt::Optimized, 1.5, 0.125)?;
            let ntf_clans = clans(4, 64.0, 5.0, 0.95, 1)?;

            m.insert("lp_opt0".into(), Json::from_zpk(&ntf_lp0));
            m.insert("lp_opt1".into(), Json::from_zpk(&ntf_lp1));
            m.insert("chebyshev".into(), Json::from_zpk(&ntf_cheb));
            m.insert("bandpass_8th".into(), Json::from_zpk(&ntf_bp));
            m.insert("clans_4th".into(), Json::from_zpk(&ntf_clans));
            m.insert(
                "inband_gain_opt0_db".into(),
                Json::from_f64(dbv(rms_gain(&ntf_lp0, 0.0, 0.5 / 32.0, 128))),
            );
            m.insert(
                "inband_gain_opt1_db".into(),
                Json::from_f64(dbv(rms_gain(&ntf_lp1, 0.0, 0.5 / 32.0, 128))),
            );
            m.insert(
                "clans_ntf_l1_excess".into(),
                Json::from_f64(ntf_l1_norm(&ntf_clans, 100) - 1.0),
            );
            if generate_svg {
                svgs.insert(
                    "dsdemo1_lp_opt1.svg".into(),
                    document_ntf(&ntf_lp1, None, 32.0, 0.0, false, &style).svg,
                );
                svgs.insert(
                    "dsdemo1_bp8.svg".into(),
                    document_ntf(&ntf_bp, None, 64.0, 0.125, false, &style).svg,
                );
            }
            ("dsdemo1", "NTF synthesis: lowpass (opt=0,1), Chebyshev, bandpass, and CLANS")
        }

        "dsdemo2" => {
            let osr = 32.0;
            let ntf = synthesize_ntf(5, osr, NtfOpt::Optimized, 1.5, 0.0)?;
            let amps: Vec<f64> = (-90..=-10)
                .step_by(10)
                .chain([-8, -6, -4, -3, -2, -1, 0])
                .map(|a| a as f64)
                .collect();
            let sim_res = try_simulate_snr(&ModulatorSpec::Ntf(ntf.clone()), osr, Some(&amps), 0.0, 2, None, 13)?;
            let pred_res = try_predict_snr(&ntf, osr, Some(&amps), 0.0)?;

            m.insert("ntf".into(), Json::from_zpk(&ntf));
            m.insert("amp_db".into(), Json::from_f64_vec(&sim_res.amp));
            m.insert("sim_snr_db".into(), Json::from_f64_vec(&sim_res.snr));
            m.insert("pred_snr_db".into(), Json::from_f64_vec(&pred_res.snr));
            m.insert("sim_peak_snr_db".into(), Json::from_f64(sim_res.peak_snr));
            m.insert("sim_peak_amp_db".into(), Json::from_f64(sim_res.peak_amp));
            m.insert("pred_peak_snr_db".into(), Json::from_f64(pred_res.peak_snr));
            m.insert("pred_peak_amp_db".into(), Json::from_f64(pred_res.peak_amp));
            if generate_svg {
                svgs.insert(
                    "dsdemo2_snr.svg".into(),
                    plot_snr_svg(&sim_res, Some(&pred_res), "dsdemo2: 5th-Order OSR=32 SNR", &style),
                );
                svgs.insert(
                    "dsdemo2_spectrum.svg".into(),
                    plot_example_spectrum(&ntf, 1, osr, 0.0, &style).svg,
                );
            }
            ("dsdemo2", "DSM time-domain simulation, spectrum, simulateSNR vs predictSNR")
        }

        "dsdemo3" => {
            let osr = 32.0;
            let ntf = synthesize_ntf(5, osr, NtfOpt::Optimized, 1.5, 0.0)?;
            let mut coeffs = realize_ntf(&ntf, Topology::CRFB, None)?;
            for bi in coeffs.b.iter_mut().skip(1) {
                *bi = 0.0;
            }
            let abcd = try_stuff_abcd(&coeffs.a, &coeffs.g, &coeffs.b, &coeffs.c, Topology::CRFB)?;
            let scaled = scale_abcd(&abcd, 2, 0.0, &[1.0], None, None, 16384)?;
            let scaled_coeffs = map_abcd(&scaled.abcd_scaled, Topology::CRFB)?;
            let (ntf_chk, stf_chk) = try_calculate_tf(&scaled.abcd_scaled, 1.0)?;

            m.insert("unscaled_a".into(), Json::from_f64_vec(&coeffs.a));
            m.insert("unscaled_g".into(), Json::from_f64_vec(&coeffs.g));
            m.insert("scaled_a".into(), Json::from_f64_vec(&scaled_coeffs.a));
            m.insert("scaled_g".into(), Json::from_f64_vec(&scaled_coeffs.g));
            m.insert("scaled_b".into(), Json::from_f64_vec(&scaled_coeffs.b));
            m.insert("scaled_c".into(), Json::from_f64_vec(&scaled_coeffs.c));
            m.insert("umax".into(), Json::from_f64(scaled.umax));
            m.insert("xmax_before".into(), Json::from_f64_vec(&scaled.xmax_before));
            m.insert("xmax_after".into(), Json::from_f64_vec(&scaled.xmax_after));
            m.insert("abcd_scaled".into(), Json::from_matrix(&scaled.abcd_scaled));
            m.insert("achieved_ntf".into(), Json::from_zpk(&ntf_chk));
            m.insert("achieved_stf".into(), Json::from_zpk(&stf_chk));
            if generate_svg {
                svgs.insert(
                    "dsdemo3_doc.svg".into(),
                    document_ntf(&ntf_chk, Some(&stf_chk), osr, 0.0, false, &style).svg,
                );
            }
            ("dsdemo3", "Coefficient realization (CRFB) and dynamic range scaling (scaleABCD)")
        }

        "dsdemo4" => {
            let osr = 32.0;
            let m_elems = 16usize;
            let nlev = m_elems + 1;
            let ntf = synthesize_ntf(3, osr, NtfOpt::Optimized, 2.0, 0.0)?;
            let n_fft = 8192usize;
            let sig_bin = 43usize;
            let fin = (sig_bin as f64) / (n_fft as f64);
            let u: Vec<f64> = (0..n_fft)
                .map(|t| 0.5 * (m_elems as f64) * (2.0 * PI * fin * (t as f64)).sin())
                .collect();
            let sim = try_simulate_dsm_ntf_opts(&u, &ntf, nlev, None, false)?;
            // Modern Schreier simulateMS takes bipolar codes {-16, -14, ..., +16} directly!
            let v_bipolar: Vec<i32> = sim.v.iter().map(|&vt| vt.round() as i32).collect();
            let v_unipolar: Vec<i32> = v_bipolar.iter().map(|&vb| (vb + (m_elems as i32)) / 2).collect();

            // 1% RMS physical DAC element mismatch
            let mut rng = Rng::from_seed(42);
            let elem_vals: Vec<f64> = (0..m_elems).map(|_| 1.0 + 0.01 * rng.normal()).collect();

            let y_therm: Vec<f64> = v_unipolar
                .iter()
                .map(|&cnt| {
                    let c = cnt.clamp(0, m_elems as i32) as usize;
                    elem_vals
                        .iter()
                        .enumerate()
                        .map(|(i, &w)| if i < c { w } else { -w })
                        .sum::<f64>()
                })
                .collect();
            let dwa = try_simulate_ms(&v_bipolar, m_elems, Some(&default_dwa_mtf()), 0.0, None, Some(&elem_vals), None, 7)?;
            let mtf2 = Zpk::discrete(
                vec![C64::ONE, C64::ONE],
                vec![C64::new(0.25, 0.25), C64::new(0.25, -0.25)],
                1.0,
            );
            let sh2 = try_simulate_ms(&v_bipolar, m_elems, Some(&mtf2), 0.0, None, Some(&elem_vals), None, 7)?;
            let mxs = try_simulate_mxs(
                &v_unipolar,
                m_elems,
                Some(&default_dwa_mtf()),
                Some(&default_dwa_mtf()),
                0.0,
                Some(&elem_vals),
                0.5,
                7,
            )?;

            let win = ds_hann(n_fft);
            let f2_bin = ((0.5 / osr) * (n_fft as f64)).round() as usize;
            let eval_snr = |sig: &[f64]| -> f64 {
                let mean = sig.iter().sum::<f64>() / (sig.len() as f64);
                let w: Vec<f64> = sig.iter().zip(win.iter()).map(|(&s, &wi)| (s - mean) * wi).collect();
                let sp = fft_real(&w);
                calculate_snr(&sp[1..=f2_bin], sig_bin - 1, 1)
            };

            m.insert("snr_ideal_db".into(), Json::from_f64(eval_snr(&sim.v)));
            m.insert("snr_thermometer_1pct_db".into(), Json::from_f64(eval_snr(&y_therm)));
            m.insert("snr_dwa_1pct_db".into(), Json::from_f64(eval_snr(&dwa.y_dac)));
            m.insert("snr_mtf2_1pct_db".into(), Json::from_f64(eval_snr(&sh2.y_dac)));
            m.insert("snr_mxs_1pct_db".into(), Json::from_f64(eval_snr(&mxs.y_dac_mismatch)));
            m.insert("mxs_transitions_per_sample".into(), Json::from_f64(mxs.transitions_per_sample));
            m.insert("dwa_sigma_se".into(), Json::from_f64(dwa.sigma_se));
            if generate_svg {
                svgs.insert(
                    "dsdemo4_usage.svg".into(),
                    plot_usage_svg(&dwa.sv, 80, "dsdemo4: DWA Element Selection Usage (16 elements)", &style),
                );
            }
            ("dsdemo4", "Multi-bit bipolar DAC mismatch shaping (Thermometer vs DWA vs 2nd-order MTF vs MXS)")
        }

        "dsdemo5" => {
            let ntf = synthesize_ntf(2, 64.0, NtfOpt::None, 1.5, 0.0)?;
            let coeffs = realize_ntf(&ntf, Topology::CRFB, None)?;
            let mut b = coeffs.b.clone();
            b[1] = 0.0;
            b[2] = 0.0;
            let abcd = try_stuff_abcd(&coeffs.a, &coeffs.g, &b, &coeffs.c, Topology::CRFB)?;
            let pis = find2d_pis(0.5, &abcd, 2, 120)?;

            m.insert("u_max".into(), Json::from_f64(0.5));
            m.insert("converged".into(), Json::Bool(pis.converged));
            m.insert("is_invariant".into(), Json::Bool(pis.verification.is_invariant));
            m.insert("certification".into(), Json::Str(pis.verification.certification.as_str().into()));
            m.insert("max_violation".into(), Json::from_f64(pis.verification.max_violation));
            m.insert("num_vertices".into(), Json::from_usize(pis.hull.vertices.len()));
            m.insert("area_2d".into(), Json::from_f64(pis.area_2d.unwrap_or(0.0)));
            m.insert(
                "vertices".into(),
                Json::Arr(pis.hull.vertices.iter().map(|v| Json::from_f64_vec(v)).collect()),
            );
            if generate_svg {
                let hull2: Vec<Pt2> = pis.hull.vertices.iter().map(|v| [v[0], v[1]]).collect();
                svgs.insert(
                    "dsdemo5_pis.svg".into(),
                    dsi_plot_svg(&hull2, None, "dsdemo5: 2nd-Order Positively Invariant Set (|u|<=0.5)", &style),
                );
            }
            ("dsdemo5", "2D Positively Invariant Sets (find2dPIS & sound dsistest verification)")
        }

        "dsdemo6" => {
            let fp = 0.20;
            let delta = 1e-4;
            let hbf = design_hbf(fp, delta)?;
            let mut imp = vec![0.0; 256];
            imp[0] = 1.0;
            let h_sim = try_simulate_hbf(&imp, &hbf.f1, &hbf.f2, 0)?;
            let h_dc: f64 = h_sim.iter().sum();

            m.insert("fp".into(), Json::from_f64(fp));
            m.insert("target_delta".into(), Json::from_f64(delta));
            m.insert("achieved_ripple".into(), Json::from_f64(hbf.achieved_ripple));
            m.insert("n1".into(), Json::from_usize(hbf.n1));
            m.insert("n2".into(), Json::from_usize(hbf.n2));
            m.insert("filter_order".into(), Json::from_usize(hbf.filter_order));
            m.insert("complexity".into(), Json::from_usize(hbf.complexity));
            m.insert("f1".into(), Json::from_f64_vec(&hbf.f1));
            m.insert("f2".into(), Json::from_f64_vec(&hbf.f2));
            m.insert("dc_gain_from_sim".into(), Json::from_f64(h_dc));
            ("dsdemo6", "Hardware-efficient Saramaki CSD halfband filter (designHBF & simulateHBF)")
        }

        "dsdemo7" => {
            let osr = 64.0;
            let ntf = synthesize_ntf(3, osr, NtfOpt::Optimized, 1.5, 0.0)?;
            let ct_nrz = realize_ntf_ct(&ntf, CtTopology::FB, (0.0, 1.0))?;
            let ct_rz = realize_ntf_ct(&ntf, CtTopology::FB, (0.0, 0.5))?;
            let ct_eld = realize_ntf_ct(&ntf, CtTopology::FB, (0.5, 1.5))?;

            m.insert("target_ntf".into(), Json::from_zpk(&ntf));
            m.insert("nrz_coeffs".into(), Json::from_f64_vec(&ct_nrz.coeffs));
            m.insert("rz_coeffs".into(), Json::from_f64_vec(&ct_rz.coeffs));
            m.insert("eld_coeffs".into(), Json::from_f64_vec(&ct_eld.coeffs));
            m.insert("eld_direct_gain".into(), Json::from_f64(ct_eld.eld_direct_gain));
            m.insert("nrz_abcd_c".into(), Json::from_matrix(&ct_nrz.abcd_c));
            m.insert("eld_abcd_c".into(), Json::from_matrix(&ct_eld.abcd_c));
            m.insert("nrz_achieved_ntf".into(), Json::from_zpk(&ct_nrz.achieved_ntf));
            m.insert("nrz_ntf_max_err".into(), Json::from_f64(ct_nrz.ntf_max_err));
            m.insert("eld_achieved_ntf".into(), Json::from_zpk(&ct_eld.achieved_ntf));
            m.insert("eld_ntf_max_err".into(), Json::from_f64(ct_eld.ntf_max_err));
            ("dsdemo7", "Continuous-time modulator synthesis (NRZ, RZ, and 0.5-cycle ELD)")
        }

        "dsdemo8" => {
            let lcbp = design_lcbp(3, 64.0, 1, 1.5, 0.25, (0.0, 1.0), CtTopology::FB)?;
            m.insert("resonant_freqs".into(), Json::from_f64_vec(&lcbp.resonant_freqs));
            m.insert("ntf_target".into(), Json::from_zpk(&lcbp.ntf_target));
            m.insert("ntf_achieved".into(), Json::from_zpk(&lcbp.ntf_achieved));
            m.insert("ntf_max_err".into(), Json::from_f64(lcbp.ntf_max_err));
            m.insert("abcd_c".into(), Json::from_matrix(&lcbp.abcd_c));
            m.insert("abcd_d".into(), Json::from_matrix(&lcbp.abcd_d));
            if generate_svg {
                svgs.insert(
                    "dsdemo8_lcbp.svg".into(),
                    document_ntf(&lcbp.ntf_achieved, Some(&lcbp.stf_achieved), 64.0, 0.25, false, &style).svg,
                );
            }
            ("dsdemo8", "Ideal continuous-time 6th-order LC resonator bandpass modulator (designLCBP)")
        }

        "dsexample1" => {
            let osr = 32.0;
            let ntf = synthesize_ntf(5, osr, NtfOpt::Optimized, 1.5, 0.0)?;
            let mut coeffs = realize_ntf(&ntf, Topology::CRFB, None)?;
            for bi in coeffs.b.iter_mut().skip(1) {
                *bi = 0.0;
            }
            let abcd = try_stuff_abcd(&coeffs.a, &coeffs.g, &coeffs.b, &coeffs.c, Topology::CRFB)?;
            let scaled = scale_abcd(&abcd, 2, 0.0, &[1.0], None, None, 16384)?;
            let sc = map_abcd(&scaled.abcd_scaled, Topology::CRFB)?;
            let snr = try_simulate_snr(
                &ModulatorSpec::Abcd(scaled.abcd_scaled.clone()),
                osr,
                Some(&[-60.0, -40.0, -20.0, -10.0, -6.0, -4.0, -3.0, -2.0, -1.0]),
                0.0,
                2,
                None,
                13,
            )?;
            m.insert("order".into(), Json::from_usize(5));
            m.insert("osr".into(), Json::from_f64(osr));
            m.insert("umax".into(), Json::from_f64(scaled.umax));
            m.insert("peak_snr_db".into(), Json::from_f64(snr.peak_snr));
            m.insert("peak_amp_db".into(), Json::from_f64(snr.peak_amp));
            m.insert("enob".into(), Json::from_f64((snr.peak_snr - 1.76) / 6.02));
            m.insert("scaled_a".into(), Json::from_f64_vec(&sc.a));
            m.insert("scaled_g".into(), Json::from_f64_vec(&sc.g));
            m.insert("scaled_b".into(), Json::from_f64_vec(&sc.b));
            m.insert("scaled_c".into(), Json::from_f64_vec(&sc.c));
            if generate_svg {
                svgs.insert(
                    "dsexample1_snr.svg".into(),
                    plot_snr_svg(&snr, None, "dsexample1: 5th-Order CRFB Scaled", &style),
                );
            }
            ("dsexample1", "End-to-end 5th-order discrete-time lowpass modulator (OSR=32, CRFB)")
        }

        "dsexample2" => {
            let osr = 64.0;
            let f0 = 0.125;
            let ntf = synthesize_ntf(8, osr, NtfOpt::Optimized, 1.5, f0)?;
            let coeffs = realize_ntf(&ntf, Topology::CRFB, None)?;
            let abcd = try_stuff_abcd(&coeffs.a, &coeffs.g, &coeffs.b, &coeffs.c, Topology::CRFB)?;
            let scaled = scale_abcd(&abcd, 2, f0, &[1.0], None, None, 16384)?;
            let snr = try_simulate_snr(
                &ModulatorSpec::Abcd(scaled.abcd_scaled.clone()),
                osr,
                Some(&[-60.0, -40.0, -20.0, -10.0, -6.0, -4.0, -2.0]),
                f0,
                2,
                None,
                13,
            )?;
            m.insert("order".into(), Json::from_usize(8));
            m.insert("osr".into(), Json::from_f64(osr));
            m.insert("f0".into(), Json::from_f64(f0));
            m.insert("umax".into(), Json::from_f64(scaled.umax));
            m.insert("peak_snr_db".into(), Json::from_f64(snr.peak_snr));
            m.insert("peak_amp_db".into(), Json::from_f64(snr.peak_amp));
            m.insert("ntf".into(), Json::from_zpk(&ntf));
            ("dsexample2", "End-to-end 8th-order discrete-time bandpass modulator (f0=1/8, OSR=64)")
        }

        "dsexample3" => {
            let osr = 64.0;
            let ntf = synthesize_ntf(3, osr, NtfOpt::Optimized, 1.5, 0.0)?;
            let ct = realize_ntf_ct(&ntf, CtTopology::FB, (0.5, 1.5))?;
            let mapped = map_c_to_d(&ct.abcd_c, &ct.tdac2)?;
            let snr = try_simulate_snr(
                &ModulatorSpec::Abcd(mapped.abcd_d.clone()),
                osr,
                Some(&[-60.0, -30.0, -10.0, -6.0, -4.0, -2.0]),
                0.0,
                16,
                None,
                13,
            )?;
            m.insert("order".into(), Json::from_usize(3));
            m.insert("osr".into(), Json::from_f64(osr));
            m.insert("nlev".into(), Json::from_usize(16));
            m.insert("extra_eld_states".into(), Json::from_usize(mapped.extra_states));
            m.insert("eld_direct_gain".into(), Json::from_f64(ct.eld_direct_gain));
            m.insert("ntf_max_err".into(), Json::from_f64(ct.ntf_max_err));
            m.insert("peak_snr_db".into(), Json::from_f64(snr.peak_snr));
            m.insert("abcd_c".into(), Json::from_matrix(&ct.abcd_c));
            ("dsexample3", "End-to-end 3rd-order continuous-time modulator with 0.5-cycle ELD")
        }

        "dsexample4" => {
            let osr = 32.0;
            let f0 = 0.0625;
            let qntf = synthesize_qntf(4, osr, f0, -65.0, -25.0, 1)?;
            let qreal = realize_qntf(&qntf, "FB")?;
            let qtfs = try_calculate_qtf_complex(&qreal.abcd_q, 1.0)?;
            let qsnr = try_simulate_qsnr(
                &QModulatorSpec::Abcd(qreal.abcd_q.clone()),
                osr,
                Some(&[-60.0, -40.0, -20.0, -10.0, -6.0, -3.0]),
                f0,
                2,
                None,
                12,
            )?;
            m.insert("qntf".into(), Json::from_zpk(&qntf));
            m.insert("achieved_qntf".into(), Json::from_zpk(&qtfs.ntf));
            m.insert("ntf_max_err".into(), Json::from_f64(qreal.ntf_max_err));
            m.insert("peak_qsnr_db".into(), Json::from_f64(qsnr.peak_snr));
            m.insert("peak_amp_db".into(), Json::from_f64(qsnr.peak_amp));
            ("dsexample4", "End-to-end 4th-order quadrature complex bandpass modulator")
        }

        "demolpandbp" => {
            let ntf_lp = synthesize_ntf(4, 32.0, NtfOpt::Optimized, 1.5, 0.0)?;
            let ntf_bp = synthesize_ntf(8, 32.0, NtfOpt::Optimized, 1.5, 0.25)?;
            let snr_lp = try_simulate_snr(&ModulatorSpec::Ntf(ntf_lp.clone()), 32.0, Some(&[-40.0, -10.0, -4.0]), 0.0, 2, None, 12)?;
            let snr_bp = try_simulate_snr(&ModulatorSpec::Ntf(ntf_bp.clone()), 32.0, Some(&[-40.0, -10.0, -4.0]), 0.25, 2, None, 12)?;
            m.insert("lp_peak_snr_db".into(), Json::from_f64(snr_lp.peak_snr));
            m.insert("bp_peak_snr_db".into(), Json::from_f64(snr_bp.peak_snr));
            m.insert("ntf_lp".into(), Json::from_zpk(&ntf_lp));
            m.insert("ntf_bp".into(), Json::from_zpk(&ntf_bp));
            ("demoLPandBP", "Side-by-side lowpass (4th) vs bandpass (8th) modulator comparison")
        }

        "demo22mash" => {
            let osr = 32.0;
            let n_fft = 8192usize;
            let n_settle = 100usize;
            let sig_bin = 43usize;
            let fin = (sig_bin as f64) / (n_fft as f64);
            let u: Vec<f64> = (0..(n_fft + n_settle))
                .map(|t| 0.5 * (2.0 * PI * fin * (t as f64)).sin())
                .collect();

            let ntf2 = Zpk::discrete(vec![C64::ONE, C64::ONE], vec![C64::ZERO, C64::ZERO], 1.0);
            let s1 = try_simulate_dsm_ntf_opts(&u, &ntf2, 2, None, false)?;
            let e1: Vec<f64> = s1.v.iter().zip(s1.y.iter()).map(|(&v, &y)| v - y).collect();
            let s2 = try_simulate_dsm_ntf_opts(&e1, &ntf2, 2, None, false)?;
            let mut v_mash = vec![0.0; u.len()];
            for t in 2..u.len() {
                let d2_v2 = s2.v[t] - 2.0 * s2.v[t - 1] + s2.v[t - 2];
                v_mash[t] = s1.v[t] - d2_v2;
            }
            let win = ds_hann(n_fft);
            let (f1, f2) = ds_f1f2(osr, 0.0, false);
            let f1_bin = ((f1 * (n_fft as f64)).round() as usize).max(1);
            let f2_bin = ((f2 * (n_fft as f64)).round() as usize).min(n_fft / 2 - 1);
            let snr_stage1 = {
                let w: Vec<f64> = (0..n_fft).map(|i| s1.v[n_settle + i] * win[i]).collect();
                calculate_snr(&fft_real(&w)[f1_bin..=f2_bin], sig_bin - f1_bin, 1)
            };
            let snr_mash = {
                let w: Vec<f64> = (0..n_fft).map(|i| v_mash[n_settle + i] * win[i]).collect();
                calculate_snr(&fft_real(&w)[f1_bin..=f2_bin], sig_bin - f1_bin, 1)
            };
            m.insert("osr".into(), Json::from_f64(osr));
            m.insert("stage1_2nd_order_snr_db".into(), Json::from_f64(snr_stage1));
            m.insert("mash_2_2_4th_order_snr_db".into(), Json::from_f64(snr_mash));
            m.insert("snr_gain_db".into(), Json::from_f64(snr_mash - snr_stage1));
            ("demo22mash", "2-2 MASH cascaded modulator with digital noise cancellation")
        }

        other => {
            return Err(format!(
                "Unknown demo '{}'. Available: {}",
                other,
                list_demos()
                    .iter()
                    .map(|(n, _)| *n)
                    .collect::<Vec<_>>()
                    .join(", ")
            ));
        }
    };

    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
    Ok(DemoOutput {
        name: canonical.to_string(),
        description: desc.to_string(),
        elapsed_ms,
        data: Json::Obj(m),
        svgs,
    })
}
