// SPDX-License-Identifier: MPL-2.0
//! Agent-first EDA Engine: self-describing catalog, machine-readable JSON Schema generator,
//! strictly validated single-op dispatcher, ordered JSON pipeline executor (`$step.field[i]`),
//! automated EDA modulator flow with Verilog-A parameter fragment export, and benchmarks.

use crate::continuous_time::{design_lcbp, map_c_to_d, realize_ntf_ct, try_pulse, CtTopology};
use crate::demos::{list_demos, run_demo};
use crate::filters::{design_hbf, design_pbf, try_simulate_hbf};
use crate::json::Json;
use crate::lti::{
    cancel_pz, delay, imp_l1, ntf_l1_norm, ntf_l1_norm_with_tail, rms_gain, try_partition_abcd,
    zinc,
};
use crate::math::fft::fft_real;
use crate::math::special::Rng;
use crate::math::C64;
use crate::mismatch::{default_dwa_mtf, esl_select};
use crate::plotting::{
    document_ntf, dsi_plot_svg, lollipop_svg, plot_example_spectrum_abcd, plot_pz, plot_snr_svg,
    plot_usage_svg, FigureStyle,
};
use crate::pos_inv_set::{dsistest, find2d_pis, find_pis, hull2d, Pt2};
use crate::realization::{
    map_abcd, realize_ntf, realize_qntf, scale_abcd, try_calculate_qtf_complex,
    try_calculate_qtf_real, try_calculate_tf, try_stuff_abcd, Topology,
};
use crate::simulation::{
    try_predict_snr, try_simulate_dsm_abcd_opts, try_simulate_dsm_ntf_opts, try_simulate_qsnr,
    try_simulate_snr, ModulatorSpec, QModulatorSpec,
};
use crate::synthesis::{
    clans, synthesize_chebyshev_ntf, synthesize_ntf, synthesize_ntf_butterworth, synthesize_qntf,
    NtfOpt,
};
use crate::utils::{
    bquantize, bunquantize, calculate_snr, dbm, dbp, dbv, ds_f1f2, ds_freq, ds_hann, ds_optzeros,
    ds_quantize, ds_therm, logsmooth, undbm, undbp, undbv,
};
use std::collections::{BTreeMap, BTreeSet};
use std::f64::consts::PI;
#[cfg(not(target_arch = "wasm32"))]
use std::time::Instant;

pub const MAX_ORDER: usize = 32;
/// Maximum discrete-time ABCD state count (`MAX_ORDER` + 1 structural delay state for `CRFFD` or single-cycle CT ELD).
pub const MAX_DT_STATES: usize = MAX_ORDER + 1;
pub const MAX_NLEV: usize = 65_536;
pub const MAX_SAMPLES: usize = 2_000_000;
pub const MAX_FFT_K: usize = 20;
pub const MAX_HANN_N: usize = 4_194_304;
pub const MAX_DAC_ELEMENTS: usize = 4096;
pub const MAX_GRID_POINTS: usize = 65_536;
pub const MAX_IMPULSE_N: usize = 100_000;
pub const MAX_PIS_ITER: usize = 2_000;
pub const MAX_WORK_BUDGET: usize = 32_000_000;
pub const MAX_PIPELINE_RETAINED_BYTES: usize = 128 * 1024 * 1024;

/// Single source of truth for `(min_rows, max_rows, min_cols, max_cols)` of every matrix parameter
/// across BOTH `op_schema_json` and runtime decoding (resolving R4-05!).
fn matrix_bounds_for(op_name: &str, param: &str) -> (usize, usize, usize, usize) {
    match (op_name.to_ascii_lowercase().as_str(), param) {
        ("find2dpis" | "find2d_pis", _) => (3, 3, 4, 4),
        ("findpis" | "find_pis", _) => (2, MAX_ORDER + 1, 3, MAX_ORDER + 2),
        ("calculateqtf" | "calculate_qtf", "ABCDr" | "abcdr") => {
            (4, 2 * MAX_ORDER + 2, 6, 2 * MAX_ORDER + 4)
        }
        ("calculateqtf" | "calculate_qtf" | "simulateqsnr" | "simulate_qsnr", "ABCDq" | "abcdq") => {
            (2, MAX_ORDER + 1, 3, MAX_ORDER + 2)
        }
        ("mapctod" | "map_c_to_d", _) => (1, MAX_ORDER + 1, 2, MAX_ORDER + 33),
        ("pulse", _) => (1, MAX_ORDER + 1, 3, MAX_ORDER + 3),
        ("partitionabcd" | "partition_abcd", _) => (1, 2 * MAX_ORDER + 2, 2, 2 * MAX_ORDER + 4),
        // Standard DT single-quantizer `(n_states + 1) x (n_states + 2)` with `n_states in 1..=MAX_DT_STATES` (33)
        _ => (2, MAX_DT_STATES + 1, 3, MAX_DT_STATES + 2),
    }
}

/// Approximate live heap footprint (in bytes) of a `Json` value, including `Vec<Json>` / `BTreeMap`
/// node overhead so `run_pipeline` accounts for already-retained step outputs when budgeting
/// parallel `simulateQSNR` / `simulateSNR` worker threads (resolving R4-06!).
fn estimate_json_heap_bytes(val: &Json) -> usize {
    let node_sz = std::mem::size_of::<Json>();
    match val {
        Json::Null | Json::Bool(_) | Json::Int(_) | Json::Num(_) => 0,
        Json::Str(s) => s.capacity(),
        Json::Arr(a) => {
            let mut sum = a.capacity().saturating_mul(node_sz);
            for item in a {
                sum = sum.saturating_add(estimate_json_heap_bytes(item));
            }
            sum
        }
        Json::Obj(m) => {
            let entry_overhead = std::mem::size_of::<String>() + node_sz + 32;
            let mut sum = m.len().saturating_mul(entry_overhead);
            for (k, v) in m {
                sum = sum
                    .saturating_add(k.capacity())
                    .saturating_add(estimate_json_heap_bytes(v));
            }
            sum
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn elapsed_ms(t0: Instant) -> f64 {
    t0.elapsed().as_secs_f64() * 1000.0
}

/// Operation metadata for Agent discovery (`sd-toolbox catalog`).
#[derive(Clone, Debug)]
pub struct OpMeta {
    pub name: &'static str,
    pub matlab_name: &'static str,
    pub category: &'static str,
    pub summary: &'static str,
    pub required_params: &'static [&'static str],
    pub optional_params: &'static [&'static str],
}

pub fn catalog_ops() -> Vec<OpMeta> {
    vec![
        // Synthesis
        OpMeta { name: "synthesizeNTF", matlab_name: "synthesizeNTF", category: "synthesis", summary: "Synthesize discrete-time NTF using Schreier's synthesizeNTF0 pole locus with optimized zeros and H_inf constraint", required_params: &[], optional_params: &["order", "osr", "opt", "H_inf", "f0"] },
        OpMeta { name: "synthesizeNTFButterworth", matlab_name: "custom (bilinear Butterworth)", category: "synthesis", summary: "Synthesize discrete-time NTF using bilinear-transformed Butterworth poles", required_params: &[], optional_params: &["order", "osr", "opt", "H_inf", "f0"] },
        OpMeta { name: "synthesizeChebyshevNTF", matlab_name: "synthesizeChebyshevNTF", category: "synthesis", summary: "Synthesize inverse-Chebyshev equiripple NTF", required_params: &[], optional_params: &["order", "osr", "opt", "H_inf", "f0"] },
        OpMeta { name: "synthesizeQNTF", matlab_name: "synthesizeQNTF", category: "synthesis", summary: "Synthesize quadrature (complex) NTF with signal and image band zeros", required_params: &[], optional_params: &["order", "osr", "f0", "NG", "ING", "n_im"] },
        OpMeta { name: "clans", matlab_name: "clans", category: "synthesis", summary: "Closed-Loop Analysis of Noise Shapers (multi-bit L1-norm constrained NTF)", required_params: &[], optional_params: &["order", "osr", "Q", "rmax", "opt"] },
        OpMeta { name: "ds_optzeros", matlab_name: "ds_optzeros", category: "synthesis", summary: "Compute optimal NTF zero positions in [-1, 1]", required_params: &["n"], optional_params: &["opt"] },

        // Realization & Mapping
        OpMeta { name: "realizeNTF", matlab_name: "realizeNTF", category: "realization", summary: "Convert NTF (and optional STF) to structural loop-filter coefficients (a,g,b,c) with residual verification", required_params: &["ntf"], optional_params: &["form", "stf"] },
        OpMeta { name: "stuffABCD", matlab_name: "stuffABCD", category: "realization", summary: "Construct state-space ABCD matrix from structural coefficients (a,g,b,c) for all 8 Schreier topologies", required_params: &["a"], optional_params: &["g", "b", "c", "form"] },
        OpMeta { name: "mapABCD", matlab_name: "mapABCD", category: "realization", summary: "Extract structural coefficients (a,g,b,c) from state-space ABCD matrix", required_params: &["ABCD"], optional_params: &["form"] },
        OpMeta { name: "scaleABCD", matlab_name: "scaleABCD", category: "realization", summary: "Dynamic range state scaling of ABCD matrix and experiment-based umax with measured post-scale maxima", required_params: &["ABCD"], optional_params: &["nlev", "f", "xlim", "ymax", "umax", "N_sim"] },
        OpMeta { name: "calculateTF", matlab_name: "calculateTF", category: "realization", summary: "Extract exact NTF and STF ZPK transfer functions from ABCD and gain k", required_params: &["ABCD"], optional_params: &["k"] },
        OpMeta { name: "calculateQTF", matlab_name: "calculateQTF", category: "realization", summary: "Extract quadrature NTF, STF, INTF, ISTF from complex ABCDq or real (2n+2)x(2n+4) ABCDr", required_params: &[], optional_params: &["ABCDq", "ABCDr", "k", "kr", "ki"] },
        OpMeta { name: "partitionABCD", matlab_name: "partitionABCD", category: "realization", summary: "Partition ABCD matrix into (A, B, C, D)", required_params: &["ABCD"], optional_params: &["m"] },
        OpMeta { name: "realizeQNTF", matlab_name: "realizeQNTF", category: "realization", summary: "Realize complex quadrature NTF into complex ABCDq and real mapQtoR matrix", required_params: &["ntf"], optional_params: &["form"] },

        // Continuous-Time
        OpMeta { name: "realizeNTF_ct", matlab_name: "realizeNTF_ct", category: "continuous_time", summary: "Realize discrete NTF into continuous-time ABCDc with DAC pulse tdac (NRZ/RZ/single-ELD) and verification", required_params: &["ntf"], optional_params: &["form", "tdac"] },
        OpMeta { name: "mapCtoD", matlab_name: "mapCtoD", category: "continuous_time", summary: "Exact left-limit impulse-invariant CT-to-DT mapping of ABCDc with DAC timing tdac", required_params: &["ABCDc"], optional_params: &["tdac"] },
        OpMeta { name: "pulse", matlab_name: "pulse", category: "continuous_time", summary: "Sampled continuous-time left-limit pulse response via overflow-safe Padé matrix exponential", required_params: &["ABCDc"], optional_params: &["tdac", "dt", "n_samples"] },
        OpMeta { name: "designLCBP", matlab_name: "designLCBP (ideal resonator)", category: "continuous_time", summary: "Ideal continuous-time LC resonator bandpass modulator synthesis", required_params: &[], optional_params: &["n", "osr", "opt", "H_inf", "f0", "tdac", "form"] },

        // Simulation & Analysis
        OpMeta { name: "simulateDSM", matlab_name: "simulateDSM", category: "simulation", summary: "High-speed time-domain modulator simulation from ABCD or NTF (post-update xn, checks all states)", required_params: &["u"], optional_params: &["ABCD", "ntf", "nlev", "x0", "record_states"] },
        OpMeta { name: "simulateSNR", matlab_name: "simulateSNR", category: "simulation", summary: "Multi-threaded SNR vs input amplitude sweep", required_params: &[], optional_params: &["ABCD", "ntf", "osr", "amp", "f0", "nlev", "f", "k"] },
        OpMeta { name: "predictSNR", matlab_name: "predictSNR", category: "simulation", summary: "Analytical Ardalan-Paulos describing-function SNR prediction for binary DSMs", required_params: &["ntf"], optional_params: &["osr", "amp", "f0"] },
        OpMeta { name: "simulateQSNR", matlab_name: "simulateQSNR", category: "simulation", summary: "Quadrature/complex modulator SNR sweep from ntf or ABCDq", required_params: &[], optional_params: &["ntf", "ABCDq", "osr", "amp", "f0", "nlev", "f", "k"] },
        OpMeta { name: "calculateSNR", matlab_name: "calculateSNR", category: "analysis", summary: "Calculate in-band SNR in dB from time-domain bitstream", required_params: &["v"], optional_params: &["osr", "f0", "sig_bin", "nsig"] },
        OpMeta { name: "evalTF", matlab_name: "evalTF", category: "analysis", summary: "Evaluate ZPK transfer function over frequency grid", required_params: &["tf"], optional_params: &["f", "osr", "f0"] },
        OpMeta { name: "impL1", matlab_name: "impL1", category: "analysis", summary: "Loop-filter impulse response vector h[0..=n] of L1(z) = 1 - 1/NTF(z)", required_params: &["ntf"], optional_params: &["n"] },
        OpMeta { name: "ntfL1Norm", matlab_name: "sum(abs(impulse(ntf)))", category: "analysis", summary: "L1 norm and tail bound of the NTF impulse response", required_params: &["ntf"], optional_params: &["n"] },
        OpMeta { name: "rmsGain", matlab_name: "rmsGain", category: "analysis", summary: "RMS gain of transfer function over [f1, f2]", required_params: &["tf", "f1", "f2"], optional_params: &["n"] },
        OpMeta { name: "cancelPZ", matlab_name: "cancelPZ", category: "analysis", summary: "Cancel near-coincident poles and zeros within tol", required_params: &["tf"], optional_params: &["tol"] },

        // Mismatch Shaping / DEM
        OpMeta { name: "simulateMS", matlab_name: "simulateMS", category: "mismatch", summary: "Modern bipolar-code vector mismatch-shaping DAC (v in [-W,+W] with (v+W) even; nominal dw & physical elem_vals)", required_params: &["v"], optional_params: &["M", "mtf", "d", "dw", "elem_vals", "seed"] },
        OpMeta { name: "simulateESL", matlab_name: "simulateESL", category: "mismatch", summary: "Legacy unipolar-count Element Selection Logic (v in 0..=M)", required_params: &["v"], optional_params: &["M", "mtf", "elem_vals", "dw"] },
        OpMeta { name: "simulateMXS", matlab_name: "custom (mismatch+transition)", category: "mismatch", summary: "Custom simultaneous mismatch- and transition-error shaping DAC simulation (unipolar counts 0..=M)", required_params: &["v"], optional_params: &["M", "mtf", "ttf", "d", "elem_vals", "dw", "transition_weight", "seed"] },
        OpMeta { name: "simulateQESL", matlab_name: "simulateQESL", category: "mismatch", summary: "Quadrature element selection logic simulation (unipolar counts 0..=M)", required_params: &["v_re", "v_im", "mtf"], optional_params: &["M", "dw_re", "dw_im"] },
        OpMeta { name: "ESLselect", matlab_name: "ESLselect", category: "mismatch", summary: "Single-step unit-weight element selection for desired usage weights sy and count v", required_params: &["sy", "v"], optional_params: &[] },

        // Filters
        OpMeta { name: "designHBF", matlab_name: "designHBF", category: "filters", summary: "Hardware-efficient Saramaki CSD halfband filter (f1 = outer prototype, f2 = inner subfilter)", required_params: &[], optional_params: &["fp", "delta"] },
        OpMeta { name: "simulateHBF", matlab_name: "simulateHBF", category: "filters", summary: "Time-domain Saramaki halfband filter (modes 0=filter, 1=interp2, 2=decim2 even, 3=decim2 odd)", required_params: &["x", "f1", "f2"], optional_params: &["mode"] },
        OpMeta { name: "designPBF", matlab_name: "custom (halfband FIR prototype)", category: "filters", summary: "Equiripple odd-order halfband FIR prototype filter design", required_params: &[], optional_params: &["fp", "delta"] },
        OpMeta { name: "zinc", matlab_name: "zinc", category: "filters", summary: "Sinc^n decimation filter magnitude response", required_params: &["f"], optional_params: &["m", "n"] },

        // PosInvSet
        OpMeta { name: "find2dPIS", matlab_name: "find2dPIS", category: "pos_inv_set", summary: "Sound 2D Positively Invariant Set polytope & joint (x,u) switching-slab verification", required_params: &["ABCD"], optional_params: &["umax", "nlev", "max_iter"] },
        OpMeta { name: "findPIS", matlab_name: "findPIS", category: "pos_inv_set", summary: "General N-D PIS heuristic hull (sound certification for 2D; explicit unknown status for order>=3)", required_params: &["ABCD"], optional_params: &["umax", "nlev", "max_iter"] },
        OpMeta { name: "hull2d", matlab_name: "hull2d", category: "pos_inv_set", summary: "Exact 2D CCW convex hull", required_params: &["pts"], optional_params: &[] },
        OpMeta { name: "qhull", matlab_name: "qhull", category: "pos_inv_set", summary: "N-D convex hull vertices and half-space constraints", required_params: &["pts"], optional_params: &[] },

        // Utilities & Plotting
        OpMeta { name: "bquantize", matlab_name: "bquantize", category: "utils", summary: "Canonical Signed Digit (CSD) power-of-two coefficient quantization", required_params: &["x"], optional_params: &["nsd", "abstol", "reltol"] },
        OpMeta { name: "ds_quantize", matlab_name: "ds_quantize", category: "utils", summary: "Multi-level mid-rise / mid-tread uniform quantizer", required_params: &["y"], optional_params: &["n"] },
        OpMeta { name: "ds_f1f2", matlab_name: "ds_f1f2", category: "utils", summary: "Compute normalized passband edges [f1, f2]", required_params: &[], optional_params: &["osr", "f0", "complex"] },
        OpMeta { name: "ds_hann", matlab_name: "ds_hann", category: "utils", summary: "Periodic Hann window of length n", required_params: &["n"], optional_params: &[] },
        OpMeta { name: "ds_therm", matlab_name: "ds_therm", category: "utils", summary: "Thermometer code matrix from unipolar integer counts 0..=M", required_params: &["sv", "M"], optional_params: &[] },
        OpMeta { name: "db_convert", matlab_name: "dbv/dbp/dbm/undbv/undbp/undbm", category: "utils", summary: "Decibel unit conversions", required_params: &["x", "mode"], optional_params: &["R"] },
        OpMeta { name: "DocumentNTF", matlab_name: "DocumentNTF", category: "plotting", summary: "Generate 2-panel SVG + numerical metrics for NTF/STF", required_params: &["ntf"], optional_params: &["stf", "osr", "f0", "quadrature", "svg_out"] },
        OpMeta { name: "plotPZ", matlab_name: "plotPZ", category: "plotting", summary: "Generate standalone z-plane Pole-Zero map SVG with clipping indicators", required_params: &["tf"], optional_params: &["title", "svg_out"] },
        OpMeta { name: "plotExampleSpectrum", matlab_name: "plotExampleSpectrum", category: "plotting", summary: "Simulate and render illustrative bin-power spectrum SVG + SNR", required_params: &["ntf"], optional_params: &["M", "osr", "f0", "svg_out"] },
        OpMeta { name: "edaFlow", matlab_name: "dsexample1..4 (Agentic Macro)", category: "eda", summary: "Automated end-to-end EDA modulator synthesis, scaling, SNR verification, & Verilog-A parameter fragment export", required_params: &[], optional_params: &["order", "osr", "opt", "H_inf", "f0", "nlev", "domain", "form", "tdac", "xlim", "flat_stf", "svg_dir", "export_veriloga"] },
    ]
}

pub fn catalog_json() -> Json {
    let ops: Vec<Json> = catalog_ops()
        .into_iter()
        .map(|op| {
            let mut m = BTreeMap::new();
            m.insert("name".into(), Json::Str(op.name.into()));
            m.insert("matlab_name".into(), Json::Str(op.matlab_name.into()));
            m.insert("category".into(), Json::Str(op.category.into()));
            m.insert("summary".into(), Json::Str(op.summary.into()));
            m.insert(
                "required_params".into(),
                Json::Arr(op.required_params.iter().map(|s| Json::Str((*s).into())).collect()),
            );
            m.insert(
                "optional_params".into(),
                Json::Arr(op.optional_params.iter().map(|s| Json::Str((*s).into())).collect()),
            );
            Json::Obj(m)
        })
        .collect();
    let demos: Vec<Json> = list_demos()
        .into_iter()
        .map(|(n, d)| {
            let mut m = BTreeMap::new();
            m.insert("name".into(), Json::Str(n.into()));
            m.insert("description".into(), Json::Str(d.into()));
            Json::Obj(m)
        })
        .collect();

    let mut limits = BTreeMap::new();
    limits.insert("max_order".into(), Json::from_usize(MAX_ORDER));
    limits.insert("max_dt_states".into(), Json::from_usize(MAX_DT_STATES));
    limits.insert("max_nlev".into(), Json::from_usize(MAX_NLEV));
    limits.insert("max_samples".into(), Json::from_usize(MAX_SAMPLES));
    limits.insert("max_fft_k".into(), Json::from_usize(MAX_FFT_K));
    limits.insert("max_dac_elements".into(), Json::from_usize(MAX_DAC_ELEMENTS));
    limits.insert("max_grid_points".into(), Json::from_usize(MAX_GRID_POINTS));
    limits.insert("max_impulse_n".into(), Json::from_usize(MAX_IMPULSE_N));
    limits.insert("max_pis_iter".into(), Json::from_usize(MAX_PIS_ITER));
    limits.insert("max_work_budget_elements".into(), Json::from_usize(MAX_WORK_BUDGET));
    limits.insert("max_pipeline_retained_bytes".into(), Json::from_usize(MAX_PIPELINE_RETAINED_BYTES));
    limits.insert("sweep_workspace_budget_bytes".into(), Json::from_usize(crate::simulation::SWEEP_WORKSPACE_BUDGET_BYTES));

    let mut root = BTreeMap::new();
    root.insert("toolbox".into(), Json::Str("Sigma-Delta-Toolbox (Rust port of Richard Schreier's MATLAB delsig)".into()));
    root.insert("version".into(), Json::Str("0.2.0".into()));
    root.insert("reference_edition".into(), Json::Str("Schreier delsig v7.4/v7.5".into()));
    root.insert("agent_protocol".into(), Json::Str("json-v2".into()));
    root.insert("limits".into(), Json::Obj(limits));
    root.insert("operations_count".into(), Json::from_usize(ops.len()));
    root.insert("operations".into(), Json::Arr(ops));
    root.insert("demos".into(), Json::Arr(demos));
    Json::Obj(root)
}

/// Build exact, operation-specific Draft 2020-12 JSON Schemas (resolving F16) with `$defs`
/// for `Complex`, `Zpk`, `RealMatrix`, and `ComplexMatrix`, defaults, aliases, bounds, and `oneOf`.
pub fn op_schema_json(op_opt: Option<&str>) -> Json {
    let build_prop_ex = |ty: &str,
                         desc: &str,
                         min: Option<f64>,
                         ex_min: Option<f64>,
                         max: Option<f64>,
                         ex_max: Option<f64>,
                         enums: Option<&[&str]>|
     -> Json {
        let mut p = BTreeMap::new();
        p.insert("type".into(), Json::Str(ty.into()));
        p.insert("description".into(), Json::Str(desc.into()));
        if let Some(lo) = min {
            p.insert("minimum".into(), Json::from_f64(lo));
        }
        if let Some(elo) = ex_min {
            p.insert("exclusiveMinimum".into(), Json::from_f64(elo));
        }
        if let Some(hi) = max {
            p.insert("maximum".into(), Json::from_f64(hi));
        }
        if let Some(ehi) = ex_max {
            p.insert("exclusiveMaximum".into(), Json::from_f64(ehi));
        }
        if let Some(ev) = enums {
            p.insert("enum".into(), Json::Arr(ev.iter().map(|s| Json::Str((*s).into())).collect()));
        }
        Json::Obj(p)
    };

    let build_prop = |ty: &str, desc: &str, min: Option<f64>, max: Option<f64>, enums: Option<&[&str]>| -> Json {
        build_prop_ex(ty, desc, min, None, max, None, enums)
    };

    let build_arr_of = |item_schema: Json, desc: &str, min_items: Option<usize>, max_items: Option<usize>| -> Json {
        let mut p = BTreeMap::new();
        p.insert("type".into(), Json::Str("array".into()));
        p.insert("description".into(), Json::Str(desc.into()));
        p.insert("items".into(), item_schema);
        if let Some(lo) = min_items {
            p.insert("minItems".into(), Json::from_usize(lo));
        }
        if let Some(hi) = max_items {
            p.insert("maxItems".into(), Json::from_usize(hi));
        }
        Json::Obj(p)
    };

    let ref_def = |name: &str, desc: &str| -> Json {
        let mut p = BTreeMap::new();
        p.insert("$ref".into(), Json::Str(format!("#/$defs/{}", name)));
        p.insert("description".into(), Json::Str(desc.into()));
        Json::Obj(p)
    };

    let shared_defs = || -> Json {
        let mut defs = BTreeMap::new();
        // Complex: number | [re, im] | {"re": number, "im": number}
        let mut c_obj_props = BTreeMap::new();
        c_obj_props.insert("re".into(), build_prop("number", "Real part", None, None, None));
        c_obj_props.insert("im".into(), build_prop("number", "Imaginary part", None, None, None));
        let mut c_obj = BTreeMap::new();
        c_obj.insert("type".into(), Json::Str("object".into()));
        c_obj.insert("properties".into(), Json::Obj(c_obj_props));
        c_obj.insert("minProperties".into(), Json::from_usize(1));
        c_obj.insert("additionalProperties".into(), Json::Bool(false));
        let c_pair = build_arr_of(build_prop("number", "re/im", None, None, None), "[re, im]", Some(2), Some(2));
        let mut c_def = BTreeMap::new();
        c_def.insert(
            "oneOf".into(),
            Json::Arr(vec![
                build_prop("number", "Real scalar", None, None, None),
                c_pair,
                Json::Obj(c_obj),
            ]),
        );
        defs.insert("Complex".into(), Json::Obj(c_def));

        // Zpk
        let mut zpk_props = BTreeMap::new();
        zpk_props.insert("zeros".into(), build_arr_of(ref_def("Complex", "Zero"), "Zeros", None, Some(MAX_ORDER)));
        zpk_props.insert("poles".into(), build_arr_of(ref_def("Complex", "Pole"), "Poles", None, Some(MAX_ORDER)));
        zpk_props.insert("k".into(), ref_def("Complex", "Transfer gain"));
        zpk_props.insert("ts".into(), build_prop("number", "Sample time (0 for CT, >0 for DT)", Some(0.0), None, None));
        let mut zpk_def = BTreeMap::new();
        zpk_def.insert("type".into(), Json::Str("object".into()));
        zpk_def.insert("properties".into(), Json::Obj(zpk_props));
        zpk_def.insert("required".into(), Json::Arr(vec![Json::Str("zeros".into()), Json::Str("poles".into())]));
        defs.insert("Zpk".into(), Json::Obj(zpk_def));

        // RealMatrix & ComplexMatrix (bounded per R4-05)
        defs.insert(
            "RealMatrix".into(),
            build_arr_of(
                build_arr_of(
                    build_prop("number", "Matrix entry", None, None, None),
                    "Matrix row",
                    Some(1),
                    Some(2 * MAX_ORDER + 4),
                ),
                "2D finite real matrix",
                Some(1),
                Some(2 * MAX_ORDER + 2),
            ),
        );
        defs.insert(
            "ComplexMatrix".into(),
            build_arr_of(
                build_arr_of(
                    ref_def("Complex", "Complex entry"),
                    "Complex matrix row",
                    Some(1),
                    Some(MAX_ORDER + 2),
                ),
                "2D finite complex matrix",
                Some(1),
                Some(MAX_ORDER + 1),
            ),
        );
        Json::Obj(defs)
    };

    let param_schema = |op: &OpMeta, p: &str| -> Json {
        let num_item = build_prop("number", "Finite number", None, None, None);
        let int_item = build_prop("integer", "Integer value", None, None, None);
        match (op.name, p) {
            (_, "order") => build_prop("integer", "Modulator order", Some(1.0), Some(MAX_ORDER as f64), None),
            (_, "osr") => build_prop_ex("number", "Oversampling ratio (> 1)", None, Some(1.0), None, None, None),
            (_, "H_inf") => build_prop_ex("number", "Out-of-band NTF gain limit (> 1.0; alias: h_inf)", None, Some(1.0), None, None, None),
            ("simulateQSNR" | "synthesizeQNTF" | "DocumentNTF" | "ds_f1f2", "f0") => {
                build_prop_ex("number", "Normalized center frequency in (-0.5, 0.5)", None, Some(-0.5), None, Some(0.5), None)
            }
            (_, "f0") => build_prop_ex("number", "Normalized center frequency in [0, 0.5)", Some(0.0), None, None, Some(0.5), None),
            (_, "nlev") => build_prop("integer", "Quantizer levels (2..=65536)", Some(2.0), Some(MAX_NLEV as f64), None),
            ("synthesizeNTF", "opt") => {
                let mut m = BTreeMap::new();
                m.insert(
                    "description".into(),
                    Json::Str("Zero optimization mode (0..=4) or explicit complex zero array".into()),
                );
                m.insert(
                    "oneOf".into(),
                    Json::Arr(vec![
                        build_prop("integer", "Optimization code 0..=4", Some(0.0), Some(4.0), None),
                        build_arr_of(ref_def("Complex", "Custom zero"), "Custom z-plane zeros", Some(1), Some(MAX_ORDER)),
                    ]),
                );
                Json::Obj(m)
            }
            ("ds_optzeros", "opt") => build_prop("integer", "Zero placement option (0, 1, or 2)", Some(0.0), Some(2.0), None),
            (_, "opt") => build_prop("integer", "Zero optimization option (0..=4)", Some(0.0), Some(4.0), None),
            ("synthesizeQNTF", "NG") => build_prop("number", "Target in-band noise gain in dB (alias: ng)", None, Some(0.0), None),
            ("synthesizeQNTF", "ING") => build_prop("number", "Target image-band noise gain in dB (alias: ing)", None, Some(0.0), None),
            ("synthesizeQNTF", "n_im") => build_prop("integer", "Number of image-band zeros", Some(0.0), Some(MAX_ORDER as f64), None),
            ("clans", "Q") => build_prop_ex("number", "Max allowed ||h_ntf||_1 - 1 bound (> 0; alias: q)", None, Some(0.0), None, None, None),
            ("clans", "rmax") => build_prop_ex("number", "Max closed-loop pole radius in (0, 1)", None, Some(0.0), None, Some(1.0), None),
            ("ds_optzeros", "n") => build_prop("integer", "Number of zeros (1..=32)", Some(1.0), Some(MAX_ORDER as f64), None),
            ("designLCBP", "n") => build_prop("integer", "Number of LC resonator tanks (order = 2*n)", Some(1.0), Some((MAX_ORDER / 2) as f64), None),
            ("impL1" | "ntfL1Norm", "n") => build_prop("integer", "Number of impulse samples", Some(1.0), Some(MAX_IMPULSE_N as f64), None),
            ("rmsGain", "n") => build_prop("integer", "Number of frequency grid points", Some(2.0), Some(MAX_GRID_POINTS as f64), None),
            ("zinc", "n") => build_prop("integer", "Cascaded sinc filter order", Some(1.0), Some(64.0), None),
            ("zinc", "m") => build_prop("integer", "Decimation factor m (>= 1)", Some(1.0), Some(1_000_000.0), None),
            ("partitionABCD", "m") => build_prop("integer", "Number of input columns m", Some(1.0), Some(64.0), None),
            ("ds_quantize", "n") => build_prop("integer", "Number of quantizer levels (>= 2)", Some(2.0), Some(65536.0), None),
            ("ds_hann", "n") => build_prop("integer", "Window length", Some(0.0), Some(MAX_HANN_N as f64), None),
            ("calculateTF" | "calculateQTF", "k" | "kr" | "ki") => {
                build_prop("number", "Linearized quantizer gain", None, None, None)
            }
            ("simulateSNR" | "simulateQSNR", "k") => {
                build_prop("integer", "FFT length exponent (N_fft = 2^k)", Some(6.0), Some(MAX_FFT_K as f64), None)
            }
            ("realizeNTF_ct" | "designLCBP", "form") => {
                build_prop("string", "CT topology", None, None, Some(&["FB", "FF", "FBD", "FFD", "FFR"]))
            }
            ("realizeQNTF", "form") => {
                build_prop("string", "Quadrature topology", None, None, Some(&["FB", "FF", "FBD", "FFD"]))
            }
            ("edaFlow", "form") => build_prop(
                "string",
                "DT or CT topology depending on domain",
                None,
                None,
                Some(&["CRFB", "CRFBD", "CRFF", "CRFFD", "CIFB", "CIFF", "PFF", "Stratos", "FB", "FF", "FBD", "FFD", "FFR"]),
            ),
            (_, "form") => build_prop(
                "string",
                "DT modulator topology",
                None,
                None,
                Some(&["CRFB", "CRFBD", "CRFF", "CRFFD", "CIFB", "CIFF", "PFF", "Stratos"]),
            ),
            (_, "domain") => build_prop("string", "Modulator domain", None, None, Some(&["DT", "CT"])),
            ("simulateHBF", "mode") => build_prop("integer", "0=filter, 1=interp2, 2=decim2 even, 3=decim2 odd", Some(0.0), Some(3.0), None),
            ("db_convert", "mode") => build_prop("string", "Decibel conversion mode", None, None, Some(&["dbv", "dbp", "dbm", "undbv", "undbp", "undbm"])),
            ("db_convert", "x") => build_prop("number", "Scalar value to convert", None, None, None),
            ("db_convert", "R") => build_prop_ex("number", "Reference impedance in Ohms (> 0; alias: r)", None, Some(0.0), None, None, None),
            ("rmsGain", "f1" | "f2") => build_prop("number", "Normalized band edge frequency", Some(-0.5), Some(0.5), None),
            ("scaleABCD", "f") => build_prop_ex("number", "Normalized test frequency in [0, 0.5)", Some(0.0), None, None, Some(0.5), None),
            ("simulateSNR", "f") => build_prop_ex("number", "Normalized test tone frequency in (0, 0.5)", None, Some(0.0), None, Some(0.5), None),
            ("simulateQSNR", "f") => build_prop_ex("number", "Normalized complex test tone frequency in (-0.5, 0.5)", None, Some(-0.5), None, Some(0.5), None),
            ("scaleABCD" | "edaFlow", "xlim") => {
                let pos_num = build_prop_ex("number", "Positive state swing limit (> 0)", None, Some(0.0), None, None, None);
                let mut m = BTreeMap::new();
                m.insert("description".into(), Json::Str("Scalar or per-state array of positive state limits".into()));
                m.insert(
                    "oneOf".into(),
                    Json::Arr(vec![
                        pos_num.clone(),
                        build_arr_of(pos_num, "Per-state positive limits", Some(1), Some(MAX_DT_STATES)),
                    ]),
                );
                Json::Obj(m)
            }
            ("scaleABCD", "ymax") => build_prop_ex("number", "Max stable quantizer input threshold (> 0)", None, Some(0.0), None, None, None),
            ("scaleABCD", "N_sim") => build_prop("integer", "Simulation length per scaling trial (alias: n_sim)", Some(64.0), Some(MAX_SAMPLES as f64), None),
            (_, "umax") => build_prop("number", "Maximum input amplitude", Some(0.0), None, None),
            (_, "ABCD" | "ABCDc" | "ABCDr") => {
                let (min_r, max_r, min_c, max_c) = matrix_bounds_for(op.name, p);
                build_arr_of(
                    build_arr_of(
                        num_item.clone(),
                        "Matrix row",
                        Some(min_c),
                        Some(max_c),
                    ),
                    &format!("2D real state-space matrix (rows {}..={}, cols {}..={})", min_r, max_r, min_c, max_c),
                    Some(min_r),
                    Some(max_r),
                )
            }
            (_, "ABCDq") => {
                let (min_r, max_r, min_c, max_c) = matrix_bounds_for(op.name, p);
                build_arr_of(
                    build_arr_of(
                        ref_def("Complex", "Complex matrix entry"),
                        "Complex matrix row",
                        Some(min_c),
                        Some(max_c),
                    ),
                    &format!("2D complex quadrature ABCDq matrix (rows {}..={}, cols {}..={})", min_r, max_r, min_c, max_c),
                    Some(min_r),
                    Some(max_r),
                )
            }
            ("hull2d", "pts") => build_arr_of(
                build_arr_of(num_item.clone(), "[x, y] point", Some(2), Some(2)),
                "N x 2 point coordinates",
                Some(1),
                Some(100_000),
            ),
            ("qhull", "pts") => build_arr_of(
                build_arr_of(num_item.clone(), "D-dimensional point", Some(2), Some(3)),
                "N x D point coordinates (D in 2..=3, N <= 4096)",
                Some(3),
                Some(4096),
            ),
            (_, "ntf" | "stf" | "tf" | "mtf" | "ttf") => ref_def("Zpk", "Zero-pole-gain transfer function"),
            ("mapCtoD", "tdac") => {
                let pair = build_arr_of(num_item.clone(), "[t1, t2]", Some(2), Some(2));
                let mut m = BTreeMap::new();
                m.insert("description".into(), Json::Str("[t1, t2] or [[t1, t2], ...] DAC pulse intervals".into()));
                m.insert(
                    "oneOf".into(),
                    Json::Arr(vec![pair.clone(), build_arr_of(pair, "Per-DAC pulse intervals", Some(1), Some(32))]),
                );
                Json::Obj(m)
            }
            (_, "tdac") => build_arr_of(num_item.clone(), "DAC pulse timing [t1, t2]", Some(2), Some(2)),
            ("pulse", "dt") => build_prop_ex("number", "Sample spacing dt (> 0)", None, Some(0.0), None, None, None),
            ("pulse", "n_samples") => build_prop("integer", "Number of output samples", Some(0.0), Some(MAX_SAMPLES as f64), None),
            ("ESLselect", "v") => build_prop("integer", "Number of elements to select (0..=sy.len())", Some(0.0), Some(MAX_DAC_ELEMENTS as f64), None),
            ("simulateMS", "v") => build_arr_of(int_item.clone(), "Bipolar integer codes in [-W, +W] with (v + W) even", Some(1), Some(MAX_SAMPLES)),
            ("simulateMS", "dw") => build_arr_of(
                build_prop("integer", "Positive nominal element weight", Some(1.0), Some(4096.0), None),
                "Positive integer nominal element weights (length M)",
                Some(1),
                Some(MAX_DAC_ELEMENTS),
            ),
            ("simulateESL" | "simulateMXS", "v") => build_arr_of(int_item.clone(), "Unipolar integer counts in 0..=M", Some(1), Some(MAX_SAMPLES)),
            (_, "v_re" | "v_im" | "sv") => build_arr_of(int_item.clone(), "Unipolar integer counts in 0..=M", Some(1), Some(MAX_SAMPLES)),
            ("calculateSNR", "v") => build_arr_of(num_item.clone(), "Time-domain modulator output stream", Some(16), Some(MAX_SAMPLES)),
            ("calculateSNR", "sig_bin") => build_prop("integer", "Explicit FFT signal bin index", Some(1.0), None, None),
            ("calculateSNR", "nsig") => build_prop("integer", "Signal half-width in bins (2*nsig + 1 bins)", Some(0.0), Some(32.0), None),
            (_, "M") => build_prop("integer", "Number of unit DAC elements / quantizer steps (alias: m)", Some(1.0), Some(MAX_DAC_ELEMENTS as f64), None),
            (_, "d") => build_prop("number", "Selection dither amplitude (>= 0)", Some(0.0), None, None),
            (_, "transition_weight") => build_prop("number", "Transition-error shaping weight", None, None, None),
            (_, "seed") => build_prop("integer", "Deterministic PRNG seed", Some(0.0), None, None),
            (_, "fp") => build_prop_ex("number", "Normalized halfband passband edge in [0.001, 0.249)", Some(0.001), None, None, Some(0.249), None),
            (_, "delta") => build_prop_ex("number", "Maximum passband/stopband ripple in (0, 0.5)", None, Some(0.0), None, Some(0.5), None),
            ("cancelPZ", "tol") => build_prop("number", "Pole-zero cancellation distance tolerance", Some(0.0), None, None),
            ("find2dPIS" | "findPIS", "max_iter") => build_prop("integer", "Max hull expansion iterations", Some(0.0), Some(MAX_PIS_ITER as f64), None),
            ("bquantize", "nsd") => build_prop("integer", "Max signed power-of-two digits (1..=64)", Some(1.0), Some(64.0), None),
            ("bquantize", "abstol" | "reltol") => build_prop("number", "Quantization stopping tolerance (>= 0)", Some(0.0), None, None),
            (_, "title" | "svg_out" | "svg_dir") => build_prop("string", "String title or output filesystem path", None, None, None),
            (_, "record_states" | "complex" | "quadrature" | "flat_stf" | "export_veriloga") => {
                build_prop("boolean", "Boolean flag", None, None, None)
            }
            ("evalTF" | "zinc", "f") => build_arr_of(num_item.clone(), "Normalized frequency array", Some(1), Some(MAX_GRID_POINTS)),
            ("simulateSNR" | "simulateQSNR" | "predictSNR", "amp") => build_arr_of(num_item.clone(), "Input amplitudes in dBFS", Some(1), Some(256)),
            (_, "u" | "x" | "y" | "a" | "g" | "b" | "c" | "f1" | "f2" | "sy" | "x0" | "elem_vals" | "dw" | "dw_re" | "dw_im") => {
                build_arr_of(num_item, "1D array of finite numbers", None, Some(MAX_SAMPLES))
            }
            _ => build_prop("number", "Numeric parameter", None, None, None),
        }
    };

    let schema_for = |op: &OpMeta| -> Json {
        let mut props = BTreeMap::new();
        for &p in op.required_params.iter().chain(op.optional_params.iter()) {
            props.insert(p.to_string(), param_schema(op, p));
        }

        let mut sch = BTreeMap::new();
        sch.insert("$schema".into(), Json::Str("https://json-schema.org/draft/2020-12/schema".into()));
        sch.insert("title".into(), Json::Str(op.name.into()));
        sch.insert("description".into(), Json::Str(op.summary.into()));
        sch.insert("type".into(), Json::Str("object".into()));
        sch.insert("$defs".into(), shared_defs());
        sch.insert("properties".into(), Json::Obj(props));
        if !op.required_params.is_empty() {
            sch.insert(
                "required".into(),
                Json::Arr(op.required_params.iter().map(|s| Json::Str((*s).into())).collect()),
            );
        }
        if op.name == "simulateDSM" {
            let mut o1 = BTreeMap::new();
            o1.insert("required".into(), Json::Arr(vec![Json::Str("ABCD".into())]));
            let mut o2 = BTreeMap::new();
            o2.insert("required".into(), Json::Arr(vec![Json::Str("ntf".into())]));
            sch.insert("oneOf".into(), Json::Arr(vec![Json::Obj(o1), Json::Obj(o2)]));
        } else if op.name == "calculateQTF" {
            let mut o1 = BTreeMap::new();
            o1.insert("required".into(), Json::Arr(vec![Json::Str("ABCDq".into())]));
            let mut o2 = BTreeMap::new();
            o2.insert("required".into(), Json::Arr(vec![Json::Str("ABCDr".into())]));
            sch.insert("oneOf".into(), Json::Arr(vec![Json::Obj(o1), Json::Obj(o2)]));
        } else if op.name == "simulateQSNR" {
            let mut o1 = BTreeMap::new();
            o1.insert("required".into(), Json::Arr(vec![Json::Str("ntf".into())]));
            let mut o2 = BTreeMap::new();
            o2.insert("required".into(), Json::Arr(vec![Json::Str("ABCDq".into())]));
            sch.insert("oneOf".into(), Json::Arr(vec![Json::Obj(o1), Json::Obj(o2)]));
        }
        Json::Obj(sch)
    };

    let ops = catalog_ops();
    if let Some(name) = op_opt {
        let key = name.trim().to_ascii_lowercase();
        if let Some(op) = ops.iter().find(|o| o.name.to_ascii_lowercase() == key) {
            let mut out = BTreeMap::new();
            out.insert("ok".into(), Json::Bool(true));
            out.insert("op".into(), Json::Str(op.name.into()));
            out.insert("schema".into(), schema_for(op));
            Json::Obj(out)
        } else {
            let mut out = BTreeMap::new();
            out.insert("ok".into(), Json::Bool(false));
            out.insert("error".into(), Json::Str(format!("Unknown operation '{}'", name)));
            Json::Obj(out)
        }
    } else {
        let mut all = BTreeMap::new();
        for op in &ops {
            all.insert(op.name.to_string(), schema_for(op));
        }
        let mut out = BTreeMap::new();
        out.insert("ok".into(), Json::Bool(true));
        out.insert("schemas".into(), Json::Obj(all));
        Json::Obj(out)
    }
}

/// Safe default dispatcher (`allow_fs_writes = false` — rejects arbitrary filesystem writes).
pub fn dispatch_op(op_name: &str, args: &Json) -> Json {
    dispatch_op_with_opts(op_name, args, false)
}

/// Dispatch a single operation by name (case-insensitive) with explicit filesystem-write policy.
pub fn dispatch_op_with_opts(op_name: &str, args: &Json, allow_fs_writes: bool) -> Json {
    dispatch_op_with_mem_opts(op_name, args, allow_fs_writes, 0)
}

pub fn dispatch_op_with_mem_opts(
    op_name: &str,
    args: &Json,
    allow_fs_writes: bool,
    retained_bytes_hint: usize,
) -> Json {
    #[cfg(not(target_arch = "wasm32"))]
    let t0 = Instant::now();

    let res = if !matches!(args, Json::Obj(_)) {
        Err(("INVALID_ARG", "Operation arguments must be a JSON object".to_string()))
    } else {
        match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            dispatch_op_inner(op_name, args, allow_fs_writes, retained_bytes_hint)
        })) {
            Ok(r) => r,
            Err(payload) => {
                let msg = if let Some(s) = payload.downcast_ref::<&str>() {
                    (*s).to_string()
                } else if let Some(s) = payload.downcast_ref::<String>() {
                    s.clone()
                } else {
                    "Unexpected internal panic caught at JSON boundary".to_string()
                };
                Err(("INTERNAL_ERROR", msg))
            }
        }
    };

    #[cfg(not(target_arch = "wasm32"))]
    let dt_ms = elapsed_ms(t0);
    #[cfg(target_arch = "wasm32")]
    let dt_ms = 0.0;

    match res {
        Ok(result) => {
            let mut env = BTreeMap::new();
            env.insert("ok".into(), Json::Bool(true));
            env.insert("op".into(), Json::Str(op_name.to_string()));
            env.insert("elapsed_ms".into(), Json::from_f64(dt_ms));
            env.insert("result".into(), result);
            Json::Obj(env)
        }
        Err((code, msg)) => {
            let mut err = BTreeMap::new();
            err.insert("code".into(), Json::Str(code.to_string()));
            err.insert("message".into(), Json::Str(msg));
            let mut env = BTreeMap::new();
            env.insert("ok".into(), Json::Bool(false));
            env.insert("op".into(), Json::Str(op_name.to_string()));
            env.insert("elapsed_ms".into(), Json::from_f64(dt_ms));
            env.insert("error".into(), Json::Obj(err));
            Json::Obj(env)
        }
    }
}

// Strict optional extractors: distinguish missing key from malformed type!
fn opt_f64(args: &Json, key: &str, default: f64) -> Result<f64, (&'static str, String)> {
    match args.get(key) {
        None | Some(Json::Null) => Ok(default),
        Some(v) => v
            .as_f64()
            .ok_or_else(|| ("INVALID_ARG", format!("Parameter '{}' must be a finite number", key))),
    }
}

fn opt_f64_alias(args: &Json, k1: &str, k2: &str, default: f64) -> Result<f64, (&'static str, String)> {
    match args.get(k1).or_else(|| args.get(k2)) {
        None | Some(Json::Null) => Ok(default),
        Some(v) => v
            .as_f64()
            .ok_or_else(|| ("INVALID_ARG", format!("Parameter '{}' must be a finite number", k1))),
    }
}

fn opt_usize(args: &Json, key: &str, default: usize) -> Result<usize, (&'static str, String)> {
    match args.get(key) {
        None | Some(Json::Null) => Ok(default),
        Some(v) => v
            .as_usize()
            .ok_or_else(|| ("INVALID_ARG", format!("Parameter '{}' must be a non-negative integer", key))),
    }
}

fn opt_usize_alias(args: &Json, k1: &str, k2: &str, default: usize) -> Result<usize, (&'static str, String)> {
    match args.get(k1).or_else(|| args.get(k2)) {
        None | Some(Json::Null) => Ok(default),
        Some(v) => v
            .as_usize()
            .ok_or_else(|| ("INVALID_ARG", format!("Parameter '{}' must be a non-negative integer", k1))),
    }
}

fn opt_bool(args: &Json, key: &str, default: bool) -> Result<bool, (&'static str, String)> {
    match args.get(key) {
        None | Some(Json::Null) => Ok(default),
        Some(v) => v
            .as_bool()
            .ok_or_else(|| ("INVALID_ARG", format!("Parameter '{}' must be a boolean", key))),
    }
}

fn opt_str<'a>(args: &'a Json, key: &str, default: &'a str) -> Result<&'a str, (&'static str, String)> {
    match args.get(key) {
        None | Some(Json::Null) => Ok(default),
        Some(v) => v
            .as_str()
            .ok_or_else(|| ("INVALID_ARG", format!("Parameter '{}' must be a string", key))),
    }
}

fn parse_tdac_strict(args: &Json) -> Result<(f64, f64), (&'static str, String)> {
    match args.get("tdac") {
        None | Some(Json::Null) => Ok((0.0, 1.0)),
        Some(v) => {
            let arr = v
                .as_f64_vec()
                .map_err(|e| ("INVALID_ARG", format!("Invalid 'tdac': {}", e)))?;
            if arr.len() != 2 {
                return Err(("INVALID_ARG", format!("'tdac' must have length 2 [t1, t2], got {}", arr.len())));
            }
            Ok((arr[0], arr[1]))
        }
    }
}

fn check_order(order: usize) -> Result<(), (&'static str, String)> {
    if order == 0 || order > MAX_ORDER {
        return Err((
            "INVALID_ARG",
            format!("Order {} out of supported bounds 1..={}", order, MAX_ORDER),
        ));
    }
    Ok(())
}

fn check_nlev(nlev: usize) -> Result<(), (&'static str, String)> {
    if !(2..=MAX_NLEV).contains(&nlev) {
        return Err((
            "INVALID_ARG",
            format!("nlev {} out of supported bounds 2..={}", nlev, MAX_NLEV),
        ));
    }
    Ok(())
}

fn parse_zpk_bounded(v: &Json, label: &str) -> Result<crate::lti::Zpk, (&'static str, String)> {
    let z = v.as_zpk().map_err(|e| ("INVALID_ARG", format!("{}: {}", label, e)))?;
    if z.zeros.len() > MAX_ORDER || z.poles.len() > MAX_ORDER {
        return Err((
            "INVALID_ARG",
            format!(
                "{}: root counts (zeros={}, poles={}) exceed MAX_ORDER={}",
                label,
                z.zeros.len(),
                z.poles.len(),
                MAX_ORDER
            ),
        ));
    }
    Ok(z)
}

fn parse_abcd_for_op(
    v: &Json,
    op_name: &str,
    param: &str,
) -> Result<crate::math::Matrix, (&'static str, String)> {
    let m = v
        .as_matrix()
        .map_err(|e| ("INVALID_ARG", format!("{}: {}", param, e)))?;
    let (min_r, max_r, min_c, max_c) = matrix_bounds_for(op_name, param);
    if m.rows < min_r || m.rows > max_r || m.cols < min_c || m.cols > max_c {
        return Err((
            "INVALID_ARG",
            format!(
                "{}: matrix dimensions {}x{} outside schema bounds (rows {}..={}, cols {}..={})",
                param, m.rows, m.cols, min_r, max_r, min_c, max_c
            ),
        ));
    }
    Ok(m)
}

fn parse_cabcd_for_op(
    v: &Json,
    op_name: &str,
    param: &str,
) -> Result<crate::math::CMatrix, (&'static str, String)> {
    let m = v
        .as_cmatrix()
        .map_err(|e| ("INVALID_ARG", format!("{}: {}", param, e)))?;
    let (min_r, max_r, min_c, max_c) = matrix_bounds_for(op_name, param);
    if m.rows < min_r || m.rows > max_r || m.cols < min_c || m.cols > max_c {
        return Err((
            "INVALID_ARG",
            format!(
                "{}: complex matrix dimensions {}x{} outside schema bounds (rows {}..={}, cols {}..={})",
                param, m.rows, m.cols, min_r, max_r, min_c, max_c
            ),
        ));
    }
    Ok(m)
}

fn maybe_write_svg(
    args: &Json,
    key: &str,
    content: &str,
    allow_fs_writes: bool,
) -> Result<bool, (&'static str, String)> {
    match args.get(key) {
        None | Some(Json::Null) => Ok(false),
        Some(v) => {
            let path = v
                .as_str()
                .ok_or_else(|| ("INVALID_ARG", format!("Parameter '{}' must be a string path", key)))?;
            if !allow_fs_writes {
                return Err((
                    "FS_WRITE_DISABLED",
                    format!("Filesystem write via '{}' is disabled in sandboxed/service mode", key),
                ));
            }
            std::fs::write(path, content).map_err(|e| ("IO_ERROR", e.to_string()))?;
            Ok(true)
        }
    }
}

fn dispatch_op_inner(
    op_name: &str,
    args: &Json,
    allow_fs_writes: bool,
    retained_bytes_hint: usize,
) -> Result<Json, (&'static str, String)> {
    let key = op_name.trim().to_ascii_lowercase();
    match key.as_str() {
        "synthesizentf" | "synthesize_ntf" => {
            let order = opt_usize(args, "order", 3)?;
            check_order(order)?;
            let osr = opt_f64(args, "osr", 64.0)?;
            let h_inf = opt_f64_alias(args, "H_inf", "h_inf", 1.5)?;
            let f0 = opt_f64(args, "f0", 0.0)?;
            let opt = match args.get("opt") {
                None | Some(Json::Null) => NtfOpt::None,
                Some(Json::Arr(_)) => {
                    let zs = args.get("opt").unwrap().as_c64_vec().map_err(|e| ("INVALID_ARG", e))?;
                    NtfOpt::CustomZ(zs)
                }
                Some(v) => {
                    let code = v.as_usize().ok_or(("INVALID_ARG", "'opt' must be non-negative integer or array of zeros".into()))?;
                    NtfOpt::from_int(code)
                }
            };
            let ntf = synthesize_ntf(order, osr, opt, h_inf, f0).map_err(|e| ("SYNTHESIS_ERROR", e))?;
            let (f1, f2) = ds_f1f2(osr, f0, false);
            let h_inf_ach = ntf.h_inf(false);
            let l1 = ntf_l1_norm(&ntf, 100);
            let ib_db = dbv(rms_gain(&ntf, f1, f2, 128));
            let mut out = BTreeMap::new();
            out.insert("ntf".into(), Json::try_from_zpk(&ntf, "ntf").map_err(|e| ("NUMERICAL_ERROR", e))?);
            out.insert("h_inf_achieved".into(), Json::try_from_f64(h_inf_ach, "h_inf_achieved").map_err(|e| ("NUMERICAL_ERROR", e))?);
            out.insert("ntf_l1_norm".into(), Json::try_from_f64(l1, "ntf_l1_norm").map_err(|e| ("NUMERICAL_ERROR", e))?);
            out.insert("inband_rms_gain_db".into(), Json::try_from_f64(ib_db, "inband_rms_gain_db").map_err(|e| ("NUMERICAL_ERROR", e))?);
            Ok(Json::Obj(out))
        }

        "synthesizentfbutterworth" | "synthesize_ntf_butterworth" => {
            let order = opt_usize(args, "order", 3)?;
            check_order(order)?;
            let osr = opt_f64(args, "osr", 64.0)?;
            let h_inf = opt_f64_alias(args, "H_inf", "h_inf", 1.5)?;
            let f0 = opt_f64(args, "f0", 0.0)?;
            let opt = NtfOpt::from_int(opt_usize(args, "opt", 0)?);
            let ntf = synthesize_ntf_butterworth(order, osr, opt, h_inf, f0)
                .map_err(|e| ("SYNTHESIS_ERROR", e))?;
            let mut out = BTreeMap::new();
            out.insert("ntf".into(), Json::from_zpk(&ntf));
            out.insert("h_inf_achieved".into(), Json::try_from_f64(ntf.h_inf(false), "h_inf_achieved").map_err(|e| ("NUMERICAL_ERROR", e))?);
            Ok(Json::Obj(out))
        }

        "synthesizechebyshevntf" | "synthesize_chebyshev_ntf" => {
            let order = opt_usize(args, "order", 3)?;
            check_order(order)?;
            let osr = opt_f64(args, "osr", 64.0)?;
            let opt = opt_usize(args, "opt", 1)?;
            let h_inf = opt_f64_alias(args, "H_inf", "h_inf", 1.5)?;
            let f0 = opt_f64(args, "f0", 0.0)?;
            let ntf = synthesize_chebyshev_ntf(order, osr, opt, h_inf, f0)
                .map_err(|e| ("SYNTHESIS_ERROR", e))?;
            let mut out = BTreeMap::new();
            out.insert("ntf".into(), Json::from_zpk(&ntf));
            out.insert("h_inf_achieved".into(), Json::try_from_f64(ntf.h_inf(false), "h_inf_achieved").map_err(|e| ("NUMERICAL_ERROR", e))?);
            Ok(Json::Obj(out))
        }

        "synthesizeqntf" | "synthesize_qntf" => {
            let order = opt_usize(args, "order", 4)?;
            check_order(order)?;
            let osr = opt_f64(args, "osr", 64.0)?;
            let f0 = opt_f64(args, "f0", 0.0625)?;
            let ng = opt_f64_alias(args, "NG", "ng", -60.0)?;
            let ing = opt_f64_alias(args, "ING", "ing", -20.0)?;
            let n_im = opt_usize(args, "n_im", order / 2)?;
            let qntf = synthesize_qntf(order, osr, f0, ng, ing, n_im)
                .map_err(|e| ("SYNTHESIS_ERROR", e))?;
            let mut out = BTreeMap::new();
            out.insert("ntf".into(), Json::from_zpk(&qntf));
            out.insert("h_inf_achieved".into(), Json::try_from_f64(qntf.h_inf(true), "h_inf_achieved").map_err(|e| ("NUMERICAL_ERROR", e))?);
            Ok(Json::Obj(out))
        }

        "clans" | "clans5" | "clans6" => {
            let order = opt_usize(args, "order", 4)?;
            check_order(order)?;
            let osr = opt_f64(args, "osr", 64.0)?;
            let q = opt_f64_alias(args, "Q", "q", 5.0)?;
            let rmax = opt_f64(args, "rmax", 0.95)?;
            let opt = opt_usize(args, "opt", 0)?;
            let ntf = clans(order, osr, q, rmax, opt).map_err(|e| ("SYNTHESIS_ERROR", e))?;
            let (l1, tail) = ntf_l1_norm_with_tail(&ntf, 150);
            let mut out = BTreeMap::new();
            out.insert("ntf".into(), Json::try_from_zpk(&ntf, "ntf").map_err(|e| ("NUMERICAL_ERROR", e))?);
            out.insert("ntf_l1_excess".into(), Json::try_from_f64(l1 - 1.0, "ntf_l1_excess").map_err(|e| ("NUMERICAL_ERROR", e))?);
            out.insert("tail_bound".into(), Json::try_from_f64(tail, "tail_bound").map_err(|e| ("NUMERICAL_ERROR", e))?);
            out.insert("h_inf_achieved".into(), Json::try_from_f64(ntf.h_inf(false), "h_inf_achieved").map_err(|e| ("NUMERICAL_ERROR", e))?);
            Ok(Json::Obj(out))
        }

        "ds_optzeros" => {
            let n = args
                .get("n")
                .ok_or(("MISSING_ARG", "Required 'n'".into()))?
                .as_usize()
                .ok_or(("INVALID_ARG", "'n' must be a non-negative integer".into()))?;
            check_order(n)?;
            let opt = opt_usize(args, "opt", 1)?;
            if opt > 2 {
                return Err(("INVALID_ARG", format!("ds_optzeros: opt must be 0, 1, or 2, got {}", opt)));
            }
            let zeros = ds_optzeros(n, opt);
            let mut out = BTreeMap::new();
            out.insert("zeros".into(), Json::from_f64_vec(&zeros));
            Ok(Json::Obj(out))
        }

        "realizentf" | "realize_ntf" => {
            let ntf = parse_zpk_bounded(args.get("ntf").ok_or(("MISSING_ARG", "Required 'ntf'".into()))?, "ntf")?;
            check_order(ntf.order())?;
            let form_s = opt_str(args, "form", "CRFB")?;
            let form = Topology::from_str(form_s).map_err(|e| ("INVALID_ARG", e))?;
            let stf = match args.get("stf") {
                Some(s) if !matches!(s, Json::Null) => Some(parse_zpk_bounded(s, "stf")?),
                _ => None,
            };
            let coeffs = realize_ntf(&ntf, form, stf.as_ref()).map_err(|e| ("REALIZATION_ERROR", e))?;
            let abcd = try_stuff_abcd(&coeffs.a, &coeffs.g, &coeffs.b, &coeffs.c, form)
                .map_err(|e| ("REALIZATION_ERROR", e))?;
            let mut out = BTreeMap::new();
            out.insert("form".into(), Json::Str(form.as_str().into()));
            out.insert("a".into(), Json::try_from_f64_vec(&coeffs.a, "a").map_err(|e| ("NUMERICAL_ERROR", e))?);
            out.insert("g".into(), Json::try_from_f64_vec(&coeffs.g, "g").map_err(|e| ("NUMERICAL_ERROR", e))?);
            out.insert("b".into(), Json::try_from_f64_vec(&coeffs.b, "b").map_err(|e| ("NUMERICAL_ERROR", e))?);
            out.insert("c".into(), Json::try_from_f64_vec(&coeffs.c, "c").map_err(|e| ("NUMERICAL_ERROR", e))?);
            out.insert("ABCD".into(), Json::try_from_matrix(&abcd, "ABCD").map_err(|e| ("NUMERICAL_ERROR", e))?);
            if let Some(res) = coeffs.fit_residual {
                out.insert("fit_residual".into(), Json::try_from_f64(res, "fit_residual").map_err(|e| ("NUMERICAL_ERROR", e))?);
            }
            if let Some(err) = coeffs.ntf_max_err {
                out.insert("ntf_max_err".into(), Json::try_from_f64(err, "ntf_max_err").map_err(|e| ("NUMERICAL_ERROR", e))?);
            }
            if let Some(eff_err) = coeffs.effective_ntf_max_err {
                out.insert("effective_ntf_max_err".into(), Json::try_from_f64(eff_err, "effective_ntf_max_err").map_err(|e| ("NUMERICAL_ERROR", e))?);
            }
            out.insert("zeros_shifted".into(), Json::Bool(coeffs.zeros_shifted));
            if let Some(spread) = coeffs.coeff_spread {
                out.insert("coeff_spread".into(), Json::try_from_f64(spread, "coeff_spread").map_err(|e| ("NUMERICAL_ERROR", e))?);
            }
            if let Some(tier) = coeffs.accuracy_tier {
                out.insert("accuracy_tier".into(), Json::Str(tier.into()));
            }
            if let Some(eff_tier) = coeffs.effective_accuracy_tier {
                out.insert("effective_accuracy_tier".into(), Json::Str(eff_tier.into()));
            }
            if let Some(ref ach) = coeffs.achieved_ntf {
                out.insert("achieved_ntf".into(), Json::try_from_zpk(ach, "achieved_ntf").map_err(|e| ("NUMERICAL_ERROR", e))?);
            }
            if !coeffs.warnings.is_empty() {
                out.insert(
                    "warnings".into(),
                    Json::Arr(coeffs.warnings.iter().map(|w| Json::Str(w.clone())).collect()),
                );
            }
            Ok(Json::Obj(out))
        }

        "stuffabcd" | "stuff_abcd" => {
            let a = args.get("a").ok_or(("MISSING_ARG", "Required 'a'".into()))?.as_f64_vec().map_err(|e| ("INVALID_ARG", e))?;
            check_order(a.len())?;
            let g = match args.get("g") {
                None | Some(Json::Null) => Vec::new(),
                Some(v) => v.as_f64_vec().map_err(|e| ("INVALID_ARG", e))?,
            };
            let b = match args.get("b") {
                None | Some(Json::Null) => vec![1.0],
                Some(v) => v.as_f64_vec().map_err(|e| ("INVALID_ARG", e))?,
            };
            let c = match args.get("c") {
                None | Some(Json::Null) => vec![1.0; a.len()],
                Some(v) => v.as_f64_vec().map_err(|e| ("INVALID_ARG", e))?,
            };
            let form = Topology::from_str(opt_str(args, "form", "CRFB")?).map_err(|e| ("INVALID_ARG", e))?;
            let abcd = try_stuff_abcd(&a, &g, &b, &c, form).map_err(|e| {
                if e.starts_with("NumericalOverflow") {
                    ("NUMERICAL_OVERFLOW", e)
                } else {
                    ("INVALID_ARG", e)
                }
            })?;
            let mut out = BTreeMap::new();
            out.insert("ABCD".into(), Json::try_from_matrix(&abcd, "ABCD").map_err(|e| ("NUMERICAL_OVERFLOW", e))?);
            Ok(Json::Obj(out))
        }

        "mapabcd" | "map_abcd" => {
            let abcd = parse_abcd_for_op(args.get("ABCD").or_else(|| args.get("abcd")).ok_or(("MISSING_ARG", "Required 'ABCD'".into()))?, "mapABCD", "ABCD")?;
            let form = Topology::from_str(opt_str(args, "form", "CRFB")?).map_err(|e| ("INVALID_ARG", e))?;
            let coeffs = map_abcd(&abcd, form).map_err(|e| ("MAP_ERROR", e))?;
            check_order(coeffs.a.len())?;
            let mut out = BTreeMap::new();
            out.insert("a".into(), Json::try_from_f64_vec(&coeffs.a, "a").map_err(|e| ("NUMERICAL_OVERFLOW", e))?);
            out.insert("g".into(), Json::try_from_f64_vec(&coeffs.g, "g").map_err(|e| ("NUMERICAL_OVERFLOW", e))?);
            out.insert("b".into(), Json::try_from_f64_vec(&coeffs.b, "b").map_err(|e| ("NUMERICAL_OVERFLOW", e))?);
            out.insert("c".into(), Json::try_from_f64_vec(&coeffs.c, "c").map_err(|e| ("NUMERICAL_OVERFLOW", e))?);
            Ok(Json::Obj(out))
        }

        "scaleabcd" | "scale_abcd" => {
            let abcd = parse_abcd_for_op(args.get("ABCD").or_else(|| args.get("abcd")).ok_or(("MISSING_ARG", "Required 'ABCD'".into()))?, "scaleABCD", "ABCD")?;
            let nlev = opt_usize(args, "nlev", 2)?;
            check_nlev(nlev)?;
            let f = opt_f64(args, "f", 0.0)?;
            let xlim = match args.get("xlim") {
                None | Some(Json::Null) => vec![1.0],
                Some(v) if v.as_f64().is_some() => vec![v.as_f64().unwrap()],
                Some(Json::Arr(_)) => args.get("xlim").unwrap().as_f64_vec().map_err(|e| ("INVALID_ARG", e))?,
                _ => return Err(("INVALID_ARG", "'xlim' must be a positive number or array".into())),
            };
            let ymax = match args.get("ymax") {
                None | Some(Json::Null) => None,
                Some(v) => Some(v.as_f64().ok_or(("INVALID_ARG", "'ymax' must be a finite number".into()))?),
            };
            let umax = match args.get("umax") {
                None | Some(Json::Null) => None,
                Some(v) => Some(v.as_f64().ok_or(("INVALID_ARG", "'umax' must be a finite number".into()))?),
            };
            let n_sim = opt_usize_alias(args, "N_sim", "n_sim", 16384)?;
            if n_sim > MAX_SAMPLES {
                return Err(("INVALID_ARG", format!("N_sim {} exceeds cap {}", n_sim, MAX_SAMPLES)));
            }
            let n_st = abcd.rows.saturating_sub(1).max(1);
            if n_sim
                .checked_mul(6)
                .and_then(|s| s.checked_mul(n_st * n_st))
                .map_or(true, |w| w > 8 * MAX_WORK_BUDGET)
            {
                return Err((
                    "INVALID_ARG",
                    format!("scaleABCD: 6 * N_sim * n_states^2 ({} * {}) exceeds work budget", 6 * n_sim, n_st * n_st),
                ));
            }
            let sc = scale_abcd(&abcd, nlev, f, &xlim, ymax, umax, n_sim)
                .map_err(|e| ("SCALE_ERROR", e))?;
            let mut out = BTreeMap::new();
            out.insert("ABCD".into(), Json::try_from_matrix(&sc.abcd_scaled, "ABCD").map_err(|e| ("NUMERICAL_ERROR", e))?);
            out.insert("umax".into(), Json::try_from_f64(sc.umax, "umax").map_err(|e| ("NUMERICAL_ERROR", e))?);
            out.insert("scale_diag".into(), Json::try_from_f64_vec(&sc.s_diag, "scale_diag").map_err(|e| ("NUMERICAL_ERROR", e))?);
            out.insert("xmax_before".into(), Json::try_from_f64_vec(&sc.xmax_before, "xmax_before").map_err(|e| ("NUMERICAL_ERROR", e))?);
            out.insert("xmax_after".into(), Json::try_from_f64_vec(&sc.xmax_after, "xmax_after").map_err(|e| ("NUMERICAL_ERROR", e))?);
            out.insert("valid_trials".into(), Json::from_usize(sc.valid_trials));
            out.insert("trial_amplitudes".into(), Json::try_from_f64_vec(&sc.trial_amplitudes, "trial_amplitudes").map_err(|e| ("NUMERICAL_ERROR", e))?);
            out.insert(
                "rejected_amplitudes".into(),
                Json::Arr(
                    sc.rejected_amplitudes
                        .iter()
                        .map(|(amp, reason)| {
                            let mut m = BTreeMap::new();
                            m.insert("amp".into(), Json::from_f64(*amp));
                            m.insert("reason".into(), Json::Str(reason.clone()));
                            Json::Obj(m)
                        })
                        .collect(),
                ),
            );
            Ok(Json::Obj(out))
        }

        "calculatetf" | "calculate_tf" => {
            let abcd = parse_abcd_for_op(args.get("ABCD").or_else(|| args.get("abcd")).ok_or(("MISSING_ARG", "Required 'ABCD'".into()))?, "calculateTF", "ABCD")?;
            let k = opt_f64(args, "k", 1.0)?;
            let (ntf, stf) = try_calculate_tf(&abcd, k).map_err(|e| ("TF_ERROR", e))?;
            let mut out = BTreeMap::new();
            out.insert("ntf".into(), Json::try_from_zpk(&ntf, "ntf").map_err(|e| ("NUMERICAL_ERROR", e))?);
            out.insert("stf".into(), Json::try_from_zpk(&stf, "stf").map_err(|e| ("NUMERICAL_ERROR", e))?);
            Ok(Json::Obj(out))
        }

        "calculateqtf" | "calculate_qtf" => {
            let q_arg = args.get("ABCDq").or_else(|| args.get("abcdq"));
            let r_arg = args.get("ABCDr").or_else(|| args.get("abcdr")).or_else(|| args.get("ABCD"));
            if q_arg.is_some() && r_arg.is_some() {
                return Err(("INVALID_ARG", "Pass either 'ABCDq' or 'ABCDr' (not both)".into()));
            }
            let qtfs = if let Some(q_j) = q_arg {
                let abcd_q = parse_cabcd_for_op(q_j, "calculateQTF", "ABCDq")?;
                let k = opt_f64(args, "k", 1.0)?;
                try_calculate_qtf_complex(&abcd_q, k).map_err(|e| ("TF_ERROR", e))?
            } else if let Some(r_j) = r_arg {
                let abcd_r = parse_abcd_for_op(r_j, "calculateQTF", "ABCDr")?;
                let kr = opt_f64(args, "kr", opt_f64(args, "k", 1.0)?)?;
                let ki = opt_f64(args, "ki", opt_f64(args, "k", 1.0)?)?;
                try_calculate_qtf_real(&abcd_r, kr, ki).map_err(|e| ("TF_ERROR", e))?
            } else {
                return Err(("MISSING_ARG", "Required 'ABCDq' (complex) or 'ABCDr' (real)".into()));
            };
            let mut out = BTreeMap::new();
            out.insert("ntf".into(), Json::try_from_zpk(&qtfs.ntf, "ntf").map_err(|e| ("NUMERICAL_ERROR", e))?);
            out.insert("stf".into(), Json::try_from_zpk(&qtfs.stf, "stf").map_err(|e| ("NUMERICAL_ERROR", e))?);
            out.insert("intf".into(), Json::try_from_zpk(&qtfs.intf, "intf").map_err(|e| ("NUMERICAL_ERROR", e))?);
            out.insert("istf".into(), Json::try_from_zpk(&qtfs.istf, "istf").map_err(|e| ("NUMERICAL_ERROR", e))?);
            Ok(Json::Obj(out))
        }

        "partitionabcd" | "partition_abcd" => {
            let abcd = parse_abcd_for_op(args.get("ABCD").or_else(|| args.get("abcd")).ok_or(("MISSING_ARG", "Required 'ABCD'".into()))?, "partitionABCD", "ABCD")?;
            let m = opt_usize(args, "m", 2)?;
            let (a, b, c, d) = try_partition_abcd(&abcd, m).map_err(|e| ("INVALID_ARG", e))?;
            let mut out = BTreeMap::new();
            out.insert("A".into(), Json::try_from_matrix(&a, "A").map_err(|e| ("NUMERICAL_ERROR", e))?);
            out.insert("B".into(), Json::try_from_matrix(&b, "B").map_err(|e| ("NUMERICAL_ERROR", e))?);
            out.insert("C".into(), Json::try_from_matrix(&c, "C").map_err(|e| ("NUMERICAL_ERROR", e))?);
            out.insert("D".into(), Json::try_from_matrix(&d, "D").map_err(|e| ("NUMERICAL_ERROR", e))?);
            Ok(Json::Obj(out))
        }

        "realizeqntf" | "realize_qntf" => {
            let ntf = parse_zpk_bounded(args.get("ntf").ok_or(("MISSING_ARG", "Required 'ntf'".into()))?, "ntf")?;
            check_order(ntf.order())?;
            let form = opt_str(args, "form", "FB")?;
            let qr = realize_qntf(&ntf, form).map_err(|e| ("REALIZATION_ERROR", e))?;
            let qtfs = try_calculate_qtf_complex(&qr.abcd_q, 1.0).map_err(|e| ("TF_ERROR", e))?;
            let mut out = BTreeMap::new();
            out.insert("ABCDq".into(), Json::try_from_cmatrix(&qr.abcd_q, "ABCDq").map_err(|e| ("NUMERICAL_ERROR", e))?);
            out.insert("ABCDr".into(), Json::try_from_matrix(&qr.abcd_r, "ABCDr").map_err(|e| ("NUMERICAL_ERROR", e))?);
            out.insert("a".into(), Json::try_from_c64_vec(&qr.a, "a").map_err(|e| ("NUMERICAL_ERROR", e))?);
            out.insert("g".into(), Json::try_from_c64_vec(&qr.g, "g").map_err(|e| ("NUMERICAL_ERROR", e))?);
            out.insert("achieved_ntf".into(), Json::try_from_zpk(&qtfs.ntf, "achieved_ntf").map_err(|e| ("NUMERICAL_ERROR", e))?);
            out.insert("ntf_max_err".into(), Json::try_from_f64(qr.ntf_max_err, "ntf_max_err").map_err(|e| ("NUMERICAL_ERROR", e))?);
            Ok(Json::Obj(out))
        }

        "realizentf_ct" | "realize_ntf_ct" => {
            let ntf = parse_zpk_bounded(args.get("ntf").ok_or(("MISSING_ARG", "Required 'ntf'".into()))?, "ntf")?;
            check_order(ntf.order())?;
            let form = CtTopology::from_str(opt_str(args, "form", "FB")?).map_err(|e| ("INVALID_ARG", e))?;
            let tdac = parse_tdac_strict(args)?;
            let ct = realize_ntf_ct(&ntf, form, tdac).map_err(|e| ("CT_ERROR", e))?;
            let mut out = BTreeMap::new();
            out.insert("ABCDc".into(), Json::try_from_matrix(&ct.abcd_c, "ABCDc").map_err(|e| ("NUMERICAL_ERROR", e))?);
            out.insert("ABCDd".into(), Json::try_from_matrix(&ct.abcd_d, "ABCDd").map_err(|e| ("NUMERICAL_ERROR", e))?);
            out.insert("coeffs".into(), Json::try_from_f64_vec(&ct.coeffs, "coeffs").map_err(|e| ("NUMERICAL_ERROR", e))?);
            out.insert("eld_direct_gain".into(), Json::try_from_f64(ct.eld_direct_gain, "eld_direct_gain").map_err(|e| ("NUMERICAL_ERROR", e))?);
            out.insert("tdac2".into(), Json::Arr(ct.tdac2.iter().map(|&(a, b)| Json::from_f64_vec(&[a, b])).collect()));
            out.insert("fit_residual".into(), Json::try_from_f64(ct.fit_residual, "fit_residual").map_err(|e| ("NUMERICAL_ERROR", e))?);
            out.insert("ntf_max_err".into(), Json::try_from_f64(ct.ntf_max_err, "ntf_max_err").map_err(|e| ("NUMERICAL_ERROR", e))?);
            out.insert("achieved_ntf".into(), Json::try_from_zpk(&ct.achieved_ntf, "achieved_ntf").map_err(|e| ("NUMERICAL_ERROR", e))?);
            out.insert("achieved_stf".into(), Json::try_from_zpk(&ct.achieved_stf, "achieved_stf").map_err(|e| ("NUMERICAL_ERROR", e))?);
            Ok(Json::Obj(out))
        }

        "mapctod" | "map_c_to_d" => {
            let abcd_c = parse_abcd_for_op(args.get("ABCDc").or_else(|| args.get("abcdc")).ok_or(("MISSING_ARG", "Required 'ABCDc'".into()))?, "mapCtoD", "ABCDc")?;
            let tdac = match args.get("tdac") {
                None | Some(Json::Null) => vec![(0.0, 1.0)],
                Some(v) => {
                    let arr = v.as_arr().ok_or(("INVALID_ARG", "'tdac' must be [t1, t2] or [[t1, t2], ...]".into()))?;
                    if arr.is_empty() || arr.len() > 32 {
                        return Err(("INVALID_ARG", "'tdac' length must be in 1..=32".into()));
                    }
                    if arr[0].as_arr().is_some() {
                        let mut out = Vec::with_capacity(arr.len());
                        for pair in arr {
                            let pv = pair.as_f64_vec().map_err(|e| ("INVALID_ARG", e))?;
                            if pv.len() != 2 {
                                return Err(("INVALID_ARG", "Each tdac entry must be [t1, t2]".into()));
                            }
                            out.push((pv[0], pv[1]));
                        }
                        out
                    } else {
                        vec![parse_tdac_strict(args)?]
                    }
                }
            };
            let mapped = map_c_to_d(&abcd_c, &tdac).map_err(|e| ("CT_ERROR", e))?;
            let mut out = BTreeMap::new();
            out.insert("ABCD".into(), Json::try_from_matrix(&mapped.abcd_d, "ABCD").map_err(|e| ("NUMERICAL_OVERFLOW", e))?);
            out.insert("extra_states".into(), Json::from_usize(mapped.extra_states));
            Ok(Json::Obj(out))
        }

        "pulse" => {
            let abcd_c = parse_abcd_for_op(args.get("ABCDc").or_else(|| args.get("abcdc")).ok_or(("MISSING_ARG", "Required 'ABCDc'".into()))?, "pulse", "ABCDc")?;
            let tdac = parse_tdac_strict(args)?;
            let dt = opt_f64(args, "dt", 1.0)?;
            let n_samples = opt_usize(args, "n_samples", 12)?;
            if n_samples > MAX_SAMPLES {
                return Err(("INVALID_ARG", format!("n_samples {} exceeds cap {}", n_samples, MAX_SAMPLES)));
            }
            let (ac, bc, cc, dc) = try_partition_abcd(&abcd_c, 2).map_err(|e| ("INVALID_ARG", e))?;
            if cc.rows != 1 {
                return Err(("INVALID_ARG", "pulse requires single-output ABCDc".into()));
            }
            let tp = vec![(0.0, 1.0), tdac];
            let resp = try_pulse(&ac, &bc, &cc, &dc, &tp, dt, n_samples).map_err(|e| ("CT_ERROR", e))?;
            let y_u: Vec<f64> = resp.iter().map(|m| m[(0, 0)]).collect();
            let y_v: Vec<f64> = resp.iter().map(|m| m[(0, 1)]).collect();
            let mut out = BTreeMap::new();
            out.insert("y_u".into(), Json::try_from_f64_vec(&y_u, "y_u").map_err(|e| ("NUMERICAL_OVERFLOW", e))?);
            out.insert("y_v".into(), Json::try_from_f64_vec(&y_v, "y_v").map_err(|e| ("NUMERICAL_OVERFLOW", e))?);
            Ok(Json::Obj(out))
        }

        "designlcbp" | "design_lcbp" => {
            let n = opt_usize(args, "n", 3)?;
            check_order(2 * n)?;
            let osr = opt_f64(args, "osr", 64.0)?;
            let opt = opt_usize(args, "opt", 1)?;
            let h_inf = opt_f64_alias(args, "H_inf", "h_inf", 1.5)?;
            let f0 = opt_f64(args, "f0", 0.25)?;
            let tdac = parse_tdac_strict(args)?;
            let form = CtTopology::from_str(opt_str(args, "form", "FB")?).map_err(|e| ("INVALID_ARG", e))?;
            let d = design_lcbp(n, osr, opt, h_inf, f0, tdac, form).map_err(|e| ("CT_ERROR", e))?;
            let mut out = BTreeMap::new();
            out.insert("ABCDc".into(), Json::try_from_matrix(&d.abcd_c, "ABCDc").map_err(|e| ("NUMERICAL_ERROR", e))?);
            out.insert("ABCDd".into(), Json::try_from_matrix(&d.abcd_d, "ABCDd").map_err(|e| ("NUMERICAL_ERROR", e))?);
            out.insert("resonant_freqs".into(), Json::try_from_f64_vec(&d.resonant_freqs, "resonant_freqs").map_err(|e| ("NUMERICAL_ERROR", e))?);
            out.insert("ntf_achieved".into(), Json::try_from_zpk(&d.ntf_achieved, "ntf_achieved").map_err(|e| ("NUMERICAL_ERROR", e))?);
            out.insert("ntf_max_err".into(), Json::try_from_f64(d.ntf_max_err, "ntf_max_err").map_err(|e| ("NUMERICAL_ERROR", e))?);
            Ok(Json::Obj(out))
        }

        "simulatedsm" | "simulate_dsm" => {
            let u = args.get("u").ok_or(("MISSING_ARG", "Required 'u'".into()))?.as_f64_vec().map_err(|e| ("INVALID_ARG", e))?;
            if u.len() > MAX_SAMPLES {
                return Err(("INVALID_ARG", format!("u length {} exceeds cap {}", u.len(), MAX_SAMPLES)));
            }
            let nlev = opt_usize(args, "nlev", 2)?;
            check_nlev(nlev)?;
            let record_states = opt_bool(args, "record_states", false)?;
            let x0 = match args.get("x0") {
                None | Some(Json::Null) => None,
                Some(v) => Some(v.as_f64_vec().map_err(|e| ("INVALID_ARG", e))?),
            };
            let abcd_arg = args.get("ABCD").or_else(|| args.get("abcd"));
            let ntf_arg = args.get("ntf");
            if abcd_arg.is_some() && ntf_arg.is_some() {
                return Err(("INVALID_ARG", "Pass either 'ABCD' or 'ntf' (not both)".into()));
            }
            let sim = if let Some(abcd_j) = abcd_arg {
                let abcd = parse_abcd_for_op(abcd_j, "simulateDSM", "ABCD")?;
                let n_st = abcd.rows.saturating_sub(1).max(1);
                if (n_st * n_st)
                    .checked_mul(u.len())
                    .map_or(true, |w| w > 4 * MAX_WORK_BUDGET)
                {
                    return Err((
                        "INVALID_ARG",
                        format!(
                            "simulateDSM: dense ABCD state-update work n_states^2 * u.len() = {}^2 * {} exceeds budget {}",
                            n_st,
                            u.len(),
                            4 * MAX_WORK_BUDGET
                        ),
                    ));
                }
                try_simulate_dsm_abcd_opts(&u, &abcd, nlev, x0.as_deref(), record_states)
                    .map_err(|e| ("SIM_ERROR", e))?
            } else if let Some(ntf_j) = ntf_arg {
                let ntf = parse_zpk_bounded(ntf_j, "ntf")?;
                let order = ntf.order().max(1);
                if order.checked_mul(u.len()).map_or(true, |w| w > 2 * MAX_WORK_BUDGET) {
                    return Err(("INVALID_ARG", format!("simulateDSM: order * u.len() = {} * {} exceeds work budget", order, u.len())));
                }
                try_simulate_dsm_ntf_opts(&u, &ntf, nlev, x0.as_deref(), record_states)
                    .map_err(|e| ("SIM_ERROR", e))?
            } else {
                return Err(("MISSING_ARG", "Required either 'ABCD' or 'ntf'".into()));
            };
            // P1-20 & R3-05: inspect ALL states (xmax & x_final) as well as quantizer input y,
            // and reject IEEE-754 overflow (`NaN`/`Inf`) cleanly as NUMERICAL_OVERFLOW rather than
            // emitting untagged `null`s inside `v`, `y`, `xn`, `x_final`, or `xmax`!
            let state_limit = 1e6_f64;
            let within_limits = sim.y.iter().all(|v| v.is_finite() && v.abs() < state_limit)
                && sim.xmax.iter().all(|v| v.is_finite() && *v < state_limit)
                && sim.x_final.iter().all(|v| v.is_finite() && v.abs() < state_limit);
            let mut out = BTreeMap::new();
            out.insert("v".into(), Json::try_from_f64_vec(&sim.v, "v").map_err(|e| ("NUMERICAL_OVERFLOW", e))?);
            out.insert("xmax".into(), Json::try_from_f64_vec(&sim.xmax, "xmax").map_err(|e| ("NUMERICAL_OVERFLOW", e))?);
            out.insert("x_final".into(), Json::try_from_f64_vec(&sim.x_final, "x_final").map_err(|e| ("NUMERICAL_OVERFLOW", e))?);
            out.insert("simulation_within_limits".into(), Json::Bool(within_limits));
            out.insert("tested_horizon".into(), Json::from_usize(u.len()));
            if record_states {
                out.insert("y".into(), Json::try_from_f64_vec(&sim.y, "y").map_err(|e| ("NUMERICAL_OVERFLOW", e))?);
                let mut xn_json = Vec::with_capacity(sim.xn.len());
                for (ri, r) in sim.xn.iter().enumerate() {
                    xn_json.push(
                        Json::try_from_f64_vec(r, &format!("xn[{}]", ri))
                            .map_err(|e| ("NUMERICAL_OVERFLOW", e))?,
                    );
                }
                out.insert("xn".into(), Json::Arr(xn_json));
            }
            Ok(Json::Obj(out))
        }

        "simulatesnr" | "simulate_snr" => {
            let abcd_arg = args.get("ABCD").or_else(|| args.get("abcd"));
            let ntf_arg = args.get("ntf");
            if abcd_arg.is_some() && ntf_arg.is_some() {
                return Err(("INVALID_ARG", "Pass either 'ABCD' or 'ntf' (not both)".into()));
            }
            let (spec, step_cost) = if let Some(abcd_j) = abcd_arg {
                let m = parse_abcd_for_op(abcd_j, "simulateSNR", "ABCD")?;
                let n_st = m.rows.saturating_sub(1).max(1);
                (ModulatorSpec::Abcd(m), n_st * n_st)
            } else if let Some(ntf_j) = ntf_arg {
                let z = parse_zpk_bounded(ntf_j, "ntf")?;
                let ord = z.order().max(1);
                (ModulatorSpec::Ntf(z), ord)
            } else {
                let ntf = synthesize_ntf(3, 64.0, NtfOpt::Optimized, 1.5, 0.0)
                    .map_err(|e| ("SYNTHESIS_ERROR", e))?;
                (ModulatorSpec::Ntf(ntf), 3)
            };
            let osr = opt_f64(args, "osr", 64.0)?;
            let amp = match args.get("amp") {
                None | Some(Json::Null) => None,
                Some(v) => {
                    let av = v.as_f64_vec().map_err(|e| ("INVALID_ARG", e))?;
                    if av.is_empty() || av.len() > 256 {
                        return Err(("INVALID_ARG", format!("amp length {} must be in 1..=256", av.len())));
                    }
                    Some(av)
                }
            };
            let f0 = opt_f64(args, "f0", 0.0)?;
            let nlev = opt_usize(args, "nlev", 2)?;
            check_nlev(nlev)?;
            let f = match args.get("f") {
                None | Some(Json::Null) => None,
                Some(v) => Some(v.as_f64().ok_or(("INVALID_ARG", "'f' must be a finite number".into()))?),
            };
            let k = opt_usize(args, "k", 13)?;
            if k > MAX_FFT_K {
                return Err(("INVALID_ARG", format!("k={} exceeds cap {}", k, MAX_FFT_K)));
            }
            let n_amps = amp.as_ref().map(|a| a.len()).unwrap_or(22);
            let total_ops = (1usize << k).saturating_mul(n_amps);
            if total_ops > MAX_WORK_BUDGET || total_ops.saturating_mul(step_cost) > 8 * MAX_WORK_BUDGET {
                return Err(("INVALID_ARG", format!("Total SNR sweep work (2^{} * {} * step_cost {}) exceeds budget", k, n_amps, step_cost)));
            }
            let res = crate::simulation::try_simulate_snr_with_mem_hint(&spec, osr, amp.as_deref(), f0, nlev, f, k, retained_bytes_hint)
                .map_err(|e| ("SIM_ERROR", e))?;
            let point_status: Vec<Json> = res
                .snr
                .iter()
                .map(|v| Json::Str((if v.is_finite() { "ok" } else { "overload" }).into()))
                .collect();
            let all_overloaded = !res.peak_snr.is_finite();
            let mut out = BTreeMap::new();
            out.insert("snr".into(), Json::from_f64_vec(&res.snr));
            out.insert("point_status".into(), Json::Arr(point_status));
            out.insert("all_overloaded".into(), Json::Bool(all_overloaded));
            out.insert("amp".into(), Json::try_from_f64_vec(&res.amp, "amp").map_err(|e| ("NUMERICAL_ERROR", e))?);
            out.insert("peak_snr".into(), Json::from_f64(res.peak_snr));
            out.insert("peak_amp".into(), Json::from_f64(res.peak_amp));
            out.insert("enob".into(), Json::from_f64((res.peak_snr - 1.76) / 6.02));
            out.insert("test_freq".into(), Json::try_from_f64(res.test_freq, "test_freq").map_err(|e| ("NUMERICAL_ERROR", e))?);
            Ok(Json::Obj(out))
        }

        "predictsnr" | "predict_snr" => {
            let ntf = parse_zpk_bounded(args.get("ntf").ok_or(("MISSING_ARG", "Required 'ntf'".into()))?, "ntf")?;
            let osr = opt_f64(args, "osr", 64.0)?;
            let amp = match args.get("amp") {
                None | Some(Json::Null) => None,
                Some(v) => {
                    let av = v.as_f64_vec().map_err(|e| ("INVALID_ARG", e))?;
                    if av.is_empty() || av.len() > 256 {
                        return Err(("INVALID_ARG", format!("amp length {} must be in 1..=256", av.len())));
                    }
                    Some(av)
                }
            };
            let f0 = opt_f64(args, "f0", 0.0)?;
            let res = try_predict_snr(&ntf, osr, amp.as_deref(), f0).map_err(|e| ("SIM_ERROR", e))?;
            let point_status: Vec<Json> = res
                .snr
                .iter()
                .map(|v| Json::Str((if v.is_finite() { "ok" } else { "overload_or_no_solution" }).into()))
                .collect();
            let all_overloaded = !res.peak_snr.is_finite();
            let mut out = BTreeMap::new();
            out.insert("snr".into(), Json::from_f64_vec(&res.snr));
            out.insert("point_status".into(), Json::Arr(point_status));
            out.insert("all_overloaded".into(), Json::Bool(all_overloaded));
            out.insert("amp".into(), Json::try_from_f64_vec(&res.amp, "amp").map_err(|e| ("NUMERICAL_ERROR", e))?);
            out.insert("k0".into(), Json::from_f64_vec(&res.k0));
            out.insert("k1".into(), Json::from_f64_vec(&res.k1));
            out.insert("sigma_e2".into(), Json::from_f64_vec(&res.sigma_e2));
            out.insert("peak_snr".into(), Json::from_f64(res.peak_snr));
            out.insert("peak_amp".into(), Json::from_f64(res.peak_amp));
            Ok(Json::Obj(out))
        }

        "simulateqsnr" | "simulate_qsnr" => {
            let q_arg = args.get("ABCDq").or_else(|| args.get("abcdq"));
            let ntf_arg = args.get("ntf");
            if q_arg.is_some() && ntf_arg.is_some() {
                return Err(("INVALID_ARG", "Pass either 'ntf' or 'ABCDq' (not both)".into()));
            }
            let (spec, step_cost) = if let Some(q_j) = q_arg {
                let m = parse_cabcd_for_op(q_j, "simulateQSNR", "ABCDq")?;
                let n_st = m.rows.saturating_sub(1).max(1);
                (QModulatorSpec::Abcd(m), n_st * n_st)
            } else if let Some(ntf_j) = ntf_arg {
                let z = parse_zpk_bounded(ntf_j, "ntf")?;
                let ord = z.order().max(1);
                (QModulatorSpec::Ntf(z), ord)
            } else {
                return Err(("MISSING_ARG", "Required 'ntf' or 'ABCDq'".into()));
            };
            let osr = opt_f64(args, "osr", 64.0)?;
            let amp = match args.get("amp") {
                None | Some(Json::Null) => None,
                Some(v) => {
                    let av = v.as_f64_vec().map_err(|e| ("INVALID_ARG", e))?;
                    if av.is_empty() || av.len() > 256 {
                        return Err(("INVALID_ARG", format!("amp length {} must be in 1..=256", av.len())));
                    }
                    Some(av)
                }
            };
            let f0 = opt_f64(args, "f0", 0.0625)?;
            let nlev = opt_usize(args, "nlev", 2)?;
            check_nlev(nlev)?;
            let f_opt = match args.get("f") {
                None | Some(Json::Null) => None,
                Some(v) => Some(v.as_f64().ok_or(("INVALID_ARG", "'f' must be a finite number".into()))?),
            };
            let k = opt_usize(args, "k", 12)?;
            if k > MAX_FFT_K {
                return Err(("INVALID_ARG", format!("k={} exceeds cap {}", k, MAX_FFT_K)));
            }
            let n_amps = amp.as_ref().map(|a| a.len()).unwrap_or(22);
            let total_ops = (1usize << k).saturating_mul(n_amps);
            if total_ops > MAX_WORK_BUDGET || total_ops.saturating_mul(step_cost) > 8 * MAX_WORK_BUDGET {
                return Err(("INVALID_ARG", format!("Total QSNR sweep work (2^{} * {} * step_cost {}) exceeds budget", k, n_amps, step_cost)));
            }
            let res = crate::simulation::try_simulate_qsnr_with_mem_hint(&spec, osr, amp.as_deref(), f0, nlev, f_opt, k, retained_bytes_hint)
                .map_err(|e| ("SIM_ERROR", e))?;
            let point_status: Vec<Json> = res
                .snr
                .iter()
                .map(|v| Json::Str((if v.is_finite() { "ok" } else { "overload" }).into()))
                .collect();
            let all_overloaded = !res.peak_snr.is_finite();
            let mut out = BTreeMap::new();
            out.insert("snr".into(), Json::from_f64_vec(&res.snr));
            out.insert("point_status".into(), Json::Arr(point_status));
            out.insert("all_overloaded".into(), Json::Bool(all_overloaded));
            out.insert("amp".into(), Json::try_from_f64_vec(&res.amp, "amp").map_err(|e| ("NUMERICAL_ERROR", e))?);
            out.insert("peak_snr".into(), Json::from_f64(res.peak_snr));
            out.insert("peak_amp".into(), Json::from_f64(res.peak_amp));
            Ok(Json::Obj(out))
        }

        "calculatesnr" | "calculate_snr" => {
            let v = args.get("v").ok_or(("MISSING_ARG", "Required 'v'".into()))?.as_f64_vec().map_err(|e| ("INVALID_ARG", e))?;
            let n = v.len();
            if n < 16 || n > MAX_SAMPLES {
                return Err(("INVALID_ARG", format!("v length {} must be in 16..={}", n, MAX_SAMPLES)));
            }
            let osr = opt_f64(args, "osr", 64.0)?;
            let f0 = opt_f64(args, "f0", 0.0)?;
            let nsig = opt_usize(args, "nsig", 1)?;
            if !osr.is_finite() || osr <= 1.0 || !f0.is_finite() || f0 < 0.0 || f0 >= 0.5 {
                return Err(("INVALID_ARG", "Invalid osr (>1) or f0 ([0, 0.5))".into()));
            }
            let (f1, f2) = ds_f1f2(osr, f0, false);
            let f1_bin = ((f1 * (n as f64)).round() as usize).max(1);
            let f2_bin = ((f2 * (n as f64)).round() as usize).min(n / 2 - 1);
            if f2_bin <= f1_bin + 1 {
                return Err(("INVALID_ARG", "Signal band contains too few FFT bins for calculateSNR".into()));
            }
            let win = ds_hann(n);
            let w: Vec<f64> = v.iter().zip(win.iter()).map(|(&a, &b)| a * b).collect();
            let spec = fft_real(&w);
            let inband = &spec[f1_bin..=f2_bin];
            let sig_idx = match args.get("sig_bin") {
                None | Some(Json::Null) => inband
                    .iter()
                    .enumerate()
                    .max_by(|a, b| a.1.norm_sqr().partial_cmp(&b.1.norm_sqr()).unwrap_or(std::cmp::Ordering::Equal))
                    .map(|(i, _)| i)
                    .unwrap_or(0),
                Some(b_j) => {
                    let b = b_j.as_usize().ok_or(("INVALID_ARG", "'sig_bin' must be a non-negative integer".into()))?;
                    if b < f1_bin || b > f2_bin {
                        return Err(("INVALID_ARG", format!("sig_bin {} outside in-band range {}..={}", b, f1_bin, f2_bin)));
                    }
                    b - f1_bin
                }
            };
            let snr = calculate_snr(inband, sig_idx, nsig);
            let mut out = BTreeMap::new();
            out.insert("snr_db".into(), Json::from_f64(snr));
            out.insert("detected_sig_bin".into(), Json::from_usize(f1_bin + sig_idx));
            Ok(Json::Obj(out))
        }

        "evaltf" | "eval_tf" => {
            let tf = parse_zpk_bounded(args.get("tf").ok_or(("MISSING_ARG", "Required 'tf'".into()))?, "tf")?;
            let f = match args.get("f") {
                Some(fv) => fv.as_f64_vec().map_err(|e| ("INVALID_ARG", e))?,
                None => ds_freq(opt_f64(args, "osr", 64.0)?, opt_f64(args, "f0", 0.0)?, false),
            };
            if f.len() > MAX_GRID_POINTS {
                return Err(("INVALID_ARG", format!("evalTF: f length {} exceeds cap {}", f.len(), MAX_GRID_POINTS)));
            }
            let mut h_arr = Vec::with_capacity(f.len());
            let mut pole_flags = Vec::with_capacity(f.len());
            let mut mag_db = Vec::with_capacity(f.len());
            let mut statuses = Vec::with_capacity(f.len());
            for &fi in &f {
                let z = C64::cis(2.0 * PI * fi);
                let (v, is_exact_pole) = tf.eval_at_classified(z);
                if is_exact_pole {
                    h_arr.push(Json::Null);
                    pole_flags.push(Json::Bool(true));
                    mag_db.push(Json::Null);
                    statuses.push(Json::Str("pole".into()));
                } else if !v.is_finite() {
                    return Err((
                        "NUMERICAL_OVERFLOW",
                        format!("evalTF quotient overflowed IEEE-754 f64 at f={}", fi),
                    ));
                } else {
                    h_arr.push(Json::try_from_c64(v, "H").map_err(|e| ("NUMERICAL_OVERFLOW", e))?);
                    pole_flags.push(Json::Bool(false));
                    if v.re == 0.0 && v.im == 0.0 {
                        mag_db.push(Json::Null);
                        statuses.push(Json::Str("zero".into()));
                    } else {
                        let d = crate::lti::dbv_c64(v);
                        mag_db.push(Json::try_from_f64(d, "mag_db").map_err(|e| ("NUMERICAL_OVERFLOW", e))?);
                        statuses.push(Json::Str("finite".into()));
                    }
                }
            }
            let mut out = BTreeMap::new();
            out.insert("f".into(), Json::try_from_f64_vec(&f, "f").map_err(|e| ("INVALID_ARG", e))?);
            out.insert("H".into(), Json::Arr(h_arr));
            out.insert("mag_db".into(), Json::Arr(mag_db));
            out.insert("is_pole".into(), Json::Arr(pole_flags));
            out.insert("status".into(), Json::Arr(statuses));
            Ok(Json::Obj(out))
        }

        "impl1" | "imp_l1" => {
            let ntf = parse_zpk_bounded(args.get("ntf").ok_or(("MISSING_ARG", "Required 'ntf'".into()))?, "ntf")?;
            let n = opt_usize(args, "n", 10)?;
            if n == 0 || n > MAX_IMPULSE_N {
                return Err(("INVALID_ARG", format!("impL1: n={} must be in 1..={}", n, MAX_IMPULSE_N)));
            }
            crate::simulation::validate_real_zpk(&ntf, "impL1").map_err(|e| ("INVALID_ARG", e))?;
            let h = imp_l1(&ntf, n);
            let mut out = BTreeMap::new();
            out.insert("h".into(), Json::try_from_f64_vec(&h, "h").map_err(|e| ("NUMERICAL_OVERFLOW", e))?);
            out.insert("n".into(), Json::from_usize(n));
            Ok(Json::Obj(out))
        }

        "ntfl1norm" | "ntf_l1_norm" => {
            let ntf = parse_zpk_bounded(args.get("ntf").ok_or(("MISSING_ARG", "Required 'ntf'".into()))?, "ntf")?;
            let n = opt_usize(args, "n", 100)?;
            if n > MAX_IMPULSE_N {
                return Err(("INVALID_ARG", format!("ntfL1Norm: n={} exceeds {}", n, MAX_IMPULSE_N)));
            }
            let (l1, tail) = ntf_l1_norm_with_tail(&ntf, n);
            let mut out = BTreeMap::new();
            out.insert("l1_norm".into(), Json::try_from_f64(l1, "l1_norm").map_err(|e| ("NUMERICAL_ERROR", e))?);
            out.insert("tail_is_finite".into(), Json::Bool(tail.is_finite()));
            out.insert("tail_bound".into(), Json::from_f64(tail));
            out.insert("total_upper_bound".into(), Json::from_f64(l1 + tail));
            out.insert("excess".into(), Json::try_from_f64(l1 - 1.0, "excess").map_err(|e| ("NUMERICAL_ERROR", e))?);
            Ok(Json::Obj(out))
        }

        "rmsgain" | "rms_gain" => {
            let tf = parse_zpk_bounded(args.get("tf").ok_or(("MISSING_ARG", "Required 'tf'".into()))?, "tf")?;
            let f1 = opt_f64(args, "f1", 0.0)?;
            let f2 = opt_f64(args, "f2", 0.5 / 64.0)?;
            let n = opt_usize(args, "n", 100)?;
            if n < 2 || n > MAX_GRID_POINTS {
                return Err(("INVALID_ARG", format!("rmsGain: n={} must be in 2..={}", n, MAX_GRID_POINTS)));
            }
            let g = rms_gain(&tf, f1, f2, n);
            let mut out = BTreeMap::new();
            out.insert("rms_gain".into(), Json::try_from_f64(g, "rms_gain").map_err(|e| ("NUMERICAL_OVERFLOW", e))?);
            out.insert("rms_gain_is_zero".into(), Json::Bool(g == 0.0));
            let gdb = if g == 0.0 {
                Json::Null
            } else {
                Json::try_from_f64(dbv(g), "rms_gain_db").map_err(|e| ("NUMERICAL_OVERFLOW", e))?
            };
            out.insert("rms_gain_db".into(), gdb);
            Ok(Json::Obj(out))
        }

        "cancelpz" | "cancel_pz" => {
            let tf = parse_zpk_bounded(args.get("tf").ok_or(("MISSING_ARG", "Required 'tf'".into()))?, "tf")?;
            let tol = opt_f64(args, "tol", 1e-6)?;
            let c = cancel_pz(&tf, tol);
            Json::try_from_zpk(&c, "tf").map_err(|e| ("NUMERICAL_ERROR", e))
        }

        "simulatems" | "simulate_ms" => {
            let v = args.get("v").ok_or(("MISSING_ARG", "Required 'v'".into()))?.as_i32_vec().map_err(|e| ("INVALID_ARG", e))?;
            if v.len() > MAX_SAMPLES {
                return Err(("INVALID_ARG", format!("v length {} exceeds cap {}", v.len(), MAX_SAMPLES)));
            }
            let m = opt_usize_alias(args, "M", "m", 16)?;
            if m == 0 || m > MAX_DAC_ELEMENTS {
                return Err(("INVALID_ARG", format!("M must be in 1..={}", MAX_DAC_ELEMENTS)));
            }
            if m.checked_mul(v.len()).map_or(true, |w| w > MAX_WORK_BUDGET) {
                return Err(("INVALID_ARG", format!("M * v.len() = {} * {} exceeds work budget {}", m, v.len(), MAX_WORK_BUDGET)));
            }
            let mtf = match args.get("mtf") {
                Some(z) if !matches!(z, Json::Null) => Some(parse_zpk_bounded(z, "mtf")?),
                _ => None,
            };
            let d = opt_f64(args, "d", 0.0)?;
            let dw_nom: Option<Vec<usize>> = match args.get("dw") {
                None | Some(Json::Null) => None,
                Some(arr_j) => {
                    let arr = arr_j.as_arr().ok_or(("INVALID_ARG", "'dw' must be an array of positive integer nominal weights".into()))?;
                    let mut out = Vec::with_capacity(arr.len());
                    for item in arr {
                        let w = item.as_usize().ok_or(("INVALID_ARG", "'dw' nominal weights must be positive integers; pass physical float mismatch weights via 'elem_vals'".into()))?;
                        out.push(w);
                    }
                    if out.iter().any(|&w| w != 1) {
                        let w_sum: usize = out
                            .iter()
                            .try_fold(0usize, |acc, &w| acc.checked_add(w))
                            .ok_or(("INVALID_ARG", "simulateMS: 'dw' weight sum overflow".into()))?;
                        let dp_work = m
                            .checked_mul(w_sum.saturating_add(1))
                            .and_then(|cells| cells.checked_mul(v.len()))
                            .ok_or(("INVALID_ARG", "simulateMS: weighted DP work overflow".into()))?;
                        if dp_work > MAX_WORK_BUDGET {
                            return Err((
                                "INVALID_ARG",
                                format!(
                                    "simulateMS: weighted DAC DP work M*(W+1)*N = {}*{}*{} = {} exceeds budget {}",
                                    m,
                                    w_sum + 1,
                                    v.len(),
                                    dp_work,
                                    MAX_WORK_BUDGET
                                ),
                            ));
                        }
                    }
                    Some(out)
                }
            };
            let elem_vals = match args.get("elem_vals") {
                None | Some(Json::Null) => None,
                Some(ev) => Some(ev.as_f64_vec().map_err(|e| ("INVALID_ARG", e))?),
            };
            let seed = opt_usize(args, "seed", 42)? as u64;
            let res = crate::mismatch::try_simulate_ms_opts(
                &v,
                m,
                mtf.as_ref(),
                d,
                dw_nom.as_deref(),
                elem_vals.as_deref(),
                None,
                seed,
                false,
            )
            .map_err(|e| ("MISMATCH_ERROR", e))?;
            let mut out = BTreeMap::new();
            out.insert("sigma_se".into(), Json::try_from_f64(res.sigma_se, "sigma_se").map_err(|e| ("NUMERICAL_ERROR", e))?);
            out.insert("max_sx".into(), Json::try_from_f64(res.max_sx, "max_sx").map_err(|e| ("NUMERICAL_ERROR", e))?);
            out.insert("max_sy".into(), Json::try_from_f64(res.max_sy, "max_sy").map_err(|e| ("NUMERICAL_ERROR", e))?);
            out.insert("y_dac".into(), Json::try_from_f64_vec(&res.y_dac, "y_dac").map_err(|e| ("NUMERICAL_ERROR", e))?);
            Ok(Json::Obj(out))
        }

        "simulateesl" | "simulate_esl" => {
            let v = args.get("v").ok_or(("MISSING_ARG", "Required 'v'".into()))?.as_i32_vec().map_err(|e| ("INVALID_ARG", e))?;
            if v.len() > MAX_SAMPLES {
                return Err(("INVALID_ARG", format!("v length {} exceeds cap {}", v.len(), MAX_SAMPLES)));
            }
            let m = opt_usize_alias(args, "M", "m", 16)?;
            if m == 0 || m > MAX_DAC_ELEMENTS {
                return Err(("INVALID_ARG", format!("M must be in 1..={}", MAX_DAC_ELEMENTS)));
            }
            if m.checked_mul(v.len()).map_or(true, |w| w > MAX_WORK_BUDGET) {
                return Err(("INVALID_ARG", format!("M * v.len() = {} * {} exceeds work budget {}", m, v.len(), MAX_WORK_BUDGET)));
            }
            let mtf = match args.get("mtf") {
                Some(z) if !matches!(z, Json::Null) => Some(parse_zpk_bounded(z, "mtf")?),
                _ => None,
            };
            let elem_vals = match args.get("elem_vals").or_else(|| args.get("dw")) {
                None | Some(Json::Null) => None,
                Some(ev) => Some(ev.as_f64_vec().map_err(|e| ("INVALID_ARG", e))?),
            };
            let res = crate::mismatch::try_simulate_esl_opts(&v, mtf.as_ref(), m, elem_vals.as_deref(), None, false)
                .map_err(|e| ("MISMATCH_ERROR", e))?;
            let mut out = BTreeMap::new();
            out.insert("sigma_se".into(), Json::try_from_f64(res.sigma_se, "sigma_se").map_err(|e| ("NUMERICAL_ERROR", e))?);
            out.insert("max_sx".into(), Json::try_from_f64(res.max_sx, "max_sx").map_err(|e| ("NUMERICAL_ERROR", e))?);
            out.insert("max_sy".into(), Json::try_from_f64(res.max_sy, "max_sy").map_err(|e| ("NUMERICAL_ERROR", e))?);
            out.insert("y_dac".into(), Json::try_from_f64_vec(&res.y_dac, "y_dac").map_err(|e| ("NUMERICAL_ERROR", e))?);
            Ok(Json::Obj(out))
        }

        "simulatemxs" | "simulate_mxs" => {
            let v = args.get("v").ok_or(("MISSING_ARG", "Required 'v'".into()))?.as_i32_vec().map_err(|e| ("INVALID_ARG", e))?;
            if v.len() > MAX_SAMPLES {
                return Err(("INVALID_ARG", format!("v length {} exceeds cap {}", v.len(), MAX_SAMPLES)));
            }
            let m = opt_usize_alias(args, "M", "m", 16)?;
            if m == 0 || m > MAX_DAC_ELEMENTS {
                return Err(("INVALID_ARG", format!("M must be in 1..={}", MAX_DAC_ELEMENTS)));
            }
            if m.checked_mul(v.len()).map_or(true, |w| w > MAX_WORK_BUDGET) {
                return Err(("INVALID_ARG", format!("M * v.len() = {} * {} exceeds work budget {}", m, v.len(), MAX_WORK_BUDGET)));
            }
            let mtf = match args.get("mtf") {
                Some(z) if !matches!(z, Json::Null) => Some(parse_zpk_bounded(z, "mtf")?),
                _ => None,
            };
            let ttf = match args.get("ttf") {
                Some(z) if !matches!(z, Json::Null) => Some(parse_zpk_bounded(z, "ttf")?),
                _ => None,
            };
            let d = opt_f64(args, "d", 0.0)?;
            let elem_vals = match args.get("elem_vals").or_else(|| args.get("dw")) {
                None | Some(Json::Null) => None,
                Some(ev) => Some(ev.as_f64_vec().map_err(|e| ("INVALID_ARG", e))?),
            };
            let tw = opt_f64(args, "transition_weight", 0.5)?;
            let seed = opt_usize(args, "seed", 42)? as u64;
            let res = crate::mismatch::try_simulate_mxs_opts(&v, m, mtf.as_ref(), ttf.as_ref(), d, elem_vals.as_deref(), tw, seed, false)
                .map_err(|e| ("MISMATCH_ERROR", e))?;
            let mut out = BTreeMap::new();
            out.insert("transition_count".into(), Json::from_usize(res.transition_count));
            out.insert("transitions_per_sample".into(), Json::try_from_f64(res.transitions_per_sample, "transitions_per_sample").map_err(|e| ("NUMERICAL_ERROR", e))?);
            out.insert("sigma_se".into(), Json::try_from_f64(res.sigma_se, "sigma_se").map_err(|e| ("NUMERICAL_ERROR", e))?);
            out.insert("y_dac_mismatch".into(), Json::try_from_f64_vec(&res.y_dac_mismatch, "y_dac_mismatch").map_err(|e| ("NUMERICAL_ERROR", e))?);
            out.insert("y_dac_transition".into(), Json::try_from_f64_vec(&res.y_dac_transition, "y_dac_transition").map_err(|e| ("NUMERICAL_ERROR", e))?);
            Ok(Json::Obj(out))
        }

        "simulateqesl" | "simulate_qesl" => {
            let vr = args.get("v_re").ok_or(("MISSING_ARG", "Required 'v_re'".into()))?.as_i32_vec().map_err(|e| ("INVALID_ARG", e))?;
            let vi = args.get("v_im").ok_or(("MISSING_ARG", "Required 'v_im'".into()))?.as_i32_vec().map_err(|e| ("INVALID_ARG", e))?;
            if vr.len() > MAX_SAMPLES || vi.len() > MAX_SAMPLES {
                return Err(("INVALID_ARG", format!("v_re/v_im length exceeds cap {}", MAX_SAMPLES)));
            }
            let mtf = parse_zpk_bounded(args.get("mtf").ok_or(("MISSING_ARG", "Required 'mtf'".into()))?, "mtf")?;
            let m = opt_usize_alias(args, "M", "m", 16)?;
            if m == 0 || m > MAX_DAC_ELEMENTS {
                return Err(("INVALID_ARG", format!("M must be in 1..={}", MAX_DAC_ELEMENTS)));
            }
            if m.checked_mul(vr.len()).map_or(true, |w| w > MAX_WORK_BUDGET) {
                return Err(("INVALID_ARG", format!("M * v_re.len() exceeds work budget {}", MAX_WORK_BUDGET)));
            }
            let dw_r = match args.get("dw_re") {
                None | Some(Json::Null) => None,
                Some(v) => Some(v.as_f64_vec().map_err(|e| ("INVALID_ARG", e))?),
            };
            let dw_i = match args.get("dw_im") {
                None | Some(Json::Null) => None,
                Some(v) => Some(v.as_f64_vec().map_err(|e| ("INVALID_ARG", e))?),
            };
            let res = crate::mismatch::try_simulate_qesl_opts(&vr, &vi, m, &mtf, dw_r.as_deref(), dw_i.as_deref(), false)
                .map_err(|e| ("MISMATCH_ERROR", e))?;
            let mut out = BTreeMap::new();
            out.insert("y_dac".into(), Json::try_from_c64_vec(&res.y_dac, "y_dac").map_err(|e| ("NUMERICAL_ERROR", e))?);
            out.insert("sigma_se".into(), Json::try_from_f64(res.sigma_se, "sigma_se").map_err(|e| ("NUMERICAL_ERROR", e))?);
            Ok(Json::Obj(out))
        }

        "eslselect" | "esl_select" => {
            let sy = args.get("sy").ok_or(("MISSING_ARG", "Required 'sy'".into()))?.as_f64_vec().map_err(|e| ("INVALID_ARG", e))?;
            let v = opt_usize(args, "v", 0)?;
            if v > sy.len() {
                return Err(("INVALID_ARG", format!("ESLselect: v={} exceeds sy.len()={}", v, sy.len())));
            }
            let sel = esl_select(&sy, v);
            let mut out = BTreeMap::new();
            out.insert("sv".into(), Json::Arr(sel.iter().map(|&b| Json::from_i64(b as i64)).collect()));
            Ok(Json::Obj(out))
        }

        "designhbf" | "design_hbf" | "designhbf6" | "designhbf7" => {
            let fp = opt_f64(args, "fp", 0.2)?;
            let delta = opt_f64(args, "delta", 1e-5)?;
            let hbf = design_hbf(fp, delta).map_err(|e| ("FILTER_ERROR", e))?;
            let mut out = BTreeMap::new();
            out.insert("f1".into(), Json::from_f64_vec(&hbf.f1));
            out.insert("f2".into(), Json::from_f64_vec(&hbf.f2));
            out.insert("achieved_ripple".into(), Json::from_f64(hbf.achieved_ripple));
            out.insert("complexity".into(), Json::from_usize(hbf.complexity));
            out.insert("filter_order".into(), Json::from_usize(hbf.filter_order));
            out.insert("n1".into(), Json::from_usize(hbf.n1));
            out.insert("n2".into(), Json::from_usize(hbf.n2));
            Ok(Json::Obj(out))
        }

        "simulatehbf" | "simulate_hbf" => {
            let x = args.get("x").ok_or(("MISSING_ARG", "Required 'x'".into()))?.as_f64_vec().map_err(|e| ("INVALID_ARG", e))?;
            if x.len() > MAX_SAMPLES {
                return Err(("INVALID_ARG", format!("x length {} exceeds cap {}", x.len(), MAX_SAMPLES)));
            }
            let f1 = args.get("f1").ok_or(("MISSING_ARG", "Required 'f1'".into()))?.as_f64_vec().map_err(|e| ("INVALID_ARG", e))?;
            let f2 = args.get("f2").ok_or(("MISSING_ARG", "Required 'f2'".into()))?.as_f64_vec().map_err(|e| ("INVALID_ARG", e))?;
            if f1.len() > 16 || f2.len() > 128 {
                return Err(("INVALID_ARG", "simulateHBF: f1.len() <= 16 and f2.len() <= 128 required".into()));
            }
            let work = (2 * f1.len()).saturating_mul(f2.len()).saturating_mul(x.len());
            if work > 2 * MAX_WORK_BUDGET {
                return Err(("INVALID_ARG", format!("simulateHBF work {} exceeds budget", work)));
            }
            let mode = opt_usize(args, "mode", 0)?;
            let y = try_simulate_hbf(&x, &f1, &f2, mode).map_err(|e| {
                if e.starts_with("NumericalOverflow") {
                    ("NUMERICAL_OVERFLOW", e)
                } else {
                    ("FILTER_ERROR", e)
                }
            })?;
            let mut out = BTreeMap::new();
            out.insert("y".into(), Json::try_from_f64_vec(&y, "y").map_err(|e| ("NUMERICAL_OVERFLOW", e))?);
            Ok(Json::Obj(out))
        }

        "designpbf" | "design_pbf" => {
            let fp = opt_f64(args, "fp", 0.2)?;
            let delta = opt_f64(args, "delta", 1e-4)?;
            let h = design_pbf(fp, delta).map_err(|e| ("FILTER_ERROR", e))?;
            let mut out = BTreeMap::new();
            out.insert("h".into(), Json::try_from_f64_vec(&h, "h").map_err(|e| ("NUMERICAL_OVERFLOW", e))?);
            out.insert("taps".into(), Json::from_usize(h.len()));
            Ok(Json::Obj(out))
        }

        "zinc" => {
            let f = args.get("f").ok_or(("MISSING_ARG", "Required 'f'".into()))?.as_f64_vec().map_err(|e| ("INVALID_ARG", e))?;
            if f.len() > MAX_GRID_POINTS {
                return Err(("INVALID_ARG", format!("zinc: f length {} exceeds {}", f.len(), MAX_GRID_POINTS)));
            }
            let m = opt_usize(args, "m", 64)?;
            let n = opt_usize(args, "n", 1)?;
            if m == 0 || m > 1_000_000 || n > 64 {
                return Err(("INVALID_ARG", "zinc: expected m in 1..=1000000 and n in 0..=64".into()));
            }
            let mag = zinc(&f, m, n);
            let mut out = BTreeMap::new();
            out.insert("mag".into(), Json::try_from_f64_vec(&mag, "mag").map_err(|e| ("NUMERICAL_OVERFLOW", e))?);
            Ok(Json::Obj(out))
        }

        "find2dpis" | "find2d_pis" => {
            let abcd = parse_abcd_for_op(args.get("ABCD").or_else(|| args.get("abcd")).ok_or(("MISSING_ARG", "Required 'ABCD'".into()))?, "find2dPIS", "ABCD")?;
            let umax = opt_f64(args, "umax", 0.5)?;
            let nlev = opt_usize(args, "nlev", 2)?;
            check_nlev(nlev)?;
            let max_iter = opt_usize(args, "max_iter", 150)?;
            if max_iter > MAX_PIS_ITER {
                return Err(("INVALID_ARG", format!("max_iter {} exceeds cap {}", max_iter, MAX_PIS_ITER)));
            }
            let pis = find2d_pis(umax, &abcd, nlev, max_iter).map_err(|e| ("PIS_ERROR", e))?;
            let mut out = BTreeMap::new();
            out.insert("converged".into(), Json::Bool(pis.converged));
            out.insert("is_invariant".into(), Json::Bool(pis.verification.is_invariant));
            out.insert("certification".into(), Json::Str(pis.verification.certification.as_str().into()));
            out.insert("max_violation_known".into(), Json::Bool(pis.verification.max_violation.is_finite()));
            out.insert("max_violation".into(), Json::from_f64(pis.verification.max_violation));
            out.insert("area_2d".into(), Json::try_from_f64(pis.area_2d.unwrap_or(0.0), "area_2d").map_err(|e| ("NUMERICAL_ERROR", e))?);
            out.insert("vertices".into(), Json::Arr(pis.hull.vertices.iter().map(|v| Json::from_f64_vec(v)).collect()));
            Ok(Json::Obj(out))
        }

        "findpis" | "find_pis" => {
            let abcd = parse_abcd_for_op(args.get("ABCD").or_else(|| args.get("abcd")).ok_or(("MISSING_ARG", "Required 'ABCD'".into()))?, "findPIS", "ABCD")?;
            let umax = opt_f64(args, "umax", 0.5)?;
            let nlev = opt_usize(args, "nlev", 2)?;
            check_nlev(nlev)?;
            let max_iter = opt_usize(args, "max_iter", 100)?;
            if max_iter > MAX_PIS_ITER {
                return Err(("INVALID_ARG", format!("max_iter {} exceeds cap {}", max_iter, MAX_PIS_ITER)));
            }
            let pis = find_pis(umax, &abcd, nlev, max_iter).map_err(|e| ("PIS_ERROR", e))?;
            let mut out = BTreeMap::new();
            out.insert("converged".into(), Json::Bool(pis.converged));
            out.insert("is_invariant".into(), Json::Bool(pis.verification.is_invariant));
            out.insert("certification".into(), Json::Str(pis.verification.certification.as_str().into()));
            out.insert("max_violation_known".into(), Json::Bool(pis.verification.max_violation.is_finite()));
            out.insert("max_violation".into(), Json::from_f64(pis.verification.max_violation));
            out.insert("num_vertices".into(), Json::from_usize(pis.hull.vertices.len()));
            out.insert("vertices".into(), Json::Arr(pis.hull.vertices.iter().map(|v| Json::from_f64_vec(v)).collect()));
            out.insert(
                "state_bounds".into(),
                Json::Arr(pis.state_bounds.iter().map(|&(lo, hi)| Json::from_f64_vec(&[lo, hi])).collect()),
            );
            Ok(Json::Obj(out))
        }

        "hull2d" => {
            let pts_raw = args.get("pts").ok_or(("MISSING_ARG", "Required 'pts'".into()))?.as_matrix().map_err(|e| ("INVALID_ARG", e))?;
            if pts_raw.rows == 0 || pts_raw.cols != 2 || pts_raw.rows > 100_000 {
                return Err(("INVALID_ARG", format!("hull2d requires N x 2 matrix (N <= 100000), got {}x{}", pts_raw.rows, pts_raw.cols)));
            }
            let pts: Vec<Pt2> = (0..pts_raw.rows).map(|r| [pts_raw[(r, 0)], pts_raw[(r, 1)]]).collect();
            let h = hull2d(&pts);
            let mut out = BTreeMap::new();
            out.insert("hull".into(), Json::Arr(h.iter().map(|p| Json::from_f64_vec(p)).collect()));
            Ok(Json::Obj(out))
        }

        "qhull" => {
            let pts_raw = args.get("pts").ok_or(("MISSING_ARG", "Required 'pts'".into()))?.as_matrix().map_err(|e| ("INVALID_ARG", e))?;
            if pts_raw.rows == 0 || pts_raw.cols < 2 || pts_raw.cols > 3 {
                return Err((
                    "INVALID_ARG",
                    format!("qhull requires non-empty N x D matrix with exact hull dimension D in 2..=3, got {}x{}", pts_raw.rows, pts_raw.cols),
                ));
            }
            let pts: Vec<Vec<f64>> = pts_raw.to_rows();
            let h = crate::pos_inv_set::try_qhull(&pts).map_err(|e| ("QHULL_ERROR", e))?;
            let mut out = BTreeMap::new();
            out.insert("vertices".into(), Json::Arr(h.vertices.iter().map(|v| Json::from_f64_vec(v)).collect()));
            out.insert("normals".into(), Json::Arr(h.normals.iter().map(|v| Json::from_f64_vec(v)).collect()));
            out.insert("offsets".into(), Json::try_from_f64_vec(&h.offsets, "offsets").map_err(|e| ("NUMERICAL_ERROR", e))?);
            out.insert("max_input_violation".into(), Json::from_f64(h.max_input_violation));
            Ok(Json::Obj(out))
        }

        "bquantize" => {
            let x = args.get("x").ok_or(("MISSING_ARG", "Required 'x'".into()))?.as_f64_vec().map_err(|e| ("INVALID_ARG", e))?;
            if x.len() > MAX_SAMPLES {
                return Err(("INVALID_ARG", format!("bquantize: x length {} exceeds {}", x.len(), MAX_SAMPLES)));
            }
            let nsd = opt_usize(args, "nsd", 3)?;
            if nsd == 0 || nsd > crate::utils::MAX_CSD_NSD {
                return Err((
                    "INVALID_ARG",
                    format!("bquantize: nsd={} must be in 1..={}", nsd, crate::utils::MAX_CSD_NSD),
                ));
            }
            let abstol = opt_f64(args, "abstol", 1e-12)?;
            let reltol = opt_f64(args, "reltol", 1e-11)?;
            let q = bquantize(&x, nsd, abstol, reltol);
            let vals = bunquantize(&q);
            let mut out = BTreeMap::new();
            out.insert("values".into(), Json::try_from_f64_vec(&vals, "values").map_err(|e| ("NUMERICAL_ERROR", e))?);
            out.insert(
                "csd".into(),
                Json::Arr(
                    q.iter()
                        .map(|qi| {
                            Json::Arr(
                                qi.csd
                                    .iter()
                                    .map(|&(p, s)| Json::Arr(vec![Json::from_i64(p as i64), Json::from_i64(s as i64)]))
                                    .collect(),
                            )
                        })
                        .collect(),
                ),
            );
            Ok(Json::Obj(out))
        }

        "ds_quantize" => {
            let y = args.get("y").ok_or(("MISSING_ARG", "Required 'y'".into()))?.as_f64_vec().map_err(|e| ("INVALID_ARG", e))?;
            if y.len() > MAX_SAMPLES {
                return Err(("INVALID_ARG", format!("ds_quantize: y length {} exceeds {}", y.len(), MAX_SAMPLES)));
            }
            let n = opt_usize(args, "n", 2)?;
            if !(2..=65_536).contains(&n) {
                return Err(("INVALID_ARG", "ds_quantize: n must be in 2..=65536".into()));
            }
            let mut out = BTreeMap::new();
            out.insert("v".into(), Json::try_from_f64_vec(&ds_quantize(&y, n), "v").map_err(|e| ("NUMERICAL_ERROR", e))?);
            Ok(Json::Obj(out))
        }

        "ds_f1f2" => {
            let osr = opt_f64(args, "osr", 64.0)?;
            if osr <= 1.0 {
                return Err(("INVALID_ARG", "ds_f1f2: osr must be > 1".into()));
            }
            let f0 = opt_f64(args, "f0", 0.0)?;
            let cplx = opt_bool(args, "complex", false)?;
            let (f1, f2) = ds_f1f2(osr, f0, cplx);
            let mut out = BTreeMap::new();
            out.insert("f1".into(), Json::from_f64(f1));
            out.insert("f2".into(), Json::from_f64(f2));
            Ok(Json::Obj(out))
        }

        "ds_hann" => {
            let n = args
                .get("n")
                .ok_or(("MISSING_ARG", "Required 'n'".into()))?
                .as_usize()
                .ok_or(("INVALID_ARG", "'n' must be a non-negative integer".into()))?;
            if n > MAX_HANN_N {
                return Err(("INVALID_ARG", format!("ds_hann: n={} exceeds cap {}", n, MAX_HANN_N)));
            }
            let mut out = BTreeMap::new();
            out.insert("window".into(), Json::from_f64_vec(&ds_hann(n)));
            Ok(Json::Obj(out))
        }

        "ds_therm" => {
            let sv = args.get("sv").ok_or(("MISSING_ARG", "Required 'sv'".into()))?.as_i32_vec().map_err(|e| ("INVALID_ARG", e))?;
            if sv.len() > MAX_SAMPLES {
                return Err(("INVALID_ARG", format!("ds_therm: sv length {} exceeds {}", sv.len(), MAX_SAMPLES)));
            }
            let m = opt_usize_alias(args, "M", "m", 16)?;
            if m == 0 || m > MAX_DAC_ELEMENTS {
                return Err(("INVALID_ARG", format!("M must be in 1..={}", MAX_DAC_ELEMENTS)));
            }
            if m.checked_mul(sv.len()).map_or(true, |elems| elems > 16_000_000) {
                return Err(("INVALID_ARG", format!("ds_therm: M * sv.len() = {} * {} exceeds 16,000,000 element budget", m, sv.len())));
            }
            let mat = ds_therm(&sv, m);
            let mut out = BTreeMap::new();
            out.insert(
                "therm".into(),
                Json::Arr(
                    mat.iter()
                        .map(|r| Json::Arr(r.iter().map(|&b| Json::from_i64(b as i64)).collect()))
                        .collect(),
                ),
            );
            Ok(Json::Obj(out))
        }

        "db_convert" => {
            let x = args.get("x").ok_or(("MISSING_ARG", "Required 'x'".into()))?.as_f64().ok_or(("INVALID_ARG", "'x' must be a finite number".into()))?;
            let mode = opt_str(args, "mode", "dbv")?;
            let r = opt_f64_alias(args, "R", "r", 50.0)?;
            let y = match mode {
                "dbv" => dbv(x),
                "dbp" => dbp(x),
                "dbm" => dbm(x, r),
                "undbv" => undbv(x),
                "undbp" => undbp(x),
                "undbm" => undbm(x, r),
                other => return Err(("INVALID_ARG", format!("Unknown mode '{}'", other))),
            };
            let mut out = BTreeMap::new();
            out.insert("value".into(), Json::try_from_f64(y, "value").map_err(|e| ("NUMERICAL_ERROR", e))?);
            Ok(Json::Obj(out))
        }

        "documentntf" | "document_ntf" => {
            let ntf = parse_zpk_bounded(args.get("ntf").ok_or(("MISSING_ARG", "Required 'ntf'".into()))?, "ntf")?;
            let stf = match args.get("stf") {
                None | Some(Json::Null) => None,
                Some(s) => Some(parse_zpk_bounded(s, "stf")?),
            };
            let osr = opt_f64(args, "osr", 64.0)?;
            let f0 = opt_f64(args, "f0", 0.0)?;
            let quad = opt_bool(args, "quadrature", false)?;
            if !osr.is_finite() || osr <= 1.0 || !f0.is_finite() || (!quad && !(0.0..0.5).contains(&f0)) || (quad && !(-0.5..0.5).contains(&f0)) {
                return Err(("INVALID_ARG", "DocumentNTF: invalid osr (>1) or f0".into()));
            }
            let doc = document_ntf(&ntf, stf.as_ref(), osr, f0, quad, &FigureStyle::default());
            // Check whether in-band RMS gain is genuinely zero / infinite (pole) vs numerical overflow (R3-05)
            let (f1_b, f2_b) = ds_f1f2(osr, f0, quad);
            let ib_lin = rms_gain(&ntf, f1_b, f2_b, 100);
            let (ib_status, ib_db_json) = if ib_lin == 0.0 {
                ("zero", Json::Null)
            } else if !ib_lin.is_finite() {
                if !doc.h_inf.is_finite() && ntf.k.is_finite() {
                    // Check if overflowed finite gain vs genuine exact unit-circle pole (R4-02)
                    let has_uc_pole = ntf.poles.iter().any(|&p| crate::lti::is_exact_unit_circle_pole(p));
                    if has_uc_pole {
                        ("infinite_pole", Json::Null)
                    } else {
                        return Err(("NUMERICAL_OVERFLOW", "DocumentNTF: in-band RMS gain overflowed IEEE-754 f64".into()));
                    }
                } else {
                    return Err(("NUMERICAL_OVERFLOW", "DocumentNTF: in-band RMS gain overflowed IEEE-754 f64".into()));
                }
            } else {
                let db_val = dbv(ib_lin);
                (
                    "finite",
                    Json::try_from_f64(db_val, "inband_rms_gain_db")
                        .map_err(|e| ("NUMERICAL_OVERFLOW", e))?,
                )
            };
            let h_inf_is_pole = !doc.h_inf.is_finite()
                && ntf.poles.iter().any(|&p| {
                    crate::lti::is_exact_unit_circle_pole(p)
                        && !ntf.zeros.iter().any(|z| z.re == p.re && z.im == p.im)
                });
            if !doc.h_inf.is_finite() && !h_inf_is_pole {
                return Err(("NUMERICAL_OVERFLOW", "DocumentNTF: H_inf gain overflowed IEEE-754 f64".into()));
            }
            let wrote = maybe_write_svg(args, "svg_out", &doc.svg, allow_fs_writes)?;
            let mut out = BTreeMap::new();
            out.insert("h_inf_is_infinite".into(), Json::Bool(h_inf_is_pole));
            out.insert("h_inf".into(), if h_inf_is_pole { Json::Null } else { Json::try_from_f64(doc.h_inf, "h_inf").map_err(|e| ("NUMERICAL_OVERFLOW", e))? });
            out.insert("inband_rms_gain_status".into(), Json::Str(ib_status.into()));
            out.insert("inband_rms_gain_db".into(), ib_db_json);
            out.insert("ntf_l1_is_infinite".into(), Json::Bool(!doc.ntf_l1_norm.is_finite()));
            out.insert("ntf_l1_norm".into(), Json::from_f64(doc.ntf_l1_norm));
            out.insert("svg_bytes".into(), Json::from_usize(doc.svg.len()));
            if !wrote {
                out.insert("svg".into(), Json::Str(doc.svg));
            }
            Ok(Json::Obj(out))
        }

        "plotpz" | "plot_pz" => {
            let tf = parse_zpk_bounded(args.get("tf").ok_or(("MISSING_ARG", "Required 'tf'".into()))?, "tf")?;
            let title = opt_str(args, "title", "Pole-Zero Map")?;
            let svg = plot_pz(&tf, title, &FigureStyle::default());
            let wrote = maybe_write_svg(args, "svg_out", &svg, allow_fs_writes)?;
            let mut out = BTreeMap::new();
            out.insert("svg_bytes".into(), Json::from_usize(svg.len()));
            if !wrote {
                out.insert("svg".into(), Json::Str(svg));
            }
            Ok(Json::Obj(out))
        }

        "plotexamplespectrum" | "plot_example_spectrum" => {
            let ntf = parse_zpk_bounded(args.get("ntf").ok_or(("MISSING_ARG", "Required 'ntf'".into()))?, "ntf")?;
            let m_steps = opt_usize_alias(args, "M", "m", 1)?;
            if m_steps == 0 || m_steps > MAX_DAC_ELEMENTS {
                return Err(("INVALID_ARG", format!("M={} must be in 1..={}", m_steps, MAX_DAC_ELEMENTS)));
            }
            let osr = opt_f64(args, "osr", 64.0)?;
            let f0 = opt_f64(args, "f0", 0.0)?;
            let sp = crate::plotting::try_plot_example_spectrum(&ntf, m_steps, osr, f0, &FigureStyle::default())
                .map_err(|e| ("PLOT_ERROR", e))?;
            let wrote = maybe_write_svg(args, "svg_out", &sp.svg, allow_fs_writes)?;
            let mut out = BTreeMap::new();
            out.insert("snr_is_finite".into(), Json::Bool(sp.snr_db.is_finite()));
            out.insert("snr_db".into(), Json::from_f64(sp.snr_db));
            out.insert("svg_bytes".into(), Json::from_usize(sp.svg.len()));
            if !wrote {
                out.insert("svg".into(), Json::Str(sp.svg));
            }
            Ok(Json::Obj(out))
        }

        "edaflow" | "eda_flow" => run_eda_flow_with_opts(args, allow_fs_writes),

        other => Err((
            "UNKNOWN_OP",
            format!("Unknown operation '{}'. Run `sd-toolbox catalog` for all supported ops.", other),
        )),
    }
}

pub fn run_eda_flow(args: &Json) -> Result<Json, (&'static str, String)> {
    run_eda_flow_with_opts(args, false)
}

/// Automated Agent-first EDA Macro:
/// Synthesizes -> Realizes (DT or CT) -> Scales -> Independently verifies NTF & SNR ->
/// Optionally writes SVG plots (using the actual realized/scaled ABCD!) and exports
/// high-precision Verilog-A parameter fragments.
pub fn run_eda_flow_with_opts(
    args: &Json,
    allow_fs_writes: bool,
) -> Result<Json, (&'static str, String)> {
    let order = opt_usize(args, "order", 5)?;
    check_order(order)?;
    let osr = opt_f64(args, "osr", 32.0)?;
    let opt = opt_usize(args, "opt", 1)?;
    let h_inf = opt_f64_alias(args, "H_inf", "h_inf", 1.5)?;
    let f0 = opt_f64(args, "f0", 0.0)?;
    let nlev = opt_usize(args, "nlev", 2)?;
    check_nlev(nlev)?;
    let domain = opt_str(args, "domain", "DT")?.to_ascii_uppercase();
    let flat_stf = opt_bool(args, "flat_stf", true)?;
    let xlim = opt_f64(args, "xlim", 1.0)?;
    let export_va = opt_bool(args, "export_veriloga", true)?;

    let ntf = synthesize_ntf(order, osr, NtfOpt::from_int(opt), h_inf, f0)
        .map_err(|e| ("SYNTHESIS_ERROR", e))?;

    let mut out = BTreeMap::new();
    out.insert("domain".into(), Json::Str(domain.clone()));
    out.insert("order".into(), Json::from_usize(order));
    out.insert("osr".into(), Json::from_f64(osr));
    out.insert("nlev".into(), Json::from_usize(nlev));
    out.insert("ntf_synthesized".into(), Json::from_zpk(&ntf));

    let abcd_for_sim;
    let mut warnings: Vec<Json> = Vec::new();

    if domain == "CT" {
        let form = CtTopology::from_str(opt_str(args, "form", "FB")?).map_err(|e| ("INVALID_ARG", e))?;
        let tdac = parse_tdac_strict(args)?;
        let ct = realize_ntf_ct(&ntf, form, tdac).map_err(|e| ("CT_ERROR", e))?;
        abcd_for_sim = ct.abcd_d.clone();
        out.insert("ABCDc".into(), Json::from_matrix(&ct.abcd_c));
        out.insert("ABCDd".into(), Json::from_matrix(&ct.abcd_d));
        out.insert("ct_coeffs".into(), Json::from_f64_vec(&ct.coeffs));
        out.insert("eld_direct_gain".into(), Json::from_f64(ct.eld_direct_gain));
        if export_va {
            out.insert(
                "veriloga_param_fragment".into(),
                Json::Str(format_veriloga_ct(&ct.abcd_c, tdac, ct.eld_direct_gain, nlev)),
            );
        }
    } else if domain == "DT" {
        let form = Topology::from_str(opt_str(args, "form", "CRFB")?).map_err(|e| ("INVALID_ARG", e))?;
        let mut coeffs = realize_ntf(&ntf, form, None).map_err(|e| ("REALIZATION_ERROR", e))?;
        for w in &coeffs.warnings {
            warnings.push(Json::Str(w.clone()));
        }
        if flat_stf && matches!(form, Topology::CRFB | Topology::CRFBD | Topology::CIFB) {
            for bi in coeffs.b.iter_mut().skip(1) {
                *bi = 0.0;
            }
        }
        let abcd = try_stuff_abcd(&coeffs.a, &coeffs.g, &coeffs.b, &coeffs.c, form)
            .map_err(|e| ("REALIZATION_ERROR", e))?;
        let scaled = scale_abcd(&abcd, nlev, f0, &[xlim], None, None, 16384)
            .map_err(|e| ("SCALE_ERROR", e))?;
        let sc = map_abcd(&scaled.abcd_scaled, form).map_err(|e| ("MAP_ERROR", e))?;
        abcd_for_sim = scaled.abcd_scaled.clone();

        if scaled.umax < 0.5 * ((nlev - 1) as f64) {
            warnings.push(Json::Str(format!(
                "LOW_MSA: umax={:.3} is below 50% of full-scale; consider lowering H_inf or order",
                scaled.umax
            )));
        }

        out.insert("topology".into(), Json::Str(form.as_str().into()));
        out.insert("zeros_shifted".into(), Json::Bool(coeffs.zeros_shifted));
        if let Some(eff_err) = coeffs.effective_ntf_max_err {
            out.insert("effective_ntf_max_err".into(), Json::from_f64(eff_err));
        }
        if let Some(tier) = coeffs.accuracy_tier {
            out.insert("accuracy_tier".into(), Json::Str(tier.into()));
        }
        if let Some(eff_tier) = coeffs.effective_accuracy_tier {
            out.insert("effective_accuracy_tier".into(), Json::Str(eff_tier.into()));
        }
        out.insert("umax".into(), Json::from_f64(scaled.umax));
        out.insert("msa_dbfs".into(), Json::from_f64(dbv(scaled.umax / ((nlev - 1).max(1) as f64))));
        out.insert("scaled_a".into(), Json::from_f64_vec(&sc.a));
        out.insert("scaled_g".into(), Json::from_f64_vec(&sc.g));
        out.insert("scaled_b".into(), Json::from_f64_vec(&sc.b));
        out.insert("scaled_c".into(), Json::from_f64_vec(&sc.c));
        out.insert("xmax_after".into(), Json::from_f64_vec(&scaled.xmax_after));
        out.insert("ABCD_scaled".into(), Json::from_matrix(&scaled.abcd_scaled));
        if export_va {
            out.insert(
                "veriloga_param_fragment".into(),
                Json::Str(format_veriloga_dt(&sc, nlev)),
            );
        }
    } else {
        return Err(("INVALID_ARG", format!("Unsupported domain '{}'; expected 'DT' or 'CT'", domain)));
    }

    let (ntf_chk, stf_chk) = try_calculate_tf(&abcd_for_sim, 1.0).map_err(|e| ("TF_ERROR", e))?;
    // Independently check NTF agreement across unit circle
    let mut ntf_max_err = 0.0_f64;
    for i in 0..128usize {
        let z = C64::cis(PI * ((i as f64) + 0.31) / 128.0);
        let err = (ntf_chk.eval_at(z) - ntf.eval_at(z)).abs();
        if err.is_finite() {
            ntf_max_err = ntf_max_err.max(err);
        } else {
            ntf_max_err = f64::INFINITY;
        }
    }
    let ntf_verified = ntf_max_err < 1e-4;

    let snr_amps = [-80.0, -60.0, -40.0, -20.0, -12.0, -9.0, -6.0, -4.0, -3.0, -2.0, -1.0];
    let snr = try_simulate_snr(
        &ModulatorSpec::Abcd(abcd_for_sim.clone()),
        osr,
        Some(&snr_amps),
        f0,
        nlev,
        None,
        13,
    )
    .map_err(|e| ("SIM_ERROR", e))?;
    let pred = if nlev == 2 {
        try_predict_snr(&ntf_chk, osr, Some(&snr_amps), f0).ok()
    } else {
        None
    };

    out.insert("achieved_ntf".into(), Json::from_zpk(&ntf_chk));
    out.insert("achieved_stf".into(), Json::from_zpk(&stf_chk));
    out.insert("ntf_max_err".into(), Json::from_f64(ntf_max_err));
    out.insert("ntf_verified".into(), Json::Bool(ntf_verified));
    out.insert("peak_snr_db".into(), Json::from_f64(snr.peak_snr));
    out.insert("peak_amp_dbfs".into(), Json::from_f64(snr.peak_amp));
    out.insert("enob".into(), Json::from_f64((snr.peak_snr - 1.76) / 6.02));
    out.insert("snr_sweep".into(), Json::from_f64_vec(&snr.snr));
    out.insert("amp_sweep".into(), Json::from_f64_vec(&snr.amp));
    if let Some(ref p) = pred {
        out.insert("predicted_peak_snr_db".into(), Json::from_f64(p.peak_snr));
    }
    out.insert("warnings".into(), Json::Arr(warnings));

    if let Some(dir_val) = args.get("svg_dir") {
        if !matches!(dir_val, Json::Null) {
            let dir = dir_val.as_str().ok_or(("INVALID_ARG", "'svg_dir' must be a string path".into()))?;
            if !allow_fs_writes {
                return Err((
                    "FS_WRITE_DISABLED",
                    "Filesystem write via 'svg_dir' is disabled in sandboxed/service mode".into(),
                ));
            }
            std::fs::create_dir_all(dir).map_err(|e| ("IO_ERROR", e.to_string()))?;
            let style = FigureStyle::default();
            let doc = document_ntf(&ntf_chk, Some(&stf_chk), osr, f0, false, &style);
            let snr_svg = plot_snr_svg(&snr, pred.as_ref(), "EDA Flow — SNR vs Input Level", &style);
            // P2-7: Plot spectrum from the ACTUAL realized/scaled ABCD (not unity-STF NTF)!
            let spec = plot_example_spectrum_abcd(&abcd_for_sim, nlev.saturating_sub(1), osr, f0, &style);
            let p1 = format!("{}/document_ntf.svg", dir);
            let p2 = format!("{}/snr_curve.svg", dir);
            let p3 = format!("{}/spectrum.svg", dir);
            std::fs::write(&p1, doc.svg).map_err(|e| ("IO_ERROR", e.to_string()))?;
            std::fs::write(&p2, snr_svg).map_err(|e| ("IO_ERROR", e.to_string()))?;
            std::fs::write(&p3, spec.svg).map_err(|e| ("IO_ERROR", e.to_string()))?;
            out.insert(
                "svg_artifacts".into(),
                Json::Arr(vec![Json::Str(p1), Json::Str(p2), Json::Str(p3)]),
            );
        }
    }

    Ok(Json::Obj(out))
}

/// High-precision Verilog-A parameter fragment for discrete-time modulators.
/// Handles 1st-order empty `g` cleanly without emitting invalid empty array syntax (P2-7).
fn format_veriloga_dt(c: &crate::realization::ModulatorCoeffs, nlev: usize) -> String {
    let fmt_vec = |v: &[f64]| -> String {
        v.iter()
            .map(|x| format!("{:.15e}", x))
            .collect::<Vec<_>>()
            .join(", ")
    };
    let mut s = format!(
        "// Parameter fragment (not a standalone compiled module) — Discrete-Time {} Modulator\n\
         // Order = {}, Quantizer Levels = {}\n\
         parameter integer order = {};\n\
         parameter integer nlev = {};\n\
         parameter real a[0:{}] = '{{ {} }};\n",
        c.form.as_str(),
        c.a.len(),
        nlev,
        c.a.len(),
        nlev,
        c.a.len().saturating_sub(1),
        fmt_vec(&c.a),
    );
    if !c.g.is_empty() {
        s.push_str(&format!(
            "parameter real g[0:{}] = '{{ {} }};\n",
            c.g.len() - 1,
            fmt_vec(&c.g)
        ));
    }
    s.push_str(&format!(
        "parameter real b[0:{}] = '{{ {} }};\n\
         parameter real c[0:{}] = '{{ {} }};\n",
        c.b.len().saturating_sub(1),
        fmt_vec(&c.b),
        c.c.len().saturating_sub(1),
        fmt_vec(&c.c),
    ));
    s
}

/// High-precision Verilog-A parameter fragment for continuous-time modulators (P2-7).
fn format_veriloga_ct(
    abcd_c: &crate::math::Matrix,
    tdac: (f64, f64),
    eld_direct_gain: f64,
    nlev: usize,
) -> String {
    let n = abcd_c.rows.saturating_sub(1);
    let m_in = abcd_c.cols.saturating_sub(n);
    let flat_str = |vals: &[f64]| -> String {
        vals.iter()
            .map(|x| format!("{:.15e}", x))
            .collect::<Vec<_>>()
            .join(", ")
    };
    let mut s = format!(
        "// Parameter fragment (not a standalone compiled module) — Continuous-Time Modulator\n\
         // Normalized to Fs = 1.0 Hz (scale Ac and Bc by Fs for physical clock frequency)\n\
         parameter integer order = {};\n\
         parameter integer n_inputs = {};\n\
         parameter integer nlev = {};\n\
         parameter real tdac_start = {:.15e};\n\
         parameter real tdac_end = {:.15e};\n\
         parameter real eld_direct_gain = {:.15e};\n\
         parameter real abcdc_flat[0:{}] = '{{ {} }};\n",
        n,
        m_in,
        nlev,
        tdac.0,
        tdac.1,
        eld_direct_gain,
        abcd_c.data.len().saturating_sub(1),
        flat_str(&abcd_c.data),
    );
    for r in 0..abcd_c.rows {
        s.push_str(&format!(
            "// ABCDc row {}: [ {} ]\n",
            r,
            flat_str(abcd_c.row(r))
        ));
    }
    s
}

pub fn run_pipeline(spec: &Json) -> Json {
    run_pipeline_with_opts(spec, false)
}

#[derive(Clone, Debug)]
enum RefSegment {
    Field(String),
    Index(usize),
}

/// Strictly parse the complete `$step_id(.field | [index])*` reference grammar from start to end,
/// rejecting any unconsumed trailing characters, empty identifiers, or invalid bracket syntax (resolving F17).
fn parse_pipeline_ref(raw: &str) -> Result<(String, Vec<RefSegment>), String> {
    let body = raw
        .strip_prefix('$')
        .ok_or_else(|| format!("Invalid pipeline reference '{}'", raw))?;
    if body.is_empty() {
        return Err("Empty '$' pipeline reference".to_string());
    }
    let bytes = body.as_bytes();
    let mut pos = 0usize;
    while pos < bytes.len() && bytes[pos] != b'.' && bytes[pos] != b'[' {
        let b = bytes[pos];
        if !(b.is_ascii_alphanumeric() || b == b'_' || b == b'-') {
            return Err(format!(
                "Invalid character '{}' in step id of reference '{}'",
                b as char, raw
            ));
        }
        pos += 1;
    }
    if pos == 0 {
        return Err(format!("Missing step id in pipeline reference '{}'", raw));
    }
    let step_id = body[..pos].to_string();
    let mut segs = Vec::new();

    while pos < bytes.len() {
        match bytes[pos] {
            b'.' => {
                pos += 1;
                let f_start = pos;
                while pos < bytes.len() && bytes[pos] != b'.' && bytes[pos] != b'[' {
                    let b = bytes[pos];
                    if !(b.is_ascii_alphanumeric() || b == b'_' || b == b'-') {
                        return Err(format!(
                            "Invalid character '{}' in field name of reference '{}'",
                            b as char, raw
                        ));
                    }
                    pos += 1;
                }
                if pos == f_start {
                    return Err(format!("Empty field segment after '.' in reference '{}'", raw));
                }
                segs.push(RefSegment::Field(body[f_start..pos].to_string()));
            }
            b'[' => {
                pos += 1;
                let idx_start = pos;
                while pos < bytes.len() && bytes[pos].is_ascii_digit() {
                    pos += 1;
                }
                if pos == idx_start || pos >= bytes.len() || bytes[pos] != b']' {
                    return Err(format!("Malformed array index '[...]' in reference '{}'", raw));
                }
                let idx: usize = body[idx_start..pos]
                    .parse()
                    .map_err(|_| format!("Array index overflow in reference '{}'", raw))?;
                pos += 1; // consume ']'
                segs.push(RefSegment::Index(idx));
            }
            other => {
                return Err(format!(
                    "Unexpected trailing text starting with '{}' in pipeline reference '{}'",
                    other as char, raw
                ));
            }
        }
    }
    Ok((step_id, segs))
}

fn collect_ref_deps(val: &Json, out_deps: &mut Vec<String>) -> Result<(), String> {
    match val {
        Json::Str(s) if s.starts_with("$$") => Ok(()),
        Json::Str(s) if s.starts_with('$') => {
            let (step_id, _) = parse_pipeline_ref(s)?;
            out_deps.push(step_id);
            Ok(())
        }
        Json::Arr(items) => {
            for it in items {
                collect_ref_deps(it, out_deps)?;
            }
            Ok(())
        }
        Json::Obj(map) => {
            for v in map.values() {
                collect_ref_deps(v, out_deps)?;
            }
            Ok(())
        }
        _ => Ok(()),
    }
}

/// Ordered multi-step JSON Pipeline Executor (resolving P2-4 & F17):
/// - Pre-validates all step IDs, `return_outputs` IDs/types, and the complete `$step(.field|[idx])*`
///   reference grammar BEFORE executing step 0.
/// - Rejects duplicate step IDs, forward/missing step references, and trailing garbage (`$s.x[0]foo`).
/// - Performs liveness analysis (`last_consumer`) so non-returned intermediate outputs are evicted
///   immediately after their final consumer finishes (minimizing peak memory retention!).
pub fn run_pipeline_with_opts(spec: &Json, allow_fs_writes: bool) -> Json {
    #[cfg(not(target_arch = "wasm32"))]
    let t0 = Instant::now();

    let pipe_err = |msg: String| -> Json {
        let mut err = BTreeMap::new();
        err.insert("code".into(), Json::Str("PIPELINE_ERROR".into()));
        err.insert("message".into(), Json::Str(msg));
        let mut m = BTreeMap::new();
        m.insert("ok".into(), Json::Bool(false));
        m.insert("error".into(), Json::Obj(err));
        Json::Obj(m)
    };

    let Some(steps) = spec.get("steps").and_then(|v| v.as_arr()) else {
        return pipe_err("Pipeline JSON must contain 'steps' array".into());
    };
    if steps.len() > 256 {
        return pipe_err(format!("Pipeline step count {} exceeds limit 256", steps.len()));
    }

    // 1. Pre-validate step IDs, ops, and reference syntax + DAG ordering
    let mut seen_ids: BTreeMap<String, usize> = BTreeMap::new();
    let mut step_ids: Vec<String> = Vec::with_capacity(steps.len());
    let mut last_consumer: BTreeMap<String, usize> = BTreeMap::new();

    for (idx, step) in steps.iter().enumerate() {
        let id = match step.get("id") {
            None | Some(Json::Null) => format!("step_{}", idx),
            Some(v) => match v.as_str() {
                Some(s) if !s.is_empty() && s.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-') => {
                    s.to_string()
                }
                _ => return pipe_err(format!("Step {} has invalid 'id' (expected non-empty [A-Za-z0-9_-]+)", idx)),
            },
        };
        if seen_ids.contains_key(&id) {
            return pipe_err(format!("Duplicate pipeline step id '{}'", id));
        }
        if step.get("op").and_then(|v| v.as_str()).is_none() {
            return pipe_err(format!("Step '{}' (index {}) missing string 'op'", id, idx));
        }
        if let Some(raw_args) = step.get("args") {
            if !matches!(raw_args, Json::Obj(_)) {
                return pipe_err(format!("Step '{}' 'args' must be a JSON object", id));
            }
            let mut deps = Vec::new();
            if let Err(e) = collect_ref_deps(raw_args, &mut deps) {
                return pipe_err(format!("Step '{}': {}", id, e));
            }
            for dep in deps {
                match seen_ids.get(&dep) {
                    Some(&dep_idx) if dep_idx < idx => {
                        let prev = last_consumer.get(&dep).copied().unwrap_or(0);
                        if idx > prev {
                            last_consumer.insert(dep, idx);
                        }
                    }
                    _ => {
                        return pipe_err(format!(
                            "Step '{}' references unknown or non-preceding step '{}'",
                            id, dep
                        ));
                    }
                }
            }
        }
        seen_ids.insert(id.clone(), idx);
        step_ids.push(id);
    }

    let return_filter: Option<BTreeSet<String>> = match spec.get("return_outputs") {
        None | Some(Json::Null) => None,
        Some(Json::Arr(items)) => {
            let mut set = BTreeSet::new();
            for it in items {
                let Some(s) = it.as_str() else {
                    return pipe_err("'return_outputs' must be an array of step-id strings".into());
                };
                if !seen_ids.contains_key(s) {
                    return pipe_err(format!("'return_outputs' references unknown step id '{}'", s));
                }
                set.insert(s.to_string());
            }
            Some(set)
        }
        Some(_) => return pipe_err("'return_outputs' must be an array of step-id strings".into()),
    };

    let should_retain_after = |id: &str, cur_idx: usize| -> bool {
        let needed_for_return = match &return_filter {
            None => true,
            Some(keep) => keep.contains(id),
        };
        let needed_later = last_consumer.get(id).is_some_and(|&last_idx| last_idx > cur_idx);
        needed_for_return || needed_later
    };

    let mut store: BTreeMap<String, Json> = BTreeMap::new();
    let mut step_logs: Vec<Json> = Vec::with_capacity(steps.len());
    let mut all_ok = true;

    for (idx, step) in steps.iter().enumerate() {
        let id = step_ids[idx].clone();
        let op = step.get("op").and_then(|v| v.as_str()).unwrap();
        let empty_obj = Json::Obj(BTreeMap::new());
        let raw_args = step.get("args").unwrap_or(&empty_obj);
        let resolved_args = match resolve_refs(raw_args, &store) {
            Ok(a) => a,
            Err(msg) => {
                all_ok = false;
                let mut e = BTreeMap::new();
                e.insert("id".into(), Json::Str(id));
                e.insert("op".into(), Json::Str(op.to_string()));
                e.insert("ok".into(), Json::Bool(false));
                e.insert("error".into(), Json::Str(msg));
                step_logs.push(Json::Obj(e));
                break;
            }
        };

        // Evict any earlier intermediate step outputs whose final consumer was `idx`!
        let expired: Vec<String> = store
            .keys()
            .filter(|k| !should_retain_after(k.as_str(), idx))
            .cloned()
            .collect();
        for k in expired {
            store.remove(&k);
        }

        let retained_bytes = store
            .values()
            .map(estimate_json_heap_bytes)
            .fold(0usize, |a, b| a.saturating_add(b))
            .saturating_add(estimate_json_heap_bytes(&resolved_args));
        let mut resp = dispatch_op_with_mem_opts(op, &resolved_args, allow_fs_writes, retained_bytes);
        let ok = resp.get("ok").and_then(|v| v.as_bool()).unwrap_or(false);
        let mut log = BTreeMap::new();
        log.insert("id".into(), Json::Str(id.clone()));
        log.insert("op".into(), Json::Str(op.to_string()));
        log.insert("ok".into(), Json::Bool(ok));
        if let Some(ms) = resp.get("elapsed_ms") {
            log.insert("elapsed_ms".into(), ms.clone());
        }
        if ok {
            // Move `"result"` directly out of `resp` without deep-cloning, and only store if live!
            if should_retain_after(&id, idx) {
                if let Json::Obj(ref mut map) = resp {
                    if let Some(res_owned) = map.remove("result") {
                        let new_bytes = estimate_json_heap_bytes(&res_owned);
                        let cur_store_bytes = store
                            .values()
                            .map(estimate_json_heap_bytes)
                            .fold(0usize, |a, b| a.saturating_add(b));
                        if cur_store_bytes.saturating_add(new_bytes) > MAX_PIPELINE_RETAINED_BYTES {
                            all_ok = false;
                            let mut err_obj = BTreeMap::new();
                            err_obj.insert("code".into(), Json::Str("PIPELINE_ERROR".into()));
                            err_obj.insert(
                                "message".into(),
                                Json::Str(format!(
                                    "Pipeline live retained outputs ({:.2} MiB + {:.2} MiB from step '{}') exceed 128.00 MiB workspace budget; prune unneeded large outputs via return_outputs",
                                    (cur_store_bytes as f64) / (1024.0 * 1024.0),
                                    (new_bytes as f64) / (1024.0 * 1024.0),
                                    id
                                )),
                            );
                            log.insert("ok".into(), Json::Bool(false));
                            log.insert("error".into(), Json::Obj(err_obj));
                            step_logs.push(Json::Obj(log));
                            break;
                        }
                        store.insert(id, res_owned);
                    }
                }
            }
            step_logs.push(Json::Obj(log));
        } else {
            all_ok = false;
            if let Some(err) = resp.get("error") {
                log.insert("error".into(), err.clone());
            }
            step_logs.push(Json::Obj(log));
            break;
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    let dt_ms = elapsed_ms(t0);
    #[cfg(target_arch = "wasm32")]
    let dt_ms = 0.0;

    // Always enforce `return_outputs` filtering on every exit path, including early reference or
    // operation failures where an intermediate step had been retained for a later consumer (R3-10)!
    if let Some(ref keep) = return_filter {
        store.retain(|k, _| keep.contains(k));
    }

    let mut out = BTreeMap::new();
    out.insert("ok".into(), Json::Bool(all_ok));
    out.insert("elapsed_ms".into(), Json::from_f64(dt_ms));
    out.insert("steps".into(), Json::Arr(step_logs));
    out.insert("outputs".into(), Json::Obj(store));
    Json::Obj(out)
}

fn resolve_refs(val: &Json, store: &BTreeMap<String, Json>) -> Result<Json, String> {
    match val {
        Json::Str(s) if s.starts_with("$$") => Ok(Json::Str(s[1..].to_string())),
        Json::Str(s) if s.starts_with('$') => {
            let (step_id, segs) = parse_pipeline_ref(s)?;
            let mut cur = store
                .get(&step_id)
                .ok_or_else(|| format!("Unresolved pipeline reference '{}'", s))?;
            for seg in segs {
                match seg {
                    RefSegment::Field(field) => {
                        cur = cur.get(&field).ok_or_else(|| {
                            format!("Missing field '{}' in pipeline reference '{}'", field, s)
                        })?;
                    }
                    RefSegment::Index(idx) => {
                        let arr = cur.as_arr().ok_or_else(|| {
                            format!("Expected JSON array for '[{}]' in pipeline reference '{}'", idx, s)
                        })?;
                        cur = arr.get(idx).ok_or_else(|| {
                            format!("Array index {} out of bounds (len={}) in reference '{}'", idx, arr.len(), s)
                        })?;
                    }
                }
            }
            Ok(cur.clone())
        }
        Json::Arr(items) => {
            let mut out = Vec::with_capacity(items.len());
            for item in items {
                out.push(resolve_refs(item, store)?);
            }
            Ok(Json::Arr(out))
        }
        Json::Obj(map) => {
            let mut out = BTreeMap::new();
            for (k, v) in map {
                out.insert(k.clone(), resolve_refs(v, store)?);
            }
            Ok(Json::Obj(out))
        }
        other => Ok(other.clone()),
    }
}

/// Performance benchmark suite reporting throughput (Msamples/sec) and microsecond latencies.
pub fn run_benchmarks() -> Json {
    let mut results = BTreeMap::new();

    #[cfg(not(target_arch = "wasm32"))]
    {
        // 1. synthesizeNTF(5, 32, 1)
        let t0 = Instant::now();
        let ntf5 = synthesize_ntf(5, 32.0, NtfOpt::Optimized, 1.5, 0.0).unwrap();
        let syn_us = t0.elapsed().as_secs_f64() * 1e6;
        results.insert("synthesizeNTF_5th_opt1_us".into(), Json::from_f64(syn_us));

        // 2. realizeNTF + stuffABCD
        let t1 = Instant::now();
        let coeffs = realize_ntf(&ntf5, Topology::CRFB, None).unwrap();
        let abcd = try_stuff_abcd(&coeffs.a, &coeffs.g, &coeffs.b, &coeffs.c, Topology::CRFB).unwrap();
        let real_us = t1.elapsed().as_secs_f64() * 1e6;
        results.insert("realizeNTF_CRFB_5th_us".into(), Json::from_f64(real_us));

        // 3. simulateDSM (ABCD, 5th-order, 1,000,000 samples)
        let n_samp = 1_000_000usize;
        let u: Vec<f64> = (0..n_samp).map(|t| 0.4 * (2.0 * PI * 0.00137 * (t as f64)).sin()).collect();
        let t2 = Instant::now();
        let sim_abcd = try_simulate_dsm_abcd_opts(&u, &abcd, 2, None, false).unwrap();
        let dt_abcd = t2.elapsed().as_secs_f64();
        let msps_abcd = (n_samp as f64) / dt_abcd / 1e6;
        results.insert("simulateDSM_ABCD_5th_1M_ms".into(), Json::from_f64(dt_abcd * 1e3));
        results.insert("simulateDSM_ABCD_5th_Msamples_per_sec".into(), Json::from_f64(msps_abcd));
        results.insert("simulateDSM_ABCD_5th_checksum".into(), Json::from_f64(sim_abcd.v.iter().sum()));

        // 4. simulateDSM (NTF DF2T fast path, 5th-order, 1,000,000 samples)
        let t3 = Instant::now();
        let sim_ntf = try_simulate_dsm_ntf_opts(&u, &ntf5, 2, None, false).unwrap();
        let dt_ntf = t3.elapsed().as_secs_f64();
        let msps_ntf = (n_samp as f64) / dt_ntf / 1e6;
        results.insert("simulateDSM_NTF_5th_1M_ms".into(), Json::from_f64(dt_ntf * 1e3));
        results.insert("simulateDSM_NTF_5th_Msamples_per_sec".into(), Json::from_f64(msps_ntf));
        results.insert("simulateDSM_NTF_5th_checksum".into(), Json::from_f64(sim_ntf.v.iter().sum()));

        // 5. Parallel simulateSNR (22 amplitudes, N=8192, cached Radix2Plan)
        let t4 = Instant::now();
        let snr = try_simulate_snr(&ModulatorSpec::Abcd(abcd.clone()), 32.0, None, 0.0, 2, None, 13).unwrap();
        let dt_snr = t4.elapsed().as_secs_f64() * 1e3;
        results.insert("simulateSNR_22pts_8192_ms".into(), Json::from_f64(dt_snr));
        results.insert("simulateSNR_peak_db".into(), Json::from_f64(snr.peak_snr));

        // 6. predictSNR (Ardalan-Paulos, direct-band GL quadrature + DC branch)
        let t5 = Instant::now();
        let pred = try_predict_snr(&ntf5, 32.0, None, 0.0).unwrap();
        let dt_pred = t5.elapsed().as_secs_f64() * 1e3;
        results.insert("predictSNR_22pts_ms".into(), Json::from_f64(dt_pred));
        results.insert("predictSNR_peak_db".into(), Json::from_f64(pred.peak_snr));

        // 7. designHBF (fp=0.2, delta=1e-5)
        let t6 = Instant::now();
        let hbf = design_hbf(0.2, 1e-5).unwrap();
        let dt_hbf = t6.elapsed().as_secs_f64() * 1e3;
        results.insert("designHBF_fp02_1e5_ms".into(), Json::from_f64(dt_hbf));
        results.insert("designHBF_achieved_ripple".into(), Json::from_f64(hbf.achieved_ripple));

        // 8. realizeNTF_ct + mapCtoD (3rd-order ELD [0.5, 1.5], cached transitions)
        let ntf3 = synthesize_ntf(3, 64.0, NtfOpt::Optimized, 1.5, 0.0).unwrap();
        let t7 = Instant::now();
        let ct = realize_ntf_ct(&ntf3, CtTopology::FB, (0.5, 1.5)).unwrap();
        let dt_ct = t7.elapsed().as_secs_f64() * 1e3;
        results.insert("realizeNTF_ct_3rd_ELD_ms".into(), Json::from_f64(dt_ct));
        results.insert("realizeNTF_ct_3rd_ELD_max_err".into(), Json::from_f64(ct.ntf_max_err));

        // 9. simulateMS (bipolar DWA, 16 unit elements, 65536 samples, stats+output only: zero M x N sv allocation!)
        let mut rng = Rng::from_seed(123);
        let v_ms: Vec<i32> = (0..65536).map(|_| 2 * ((rng.uniform() * 17.0) as i32).min(16) - 16).collect();
        let t8 = Instant::now();
        let _ms = crate::mismatch::try_simulate_ms_opts(&v_ms, 16, Some(&default_dwa_mtf()), 0.0, None, None, None, 1, false).unwrap();
        let dt_ms = t8.elapsed().as_secs_f64() * 1e3;
        results.insert("simulateMS_DWA_16elem_65k_ms".into(), Json::from_f64(dt_ms));

        // 10. Weighted DAC simulateMS (8 weighted elements dw=[1,1,2,2,4,4,8,8], W=30, 16384 samples, reusable DP workspace)
        let dw_w = [1usize, 1, 2, 2, 4, 4, 8, 8];
        let v_wms: Vec<i32> = (0..16384).map(|_| 2 * ((rng.uniform() * 31.0) as i32).min(30) - 30).collect();
        let t9 = Instant::now();
        let _wms = crate::mismatch::try_simulate_ms_opts(&v_wms, 8, Some(&default_dwa_mtf()), 0.0, Some(&dw_w), None, None, 7, false).unwrap();
        let dt_wms = t9.elapsed().as_secs_f64() * 1e3;
        results.insert("simulateMS_weighted_8elem_W30_16k_ms".into(), Json::from_f64(dt_wms));

        // 11. High-order (12th-order CRFB realization + 24th-order SOS NTF simulation, 262144 samples)
        let t10 = Instant::now();
        let ntf12 = synthesize_ntf(12, 64.0, NtfOpt::Optimized, 1.5, 0.0).unwrap();
        let _c12 = realize_ntf(&ntf12, Topology::CRFB, None).unwrap();
        let dt_r12 = t10.elapsed().as_secs_f64() * 1e3;
        results.insert("realizeNTF_CRFB_12th_ms".into(), Json::from_f64(dt_r12));

        let ntf24 = synthesize_ntf(24, 64.0, NtfOpt::Optimized, 1.5, 0.0).unwrap();
        let t11 = Instant::now();
        let _sim24 = try_simulate_dsm_ntf_opts(&u[..262_144], &ntf24, 2, None, false).unwrap();
        let dt_sim24 = t11.elapsed().as_secs_f64() * 1e3;
        results.insert("simulateDSM_NTF_24th_SOS_262k_ms".into(), Json::from_f64(dt_sim24));

        // 12. Large-FFT SNR & QSNR sweeps (k=17, N_fft=131072) + live sweep memory footprint qualification
        let t12 = Instant::now();
        let _snr17 = try_simulate_snr(&ModulatorSpec::Abcd(abcd.clone()), 64.0, Some(&[-20.0, -12.0, -6.0, -3.0]), 0.0, 2, None, 17).unwrap();
        let dt_snr17 = t12.elapsed().as_secs_f64() * 1e3;
        results.insert("simulateSNR_4pts_131k_fft_ms".into(), Json::from_f64(dt_snr17));

        let qntf4 = synthesize_qntf(4, 32.0, 0.0625, -60.0, -25.0, 1).unwrap();
        let t13 = Instant::now();
        let _qsnr17 = try_simulate_qsnr(&QModulatorSpec::Ntf(qntf4), 32.0, Some(&[-30.0, -25.0, -20.0, -15.0, -10.0]), 0.0625, 2, None, 17).unwrap();
        let dt_qsnr17 = t13.elapsed().as_secs_f64() * 1e3;
        results.insert("simulateQSNR_5pts_131k_fft_ms".into(), Json::from_f64(dt_qsnr17));
        // Live buffer footprint for k=19 (524,288-pt FFT, 5 workers) under streaming QSNR: 5 * 8 MiB fft_buf + 4 MiB plan
        results.insert("simulateQSNR_k19_5workers_live_buffers_mib".into(), Json::from_f64((5.0 * 524_288.0 * 16.0 + 262_144.0 * 16.0) / (1024.0 * 1024.0)));
        results.insert("simulateDSM_1M_est_working_set_mib".into(), Json::from_f64((n_samp * 24) as f64 / (1024.0 * 1024.0)));
    }

    let _ = (
        delay,
        dsistest,
        lollipop_svg,
        logsmooth,
        plot_snr_svg,
        plot_usage_svg,
        dsi_plot_svg,
        run_demo,
    );

    let mut env = BTreeMap::new();
    env.insert("ok".into(), Json::Bool(true));
    env.insert("benchmarks".into(), Json::Obj(results));
    Json::Obj(env)
}
