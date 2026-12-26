// SPDX-License-Identifier: MPL-2.0
//! # Sigma-Delta-Toolbox (Custom Rust Port of Richard Schreier's MATLAB `delsig`)
//!
//! Zero-dependency, IEEE-754 `f64` pure-Rust port of Richard Schreier's MATLAB Delta Sigma
//! Toolbox (`delsig` v7.4/v7.5) engineered for high-throughput, numerically hardened execution
//! and **Agent-first EDA** scripting workflows.
//!
//! See `README.md` for the versioned Schreier compatibility matrix distinguishing exact parity,
//! partial implementations, and extensions.

pub mod agent;
pub mod continuous_time;
pub mod demos;
pub mod filters;
pub mod json;
pub mod lti;
pub mod math;
pub mod mismatch;
pub mod plotting;
pub mod pos_inv_set;
pub mod realization;
pub mod simulation;
pub mod synthesis;
pub mod utils;

// Re-export core types at crate root for ergonomic Rust scripting
pub use continuous_time::{
    design_lcbp, map_c_to_d, pulse, realize_ntf_ct, try_pulse, CtRealization, CtTopology,
    LcbpDesign, MapCtoDResult,
};
pub use filters::{design_hbf, design_pbf, hbf_freqz, simulate_hbf, try_simulate_hbf, HbfDesign};
pub use lti::{
    assemble_abcd, cancel_pz, delay, eval_f0, eval_f1, eval_mixed_tf, eval_tf, eval_tfp, eval_zpk,
    imp_l1, ntf_l1_norm, ntf_l1_norm_with_tail, padb, padl, padr, padt, partition_abcd,
    partition_abcd_complex, rms_gain, try_partition_abcd, try_partition_abcd_complex, zinc,
    ComplexTf, MixedTfTerm, TfLike, TransferFunction, Zpk,
};
pub use math::fft::Radix2Plan;
pub use math::{C64, CMatrix, Matrix};
pub use mismatch::{
    default_dwa_mtf, esl_select, simulate_esl, simulate_ms, simulate_mxs, simulate_qesl,
    try_simulate_esl, try_simulate_esl_opts, try_simulate_ms, try_simulate_ms_opts,
    try_simulate_mxs, try_simulate_mxs_opts, try_simulate_qesl, try_simulate_qesl_opts,
    MsSimResult, MxsSimResult, QeslSimResult,
};
pub use plotting::{
    plot_example_spectrum_abcd, try_plot_example_spectrum, try_plot_example_spectrum_abcd,
};
pub use pos_inv_set::{
    add_pis, dscut_2d, dsexpand_2d, dsistest, dsmap, dssplit2d, find2d_pis, find_pis, hull2d,
    leftof, outconvex2d, outside_convex, polygon_area_2d, qhull, try_qhull, CertificationStatus,
    ConvexHullNd, PisResult, PisTestResult, Pt2,
};
pub use realization::{
    calculate_qtf_complex, calculate_qtf_real, calculate_tf, map_abcd, map_q_to_r, realize_ntf,
    realize_qntf, scale_abcd, stuff_abcd, try_calculate_qtf_complex, try_calculate_qtf_real,
    try_calculate_tf, try_stuff_abcd, ModulatorCoeffs, QuadratureRealization, QuadratureTfs,
    ScaleResult, Topology,
};
pub use simulation::{
    default_snr_amps, predict_snr, simulate_dsm, simulate_dsm_abcd, simulate_dsm_abcd_opts,
    simulate_dsm_multi, simulate_dsm_ntf, simulate_dsm_ntf_opts, simulate_qdsm_abcd,
    simulate_qdsm_ntf, simulate_qsnr, simulate_snr, try_predict_snr, try_simulate_dsm,
    try_simulate_dsm_abcd_opts, try_simulate_dsm_multi, try_simulate_dsm_ntf_opts,
    try_simulate_qdsm_abcd, try_simulate_qdsm_ntf, try_simulate_qsnr, try_simulate_snr,
    DsmSimResult, ModulatorSpec, MultiDsmSimResult, PredictSnrResult, QModulatorSpec,
    QdsmSimResult, SnrSweepResult,
};
pub use synthesis::{
    clans, ds_syn_ntf_obj1, dsclans_ntf, dsclans_obj, synthesize_chebyshev_ntf, synthesize_ntf,
    synthesize_ntf_butterworth, synthesize_qntf, NtfOpt,
};
pub use utils::{
    bplogsmooth, bquantize, bunquantize, calculate_snr, circ_smooth, dbm, dbp, dbv, ds_f1f2,
    ds_filt, ds_freq, ds_hann, ds_optzeros, ds_order_string, ds_quantize, ds_quantize_scalar,
    ds_therm, logsmooth, peak_snr, rms, sgn, undbm, undbp, undbv, uvar, BQuantized,
};

/// MATLAB-name compatibility module (`use sigma_delta_toolbox::matlab::*;`) providing
/// camelCase Schreier Delta Sigma Toolbox function names.
#[allow(non_snake_case)]
pub mod matlab {
    pub use crate::continuous_time::{
        design_lcbp as designLCBP, map_c_to_d as mapCtoD, pulse, realize_ntf_ct as realizeNTF_ct,
    };
    pub use crate::filters::{
        design_hbf as designHBF, design_pbf as designPBF, simulate_hbf as simulateHBF,
    };
    pub use crate::lti::{
        cancel_pz as cancelPZ, delay, eval_f0 as evalF0, eval_f1 as evalF1,
        eval_mixed_tf as evalMixedTF, eval_tf as evalTF, eval_tfp as evalTFP, imp_l1 as impL1,
        padb, padl, padr, padt, partition_abcd as partitionABCD, rms_gain as rmsGain, zinc,
    };
    pub use crate::math::poly::eval_rpoly as evalRPoly;
    pub use crate::mismatch::{
        esl_select as ESLselect, simulate_esl as simulateESL, simulate_ms as simulateMS,
        simulate_mxs as simulateMXS, simulate_qesl as simulateQESL,
    };
    pub use crate::plotting::{
        axis_labels as axisLabels, bilogplot_svg as bilogplot, change_fig as changeFig,
        document_ntf as DocumentNTF, dsi_plot_svg as dsiPlot, lollipop_svg as lollipop,
        plot_example_spectrum as plotExampleSpectrum, plot_pz as plotPZ,
        plot_usage_svg as plotUsage,
    };
    pub use crate::pos_inv_set::{
        add_pis as addPIS, dscut_2d as dscut, dsexpand_2d as dsexpand, dsistest, dsmap,
        dssplit2d, find2d_pis as find2dPIS, find_pis as findPIS, hull2d, leftof, outconvex2d,
        outside_convex as outsideConvex, qhull,
    };
    pub use crate::realization::{
        calculate_qtf_complex as calculateQTF, calculate_tf as calculateTF, map_abcd as mapABCD,
        map_q_to_r as mapQtoR, realize_ntf as realizeNTF, realize_qntf as realizeQNTF,
        scale_abcd as scaleABCD, stuff_abcd as stuffABCD,
    };
    pub use crate::simulation::{
        predict_snr as predictSNR, simulate_dsm_abcd as simulateDSM,
        simulate_qdsm_abcd as simulateQDSM, simulate_qsnr as simulateQSNR,
        simulate_snr as simulateSNR,
    };
    pub use crate::synthesis::{
        clans, ds_syn_ntf_obj1 as ds_synNTFobj1, dsclans_ntf as dsclansNTF,
        dsclans_obj as dsclansObj, synthesize_chebyshev_ntf as synthesizeChebyshevNTF,
        synthesize_ntf as synthesizeNTF, synthesize_qntf as synthesizeQNTF,
    };
    pub use crate::utils::{
        bplogsmooth, bquantize, bunquantize, calculate_snr as calculateSNR, circ_smooth, dbm, dbp,
        dbv, ds_f1f2, ds_filt, ds_freq, ds_hann, ds_optzeros, ds_order_string as ds_orderString,
        ds_quantize, ds_therm, logsmooth, peak_snr as peakSNR, sgn, undbm, undbp, undbv, uvar,
    };
}
