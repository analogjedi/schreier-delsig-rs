// SPDX-License-Identifier: MPL-2.0
//! Headless, publication-grade SVG & structured plot-data rendering matching
//! Richard Schreier's MATLAB Delta Sigma Toolbox (`delsig`) plotting utilities.
//!
//! Zero GUI / X11 / Python dependencies: generates crisp vector SVG diagrams directly
//! suitable for EDA reports, dashboards, and AI agent artifact inspection.
//!
//! Includes:
//! - `plot_pz` (`plotPZ`) — Pole-zero unit circle diagram with explicit off-range clipping indicators
//! - `plot_spectrum_svg` / `plot_example_spectrum` / `plot_example_spectrum_abcd`
//! - `document_ntf` (`DocumentNTF`) — 2-panel NTF/STF summary sheet
//! - `plot_snr_svg` — SNR vs. input amplitude (`simulateSNR` + `predictSNR` overlay)
//! - `plot_usage_svg` (`plotUsage`) — DAC element usage raster for DEM/mismatch shaping
//! - `bilogplot_svg` (`bilogplot`) — dual-sided log-frequency bandpass magnitude plot
//! - `lollipop_svg` (`lollipop`) — discrete impulse/stem plot
//! - `dsi_plot_svg` (`dsiPlot`) — 2D Positively Invariant Set polytope plot
//! - `axis_labels` (`axisLabels`), `FigureStyle` (`changeFig`)

use crate::lti::{eval_zpk, ntf_l1_norm, rms_gain, Zpk};
use crate::math::fft::fft_real;
use crate::math::{C64, Matrix};
use crate::pos_inv_set::Pt2;
use crate::simulation::{PredictSnrResult, SnrSweepResult};
use crate::utils::{calculate_snr, dbp, dbv, ds_f1f2, ds_freq, ds_hann, logsmooth, undbv};
use std::f64::consts::PI;

/// Visual styling options (equivalent to Schreier's `changeFig`).
#[derive(Clone, Debug)]
pub struct FigureStyle {
    pub width: f64,
    pub height: f64,
    pub font_size: f64,
    pub line_width: f64,
    pub bg_color: String,
    pub fg_color: String,
    pub grid_color: String,
    pub accent_primary: String,
    pub accent_secondary: String,
    pub accent_tertiary: String,
}

impl Default for FigureStyle {
    fn default() -> Self {
        Self {
            width: 720.0,
            height: 420.0,
            font_size: 12.0,
            line_width: 1.8,
            bg_color: "#ffffff".to_string(),
            fg_color: "#1a202c".to_string(),
            grid_color: "#e2e8f0".to_string(),
            accent_primary: "#2563eb".to_string(),
            accent_secondary: "#dc2626".to_string(),
            accent_tertiary: "#059669".to_string(),
        }
    }
}

/// MATLAB `changeFig(fontsize, linewidth)`: creates a publication-styled `FigureStyle`.
pub fn change_fig(font_size: f64, line_width: f64) -> FigureStyle {
    FigureStyle {
        font_size,
        line_width,
        ..FigureStyle::default()
    }
}

/// MATLAB `axisLabels(range, incr)`: generates cleanly formatted numeric tick labels.
pub fn axis_labels(start: f64, end: f64, step: f64) -> Vec<(f64, String)> {
    if step <= 0.0 || end < start {
        return Vec::new();
    }
    let mut ticks = Vec::new();
    let mut v = start;
    let mut guard = 0;
    while v <= end + 1e-9 * step && guard < 200 {
        let label = if (v - v.round()).abs() < 1e-6 {
            format!("{:.0}", v.round())
        } else {
            format!("{:.3}", v)
                .trim_end_matches('0')
                .trim_end_matches('.')
                .to_string()
        };
        ticks.push((v, label));
        v += step;
        guard += 1;
    }
    ticks
}

fn svg_header(w: f64, h: f64, bg: &str) -> String {
    format!(
        r##"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w:.0} {h:.0}" width="{w:.0}" height="{h:.0}">
<rect width="100%" height="100%" fill="{bg}"/>
<style>
  text {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, monospace; }}
</style>
"##,
        w = w,
        h = h,
        bg = bg
    )
}

fn map_lin(val: f64, lo: f64, hi: f64, px_lo: f64, px_hi: f64) -> f64 {
    if (hi - lo).abs() < 1e-15 {
        return 0.5 * (px_lo + px_hi);
    }
    px_lo + (val - lo) / (hi - lo) * (px_hi - px_lo)
}

fn polyline_path(
    xs: &[f64],
    ys: &[f64],
    x_lo: f64,
    x_hi: f64,
    y_lo: f64,
    y_hi: f64,
    px0: f64,
    px1: f64,
    py0: f64,
    py1: f64,
) -> String {
    let mut d = String::new();
    let mut pen_down = false;
    for (&x, &y) in xs.iter().zip(ys.iter()) {
        if !x.is_finite() || !y.is_finite() {
            pen_down = false;
            continue;
        }
        let px = map_lin(x.clamp(x_lo, x_hi), x_lo, x_hi, px0, px1);
        let py = map_lin(y.clamp(y_lo, y_hi), y_lo, y_hi, py1, py0);
        if !pen_down {
            d.push_str(&format!("M{:.2},{:.2}", px, py));
            pen_down = true;
        } else {
            d.push_str(&format!(" L{:.2},{:.2}", px, py));
        }
    }
    d
}

/// Helper to draw poles/zeros in a z-plane panel while explicitly marking any points clipped
/// beyond `[-lim, lim]` (rather than silently disguising them at the plot edge — P3-1).
fn draw_pz_markers(
    svg: &mut String,
    h: &Zpk,
    cx: f64,
    cy: f64,
    rad: f64,
    lim: f64,
    r_mark: f64,
    style: &FigureStyle,
) -> (usize, usize) {
    let mut clipped_z = 0usize;
    let mut clipped_p = 0usize;
    for &z in &h.zeros {
        if !z.is_finite() {
            continue;
        }
        let clipped = z.re.abs() > lim || z.im.abs() > lim;
        let px = cx + z.re.clamp(-lim, lim) * rad;
        let py = cy - z.im.clamp(-lim, lim) * rad;
        if clipped {
            clipped_z += 1;
            svg.push_str(&format!(
                r##"<circle cx="{:.2}" cy="{:.2}" r="{:.1}" fill="#fef3c7" stroke="{}" stroke-width="1.8" stroke-dasharray="2,2"/>"##,
                px, py, r_mark + 0.5, style.accent_primary
            ));
        } else {
            svg.push_str(&format!(
                r#"<circle cx="{:.2}" cy="{:.2}" r="{:.1}" fill="none" stroke="{}" stroke-width="1.9"/>"#,
                px, py, r_mark, style.accent_primary
            ));
        }
    }
    for &p in &h.poles {
        if !p.is_finite() {
            continue;
        }
        let clipped = p.re.abs() > lim || p.im.abs() > lim;
        let px = cx + p.re.clamp(-lim, lim) * rad;
        let py = cy - p.im.clamp(-lim, lim) * rad;
        let r = r_mark - 0.5;
        if clipped {
            clipped_p += 1;
            svg.push_str(&format!(
                r##"<rect x="{:.2}" y="{:.2}" width="{:.2}" height="{:.2}" fill="#fee2e2" stroke="{}" stroke-width="1.2" stroke-dasharray="2,2"/>"##,
                px - r - 1.5, py - r - 1.5, 2.0 * (r + 1.5), 2.0 * (r + 1.5), style.accent_secondary
            ));
        }
        svg.push_str(&format!(
            r#"<path d="M{:.2},{:.2} L{:.2},{:.2} M{:.2},{:.2} L{:.2},{:.2}" stroke="{}" stroke-width="1.9"/>"#,
            px - r, py - r, px + r, py + r, px - r, py + r, px + r, py - r, style.accent_secondary
        ));
    }
    (clipped_z, clipped_p)
}

/// MATLAB `plotPZ(H)`:
/// Renders the pole-zero map inside and around the z-plane unit circle as a standalone SVG,
/// clearly flagging any poles or zeros clipped outside `[-1.3, 1.3]`.
pub fn plot_pz(h: &Zpk, title: &str, style: &FigureStyle) -> String {
    let w = style.width.min(520.0);
    let h_px = w;
    let mut svg = svg_header(w, h_px, &style.bg_color);
    let cx = w * 0.5;
    let cy = h_px * 0.52;
    let rad = w * 0.34;
    let lim = 1.3;

    svg.push_str(&format!(
        r#"<text x="{:.1}" y="26" text-anchor="middle" font-size="{:.1}" font-weight="600" fill="{}">{}</text>"#,
        cx, style.font_size + 2.0, style.fg_color, xml_escape(title)
    ));

    let x0 = cx - rad * lim;
    let x1 = cx + rad * lim;
    let y0 = cy - rad * lim;
    let y1 = cy + rad * lim;
    svg.push_str(&format!(
        r#"<rect x="{:.1}" y="{:.1}" width="{:.1}" height="{:.1}" fill="none" stroke="{}" stroke-width="1"/>"#,
        x0, y0, x1 - x0, y1 - y0, style.grid_color
    ));
    svg.push_str(&format!(
        r#"<line x1="{:.1}" y1="{:.1}" x2="{:.1}" y2="{:.1}" stroke="{}" stroke-dasharray="4,3"/>"#,
        x0, cy, x1, cy, style.grid_color
    ));
    svg.push_str(&format!(
        r#"<line x1="{:.1}" y1="{:.1}" x2="{:.1}" y2="{:.1}" stroke="{}" stroke-dasharray="4,3"/>"#,
        cx, y0, cx, y1, style.grid_color
    ));
    svg.push_str(&format!(
        r##"<circle cx="{:.1}" cy="{:.1}" r="{:.1}" fill="none" stroke="#94a3b8" stroke-width="1.2" stroke-dasharray="5,4"/>"##,
        cx, cy, rad
    ));

    let (cz, cp) = draw_pz_markers(&mut svg, h, cx, cy, rad, lim, 5.5, style);
    let clip_note = if cz + cp > 0 {
        format!("   |   clipped outside ±{:.1}: {}z, {}p", lim, cz, cp)
    } else {
        String::new()
    };

    svg.push_str(&format!(
        r##"<text x="{:.1}" y="{:.1}" text-anchor="middle" font-size="{:.1}" fill="#475569">Real(z)   |   o = zeros ({})   x = poles ({}){}</text>"##,
        cx, h_px - 12.0, style.font_size - 1.5, h.zeros.len(), h.poles.len(), clip_note
    ));
    svg.push_str("</svg>");
    svg
}

/// Summary metrics + SVG returned by `DocumentNTF`.
#[derive(Clone, Debug)]
pub struct DocumentNtfOutput {
    pub svg: String,
    pub h_inf: f64,
    pub inband_rms_gain_db: f64,
    pub ntf_l1_norm: f64,
    pub freqs: Vec<f64>,
    pub ntf_mag_db: Vec<f64>,
    pub stf_mag_db: Option<Vec<f64>>,
}

/// MATLAB `DocumentNTF(ABCD_or_ntf, osr=64, f0=0, quadrature=false)`:
/// Produces a 2-panel SVG (Pole-Zero map + NTF/STF magnitude response in dB with highlighted
/// signal band) alongside numerical metrics.
pub fn document_ntf(
    ntf: &Zpk,
    stf: Option<&Zpk>,
    osr: f64,
    f0: f64,
    quadrature: bool,
    style: &FigureStyle,
) -> DocumentNtfOutput {
    let freqs = ds_freq(osr, f0, quadrature);
    let zs: Vec<C64> = freqs.iter().map(|&f| C64::cis(2.0 * PI * f)).collect();
    let ntf_vals = eval_zpk(ntf, &zs);
    let ntf_mag_db: Vec<f64> = ntf_vals
        .iter()
        .map(|&v| crate::lti::dbv_c64(v).clamp(-140.0, 400.0))
        .collect();
    let stf_mag_db: Option<Vec<f64>> = stf.map(|s| {
        eval_zpk(s, &zs)
            .iter()
            .map(|&v| crate::lti::dbv_c64(v).clamp(-140.0, 400.0))
            .collect()
    });

    let (f1, f2) = ds_f1f2(osr, f0, quadrature);
    let ib_rms = rms_gain(ntf, f1, f2, 128);
    let ib_db = dbv(ib_rms);
    let h_inf = ntf.h_inf(quadrature);
    let l1 = ntf_l1_norm(ntf, 100);

    let w = 960.0;
    let h_px = 400.0;
    let mut svg = svg_header(w, h_px, &style.bg_color);

    let h_inf_str = if h_inf.is_finite() {
        format!("{:.3} ({:.2} dB)", h_inf, dbv(h_inf))
    } else {
        "unbounded".to_string()
    };
    let ib_str = if ib_rms == 0.0 {
        "-inf (zero)".to_string()
    } else if ib_db.is_finite() {
        format!("{:.2} dB", ib_db)
    } else {
        "unbounded".to_string()
    };
    let l1_str = if l1.is_finite() {
        format!("{:.3}", l1)
    } else {
        "unbounded".to_string()
    };
    svg.push_str(&format!(
        r#"<text x="480" y="26" text-anchor="middle" font-size="14" font-weight="600" fill="{}">DocumentNTF — Order {}, OSR={:.0}, f0={:.3} | H_inf={}, RMS In-Band={}, ||h_ntf||_1={}</text>"#,
        style.fg_color, ntf.order(), osr, f0, h_inf_str, ib_str, l1_str
    ));

    // Left panel: Pole-Zero plot
    let cx = 200.0;
    let cy = 215.0;
    let rad = 115.0;
    let lim = 1.25;
    svg.push_str(&format!(
        r##"<rect x="{:.1}" y="{:.1}" width="{:.1}" height="{:.1}" fill="#f8fafc" stroke="{}"/>"##,
        cx - rad * lim, cy - rad * lim, 2.0 * rad * lim, 2.0 * rad * lim, style.grid_color
    ));
    svg.push_str(&format!(
        r#"<line x1="{:.1}" y1="{:.1}" x2="{:.1}" y2="{:.1}" stroke="{}"/>"#,
        cx - rad * lim, cy, cx + rad * lim, cy, style.grid_color
    ));
    svg.push_str(&format!(
        r#"<line x1="{:.1}" y1="{:.1}" x2="{:.1}" y2="{:.1}" stroke="{}"/>"#,
        cx, cy - rad * lim, cx, cy + rad * lim, style.grid_color
    ));
    svg.push_str(&format!(
        r##"<circle cx="{:.1}" cy="{:.1}" r="{:.1}" fill="none" stroke="#94a3b8" stroke-dasharray="4,3"/>"##,
        cx, cy, rad
    ));
    let (cz, cp) = draw_pz_markers(&mut svg, ntf, cx, cy, rad, lim, 4.5, style);
    let pz_caption = if cz + cp > 0 {
        format!("Pole-Zero Map (clipped: {}z, {}p)", cz, cp)
    } else {
        "Pole-Zero Map (z-plane)".to_string()
    };
    svg.push_str(&format!(
        r##"<text x="{:.1}" y="382" text-anchor="middle" font-size="11" fill="#475569">{}</text>"##,
        cx, pz_caption
    ));

    // Right panel: Frequency response (dB)
    let px0 = 420.0;
    let px1 = 930.0;
    let py0 = 60.0;
    let py1 = 350.0;
    let f_lo = if quadrature { -0.5 } else { 0.0 };
    let f_hi = 0.5;
    let y_lo = -120.0;
    let y_hi = 20.0;

    svg.push_str(&format!(
        r##"<rect x="{:.1}" y="{:.1}" width="{:.1}" height="{:.1}" fill="#f8fafc" stroke="{}"/>"##,
        px0, py0, px1 - px0, py1 - py0, style.grid_color
    ));
    let bx0 = map_lin(f1.clamp(f_lo, f_hi), f_lo, f_hi, px0, px1);
    let bx1 = map_lin(f2.clamp(f_lo, f_hi), f_lo, f_hi, px0, px1);
    svg.push_str(&format!(
        r##"<rect x="{:.1}" y="{:.1}" width="{:.1}" height="{:.1}" fill="#dbeafe" opacity="0.6"/>"##,
        bx0, py0, (bx1 - bx0).max(2.0), py1 - py0
    ));

    for (yv, lbl) in axis_labels(y_lo, y_hi, 20.0) {
        let py = map_lin(yv, y_lo, y_hi, py1, py0);
        svg.push_str(&format!(
            r#"<line x1="{:.1}" y1="{:.1}" x2="{:.1}" y2="{:.1}" stroke="{}"/>"#,
            px0, py, px1, py, style.grid_color
        ));
        svg.push_str(&format!(
            r##"<text x="{:.1}" y="{:.1}" text-anchor="end" font-size="10" fill="#475569">{}</text>"##,
            px0 - 6.0, py + 3.5, lbl
        ));
    }
    let f_step = if quadrature { 0.25 } else { 0.1 };
    for (fv, lbl) in axis_labels(f_lo, f_hi, f_step) {
        let px = map_lin(fv, f_lo, f_hi, px0, px1);
        svg.push_str(&format!(
            r#"<line x1="{:.1}" y1="{:.1}" x2="{:.1}" y2="{:.1}" stroke="{}"/>"#,
            px, py0, px, py1, style.grid_color
        ));
        svg.push_str(&format!(
            r##"<text x="{:.1}" y="{:.1}" text-anchor="middle" font-size="10" fill="#475569">{}</text>"##,
            px, py1 + 16.0, lbl
        ));
    }

    let ntf_path = polyline_path(&freqs, &ntf_mag_db, f_lo, f_hi, y_lo, y_hi, px0, px1, py0, py1);
    svg.push_str(&format!(
        r#"<path d="{}" fill="none" stroke="{}" stroke-width="{:.1}"/>"#,
        ntf_path, style.accent_primary, style.line_width
    ));
    if let Some(ref stf_db) = stf_mag_db {
        let stf_path = polyline_path(&freqs, stf_db, f_lo, f_hi, y_lo, y_hi, px0, px1, py0, py1);
        svg.push_str(&format!(
            r#"<path d="{}" fill="none" stroke="{}" stroke-width="{:.1}" stroke-dasharray="6,3"/>"#,
            stf_path, style.accent_tertiary, style.line_width
        ));
    }
    svg.push_str(&format!(
        r##"<text x="{:.1}" y="382" text-anchor="middle" font-size="11" fill="#475569">Normalized Frequency (f / f_s)   |   Blue = NTF (dB){}</text>"##,
        0.5 * (px0 + px1),
        if stf.is_some() { "   Green dashed = STF (dB)" } else { "" }
    ));
    svg.push_str("</svg>");

    DocumentNtfOutput {
        svg,
        h_inf,
        inband_rms_gain_db: ib_db,
        ntf_l1_norm: l1,
        freqs,
        ntf_mag_db,
        stf_mag_db,
    }
}

/// Output of `plotExampleSpectrum`.
#[derive(Clone, Debug)]
pub struct SpectrumPlotOutput {
    pub svg: String,
    pub snr_db: f64,
    pub freqs: Vec<f64>,
    /// Windowed bin power in dBFS / NBW (Hann NBW = 1.5 / N_fft).
    pub bin_power_db: Vec<f64>,
}

fn spectrum_from_bitstream(
    v: &[f64],
    n_settle: usize,
    n_fft: usize,
    m_steps: usize,
    osr: f64,
    f0: f64,
    f1: f64,
    f2: f64,
    f1_bin: usize,
    f2_bin: usize,
    sig_bin: usize,
    style: &FigureStyle,
) -> SpectrumPlotOutput {
    let win = ds_hann(n_fft);
    // Coherent Hann window gain for full-scale sine of amplitude m_steps
    let win_norm = 0.5 * (n_fft as f64) * (m_steps.max(1) as f64) * 0.5;
    let windowed: Vec<f64> = (0..n_fft)
        .map(|i| v[n_settle + i] * win[i] / win_norm)
        .collect();
    let spec = fft_real(&windowed);
    let snr_db = calculate_snr(&spec[f1_bin..=f2_bin], sig_bin.saturating_sub(f1_bin), 1);

    let (f_sm, p_sm) = logsmooth(&spec, sig_bin, 8, 2);
    let svg = plot_spectrum_svg(
        &f_sm,
        &p_sm,
        &format!("Output Spectrum (OSR={:.0}, N={}, SNR={:.2} dB)", osr, n_fft, snr_db),
        f0 == 0.0,
        f1,
        f2,
        style,
    );

    SpectrumPlotOutput {
        svg,
        snr_db,
        freqs: f_sm,
        bin_power_db: p_sm,
    }
}

fn validate_example_spectrum_band(osr: f64, f0: f64, n_fft: usize) -> Result<(f64, f64, usize, usize, usize), String> {
    if !osr.is_finite() || osr <= 1.0 {
        return Err(format!("plotExampleSpectrum: osr must be finite and > 1, got {}", osr));
    }
    if !f0.is_finite() || !(0.0..0.5).contains(&f0) {
        return Err(format!("plotExampleSpectrum: f0 must be in [0, 0.5), got {}", f0));
    }
    let (f1, f2) = ds_f1f2(osr, f0, false);
    if f1 < 0.0 || f2 > 0.5 || f2 <= f1 {
        return Err(format!(
            "plotExampleSpectrum: invalid signal band [{}, {}] for osr={}, f0={}",
            f1, f2, osr, f0
        ));
    }
    let f1_bin = ((f1 * (n_fft as f64)).round() as usize).max(1);
    let f2_bin = ((f2 * (n_fft as f64)).round() as usize).min(n_fft / 2 - 1);
    if f1_bin >= f2_bin || f2_bin <= f1_bin + 2 {
        return Err(format!(
            "plotExampleSpectrum: OSR={} produces too few FFT bins ({}..={}) at N={}",
            osr, f1_bin, f2_bin, n_fft
        ));
    }
    let sig_bin = if f0 == 0.0 {
        let b = ((f2_bin as f64) / 3.0).round() as usize;
        let b = b.max(5);
        let odd_b = if b % 2 == 0 { b + 1 } else { b };
        odd_b.clamp(f1_bin + 1, f2_bin - 1)
    } else {
        let mid = (f1_bin + f2_bin) / 2;
        let odd_b = if mid % 2 == 0 { mid + 1 } else { mid };
        odd_b.clamp(f1_bin + 1, f2_bin - 1)
    };
    Ok((f1, f2, f1_bin, f2_bin, sig_bin))
}

/// Fallible, domain-validated `plotExampleSpectrum(ntf, M=1, osr=64, f0=0)` (resolving F03).
pub fn try_plot_example_spectrum(
    ntf: &Zpk,
    m_steps: usize,
    osr: f64,
    f0: f64,
    style: &FigureStyle,
) -> Result<SpectrumPlotOutput, String> {
    if m_steps == 0 || m_steps > 4096 {
        return Err(format!("plotExampleSpectrum: M must be in 1..=4096, got {}", m_steps));
    }
    let nlev = m_steps + 1;
    let n_fft = 8192usize;
    let n_settle = 100usize;
    let (f1, f2, f1_bin, f2_bin, sig_bin) = validate_example_spectrum_band(osr, f0, n_fft)?;
    let fin = (sig_bin as f64) / (n_fft as f64);
    let amp = 0.5 * (m_steps as f64);
    let u: Vec<f64> = (0..(n_fft + n_settle))
        .map(|t| amp * (2.0 * PI * fin * (t as f64)).sin())
        .collect();
    let sim = crate::simulation::try_simulate_dsm_ntf_opts(&u, ntf, nlev, None, false)?;
    Ok(spectrum_from_bitstream(
        &sim.v, n_settle, n_fft, m_steps, osr, f0, f1, f2, f1_bin, f2_bin, sig_bin, style,
    ))
}

/// MATLAB `plotExampleSpectrum(ntf, M=1, osr=64, f0=0)`:
/// Simulates `ntf` (`nlev = M + 1`), computes its Hann-windowed bin power spectrum, and renders SVG.
pub fn plot_example_spectrum(
    ntf: &Zpk,
    m_steps: usize,
    osr: f64,
    f0: f64,
    style: &FigureStyle,
) -> SpectrumPlotOutput {
    try_plot_example_spectrum(ntf, m_steps.max(1), osr, f0, style)
        .expect("plotExampleSpectrum invalid parameters")
}

/// Fallible, domain-validated state-space `plotExampleSpectrum(ABCD, M=1, osr=64, f0=0)`.
pub fn try_plot_example_spectrum_abcd(
    abcd: &Matrix,
    m_steps: usize,
    osr: f64,
    f0: f64,
    style: &FigureStyle,
) -> Result<SpectrumPlotOutput, String> {
    if m_steps == 0 || m_steps > 4096 {
        return Err(format!("plotExampleSpectrum: M must be in 1..=4096, got {}", m_steps));
    }
    let nlev = m_steps + 1;
    let n_fft = 8192usize;
    let n_settle = 100usize;
    let (f1, f2, f1_bin, f2_bin, sig_bin) = validate_example_spectrum_band(osr, f0, n_fft)?;
    let fin = (sig_bin as f64) / (n_fft as f64);
    let amp = 0.5 * (m_steps as f64);
    let u: Vec<f64> = (0..(n_fft + n_settle))
        .map(|t| amp * (2.0 * PI * fin * (t as f64)).sin())
        .collect();
    let sim = crate::simulation::try_simulate_dsm_abcd_opts(&u, abcd, nlev, None, false)?;
    Ok(spectrum_from_bitstream(
        &sim.v, n_settle, n_fft, m_steps, osr, f0, f1, f2, f1_bin, f2_bin, sig_bin, style,
    ))
}

/// Simulates an actual state-space `ABCD` modulator (preserving its real STF and state scaling!)
/// and renders its Hann-windowed bin power spectrum SVG (P2-7).
pub fn plot_example_spectrum_abcd(
    abcd: &Matrix,
    m_steps: usize,
    osr: f64,
    f0: f64,
    style: &FigureStyle,
) -> SpectrumPlotOutput {
    try_plot_example_spectrum_abcd(abcd, m_steps.max(1), osr, f0, style)
        .expect("plotExampleSpectrum(ABCD) invalid parameters")
}

/// Render a spectrum SVG (log-frequency for lowpass, linear-frequency for bandpass).
/// Labels y-axis accurately as windowed bin power (`dBFS / NBW`) rather than raw PSD/Hz (P3-1).
pub fn plot_spectrum_svg(
    freqs: &[f64],
    bin_power_db: &[f64],
    title: &str,
    log_x: bool,
    f1: f64,
    f2: f64,
    style: &FigureStyle,
) -> String {
    let w = style.width;
    let h = style.height;
    let px0 = 64.0;
    let px1 = w - 24.0;
    let py0 = 42.0;
    let py1 = h - 46.0;
    let y_lo = -140.0;
    let y_hi = 10.0;

    let mut svg = svg_header(w, h, &style.bg_color);
    svg.push_str(&format!(
        r#"<text x="{:.1}" y="24" text-anchor="middle" font-size="{:.1}" font-weight="600" fill="{}">{}</text>"#,
        w * 0.5, style.font_size + 1.0, style.fg_color, xml_escape(title)
    ));
    svg.push_str(&format!(
        r##"<rect x="{:.1}" y="{:.1}" width="{:.1}" height="{:.1}" fill="#f8fafc" stroke="{}"/>"##,
        px0, py0, px1 - px0, py1 - py0, style.grid_color
    ));

    let x_vals: Vec<f64> = if log_x {
        freqs.iter().map(|&f| f.max(1e-5).log10()).collect()
    } else {
        freqs.to_vec()
    };
    let (x_lo, x_hi) = if log_x { (-4.0, -0.30103) } else { (0.0, 0.5) };

    let b0 = if log_x { f1.max(1e-4).log10() } else { f1 };
    let b1 = if log_x { f2.max(1e-4).log10() } else { f2 };
    let bx0 = map_lin(b0.clamp(x_lo, x_hi), x_lo, x_hi, px0, px1);
    let bx1 = map_lin(b1.clamp(x_lo, x_hi), x_lo, x_hi, px0, px1);
    svg.push_str(&format!(
        r##"<rect x="{:.1}" y="{:.1}" width="{:.1}" height="{:.1}" fill="#dbeafe" opacity="0.5"/>"##,
        bx0, py0, (bx1 - bx0).max(2.0), py1 - py0
    ));

    for (yv, lbl) in axis_labels(y_lo, y_hi, 20.0) {
        let py = map_lin(yv, y_lo, y_hi, py1, py0);
        svg.push_str(&format!(
            r#"<line x1="{:.1}" y1="{:.1}" x2="{:.1}" y2="{:.1}" stroke="{}"/>"#,
            px0, py, px1, py, style.grid_color
        ));
        svg.push_str(&format!(
            r##"<text x="{:.1}" y="{:.1}" text-anchor="end" font-size="10" fill="#475569">{}</text>"##,
            px0 - 6.0, py + 3.5, lbl
        ));
    }

    let path = polyline_path(&x_vals, bin_power_db, x_lo, x_hi, y_lo, y_hi, px0, px1, py0, py1);
    svg.push_str(&format!(
        r#"<path d="{}" fill="none" stroke="{}" stroke-width="1.4"/>"#,
        path, style.accent_primary
    ));
    svg.push_str(&format!(
        r##"<text x="{:.1}" y="{:.1}" text-anchor="middle" font-size="11" fill="#475569">{}</text>"##,
        0.5 * (px0 + px1),
        h - 12.0,
        if log_x {
            "log10(f / f_s)   |   Windowed Bin Power (dBFS / NBW)"
        } else {
            "Normalized Frequency (f / f_s)   |   Windowed Bin Power (dBFS / NBW)"
        }
    ));
    svg.push_str("</svg>");
    svg
}

/// Render SNR vs. Input Amplitude SVG comparing `simulateSNR` and optional `predictSNR`.
pub fn plot_snr_svg(
    sim: &SnrSweepResult,
    pred: Option<&PredictSnrResult>,
    title: &str,
    style: &FigureStyle,
) -> String {
    let w = style.width;
    let h = style.height;
    let px0 = 64.0;
    let px1 = w - 24.0;
    let py0 = 42.0;
    let py1 = h - 46.0;
    let x_lo = sim.amp.iter().copied().fold(f64::INFINITY, f64::min).min(-120.0);
    let x_hi = sim.amp.iter().copied().fold(f64::NEG_INFINITY, f64::max).max(0.0);
    let y_lo = 0.0;
    let y_hi = (sim.peak_snr + 15.0).max(100.0).min(160.0);

    let mut svg = svg_header(w, h, &style.bg_color);
    svg.push_str(&format!(
        r#"<text x="{:.1}" y="24" text-anchor="middle" font-size="{:.1}" font-weight="600" fill="{}">{} (Peak SNR = {:.2} dB @ {:.1} dBFS)</text>"#,
        w * 0.5, style.font_size + 1.0, style.fg_color, xml_escape(title), sim.peak_snr, sim.peak_amp
    ));
    svg.push_str(&format!(
        r##"<rect x="{:.1}" y="{:.1}" width="{:.1}" height="{:.1}" fill="#f8fafc" stroke="{}"/>"##,
        px0, py0, px1 - px0, py1 - py0, style.grid_color
    ));

    for (yv, lbl) in axis_labels(y_lo, y_hi, 20.0) {
        let py = map_lin(yv, y_lo, y_hi, py1, py0);
        svg.push_str(&format!(
            r#"<line x1="{:.1}" y1="{:.1}" x2="{:.1}" y2="{:.1}" stroke="{}"/>"#,
            px0, py, px1, py, style.grid_color
        ));
        svg.push_str(&format!(
            r##"<text x="{:.1}" y="{:.1}" text-anchor="end" font-size="10" fill="#475569">{}</text>"##,
            px0 - 6.0, py + 3.5, lbl
        ));
    }
    for (xv, lbl) in axis_labels(x_lo, x_hi, 20.0) {
        let px = map_lin(xv, x_lo, x_hi, px0, px1);
        svg.push_str(&format!(
            r#"<line x1="{:.1}" y1="{:.1}" x2="{:.1}" y2="{:.1}" stroke="{}"/>"#,
            px, py0, px, py1, style.grid_color
        ));
        svg.push_str(&format!(
            r##"<text x="{:.1}" y="{:.1}" text-anchor="middle" font-size="10" fill="#475569">{}</text>"##,
            px, py1 + 15.0, lbl
        ));
    }

    if let Some(pr) = pred {
        let p_path = polyline_path(&pr.amp, &pr.snr, x_lo, x_hi, y_lo, y_hi, px0, px1, py0, py1);
        svg.push_str(&format!(
            r#"<path d="{}" fill="none" stroke="{}" stroke-width="1.8" stroke-dasharray="5,3"/>"#,
            p_path, style.accent_secondary
        ));
    }
    let s_path = polyline_path(&sim.amp, &sim.snr, x_lo, x_hi, y_lo, y_hi, px0, px1, py0, py1);
    svg.push_str(&format!(
        r#"<path d="{}" fill="none" stroke="{}" stroke-width="2.0"/>"#,
        s_path, style.accent_primary
    ));
    for (&a, &s) in sim.amp.iter().zip(sim.snr.iter()) {
        if s.is_finite() {
            let px = map_lin(a.clamp(x_lo, x_hi), x_lo, x_hi, px0, px1);
            let py = map_lin(s.clamp(y_lo, y_hi), y_lo, y_hi, py1, py0);
            svg.push_str(&format!(
                r#"<circle cx="{:.1}" cy="{:.1}" r="3.0" fill="{}"/>"#,
                px, py, style.accent_primary
            ));
        }
    }
    svg.push_str(&format!(
        r##"<text x="{:.1}" y="{:.1}" text-anchor="middle" font-size="11" fill="#475569">Input Level (dBFS)   |   Solid = Simulated SNR{}</text>"##,
        0.5 * (px0 + px1),
        h - 12.0,
        if pred.is_some() { "   Dashed = Predicted SNR (Ardalan-Paulos)" } else { "" }
    ));
    svg.push_str("</svg>");
    svg
}

/// MATLAB `lollipop(x, y)`: stem/lollipop discrete sequence plot as SVG.
pub fn lollipop_svg(x: &[f64], y: &[f64], title: &str, style: &FigureStyle) -> String {
    let w = style.width;
    let h = style.height;
    let px0 = 64.0;
    let px1 = w - 24.0;
    let py0 = 42.0;
    let py1 = h - 46.0;
    let x_lo = x.iter().copied().fold(f64::INFINITY, f64::min).min(0.0);
    let x_hi = x.iter().copied().fold(f64::NEG_INFINITY, f64::max).max(1.0);
    let y_min = y.iter().copied().fold(0.0_f64, f64::min);
    let y_max = y.iter().copied().fold(0.0_f64, f64::max);
    let pad = 0.1 * (y_max - y_min).max(1e-3);
    let y_lo = y_min - pad;
    let y_hi = y_max + pad;
    let py_zero = map_lin(0.0, y_lo, y_hi, py1, py0);

    let mut svg = svg_header(w, h, &style.bg_color);
    svg.push_str(&format!(
        r#"<text x="{:.1}" y="24" text-anchor="middle" font-size="{:.1}" font-weight="600" fill="{}">{}</text>"#,
        w * 0.5, style.font_size + 1.0, style.fg_color, xml_escape(title)
    ));
    svg.push_str(&format!(
        r##"<rect x="{:.1}" y="{:.1}" width="{:.1}" height="{:.1}" fill="#f8fafc" stroke="{}"/>"##,
        px0, py0, px1 - px0, py1 - py0, style.grid_color
    ));
    svg.push_str(&format!(
        r##"<line x1="{:.1}" y1="{:.1}" x2="{:.1}" y2="{:.1}" stroke="#94a3b8"/>"##,
        px0, py_zero, px1, py_zero
    ));

    for (&xi, &yi) in x.iter().zip(y.iter()) {
        if !xi.is_finite() || !yi.is_finite() {
            continue;
        }
        let px = map_lin(xi, x_lo, x_hi, px0, px1);
        let py = map_lin(yi, y_lo, y_hi, py1, py0);
        svg.push_str(&format!(
            r#"<line x1="{:.2}" y1="{:.2}" x2="{:.2}" y2="{:.2}" stroke="{}" stroke-width="1.5"/>"#,
            px, py_zero, px, py, style.accent_primary
        ));
        svg.push_str(&format!(
            r#"<circle cx="{:.2}" cy="{:.2}" r="3.5" fill="{}"/>"#,
            px, py, style.accent_primary
        ));
    }
    svg.push_str("</svg>");
    svg
}

/// MATLAB `plotUsage(sv)`: renders the `M x N_show` DAC element selection matrix raster as SVG.
pub fn plot_usage_svg(sv: &[Vec<i8>], max_samples: usize, title: &str, style: &FigureStyle) -> String {
    let m = sv.len();
    let n = if m > 0 { sv[0].len().min(max_samples) } else { 0 };
    let w = style.width;
    let h = style.height;
    let px0 = 56.0;
    let px1 = w - 24.0;
    let py0 = 42.0;
    let py1 = h - 40.0;
    let mut svg = svg_header(w, h, &style.bg_color);
    svg.push_str(&format!(
        r#"<text x="{:.1}" y="24" text-anchor="middle" font-size="{:.1}" font-weight="600" fill="{}">{}</text>"#,
        w * 0.5, style.font_size + 1.0, style.fg_color, xml_escape(title)
    ));
    svg.push_str(&format!(
        r##"<rect x="{:.1}" y="{:.1}" width="{:.1}" height="{:.1}" fill="#f8fafc" stroke="{}"/>"##,
        px0, py0, px1 - px0, py1 - py0, style.grid_color
    ));
    if m > 0 && n > 0 {
        let cw = (px1 - px0) / (n as f64);
        let ch = (py1 - py0) / (m as f64);
        for (e, row) in sv.iter().enumerate() {
            for t in 0..n {
                if row[t] != 0 {
                    let x = px0 + (t as f64) * cw;
                    let y = py1 - ((e + 1) as f64) * ch;
                    svg.push_str(&format!(
                        r#"<rect x="{:.2}" y="{:.2}" width="{:.2}" height="{:.2}" fill="{}"/>"#,
                        x, y, (cw - 0.5).max(1.0), (ch - 1.0).max(1.0), style.accent_primary
                    ));
                }
            }
        }
    }
    svg.push_str("</svg>");
    svg
}

/// MATLAB `dsiPlot` / `polyplot` / `edgeplot`:
/// Renders a 2D Positively Invariant Set convex polygon (and optional state trajectory cloud) as SVG.
pub fn dsi_plot_svg(hull: &[Pt2], cloud: Option<&[Pt2]>, title: &str, style: &FigureStyle) -> String {
    let w = style.width.min(540.0);
    let h = w;
    let px0 = 56.0;
    let px1 = w - 24.0;
    let py0 = 44.0;
    let py1 = h - 44.0;

    let mut x_lo = f64::INFINITY;
    let mut x_hi = f64::NEG_INFINITY;
    let mut y_lo = f64::INFINITY;
    let mut y_hi = f64::NEG_INFINITY;
    for p in hull {
        x_lo = x_lo.min(p[0]);
        x_hi = x_hi.max(p[0]);
        y_lo = y_lo.min(p[1]);
        y_hi = y_hi.max(p[1]);
    }
    let dx = 0.12 * (x_hi - x_lo).max(1e-3);
    let dy = 0.12 * (y_hi - y_lo).max(1e-3);
    x_lo -= dx;
    x_hi += dx;
    y_lo -= dy;
    y_hi += dy;

    let mut svg = svg_header(w, h, &style.bg_color);
    svg.push_str(&format!(
        r#"<text x="{:.1}" y="24" text-anchor="middle" font-size="{:.1}" font-weight="600" fill="{}">{}</text>"#,
        w * 0.5, style.font_size + 1.0, style.fg_color, xml_escape(title)
    ));
    svg.push_str(&format!(
        r##"<rect x="{:.1}" y="{:.1}" width="{:.1}" height="{:.1}" fill="#f8fafc" stroke="{}"/>"##,
        px0, py0, px1 - px0, py1 - py0, style.grid_color
    ));

    if let Some(pts) = cloud {
        let stride = (pts.len() / 600).max(1);
        for p in pts.iter().step_by(stride) {
            let px = map_lin(p[0], x_lo, x_hi, px0, px1);
            let py = map_lin(p[1], y_lo, y_hi, py1, py0);
            svg.push_str(&format!(
                r##"<circle cx="{:.1}" cy="{:.1}" r="1.4" fill="#94a3b8" opacity="0.6"/>"##,
                px, py
            ));
        }
    }

    if !hull.is_empty() {
        let mut pts_str = String::new();
        for p in hull {
            let px = map_lin(p[0], x_lo, x_hi, px0, px1);
            let py = map_lin(p[1], y_lo, y_hi, py1, py0);
            pts_str.push_str(&format!("{:.2},{:.2} ", px, py));
        }
        svg.push_str(&format!(
            r##"<polygon points="{}" fill="#dbeafe" fill-opacity="0.35" stroke="{}" stroke-width="2.0"/>"##,
            pts_str.trim(),
            style.accent_primary
        ));
    }
    svg.push_str("</svg>");
    svg
}

/// MATLAB `bilogplot`:
/// Dual-sided log-frequency bandpass magnitude plot centered at `f0`.
pub fn bilogplot_svg(
    freqs: &[f64],
    mag_db: &[f64],
    f0: f64,
    title: &str,
    style: &FigureStyle,
) -> String {
    let w = style.width;
    let h = style.height;
    let px0 = 56.0;
    let px_mid = 0.5 * (px0 + w - 24.0);
    let px1 = w - 24.0;
    let py0 = 42.0;
    let py1 = h - 44.0;
    let y_lo = -120.0;
    let y_hi = 10.0;

    let mut svg = svg_header(w, h, &style.bg_color);
    svg.push_str(&format!(
        r#"<text x="{:.1}" y="24" text-anchor="middle" font-size="{:.1}" font-weight="600" fill="{}">{}</text>"#,
        w * 0.5, style.font_size + 1.0, style.fg_color, xml_escape(title)
    ));
    svg.push_str(&format!(
        r##"<rect x="{:.1}" y="{:.1}" width="{:.1}" height="{:.1}" fill="#f8fafc" stroke="{}"/>"##,
        px0, py0, px1 - px0, py1 - py0, style.grid_color
    ));
    svg.push_str(&format!(
        r##"<line x1="{:.1}" y1="{:.1}" x2="{:.1}" y2="{:.1}" stroke="#64748b" stroke-dasharray="4,3"/>"##,
        px_mid, py0, px_mid, py1
    ));

    let log_min = -4.0;
    let log_max = -0.6;
    let mut lx = Vec::new();
    let mut ly = Vec::new();
    let mut rx = Vec::new();
    let mut ry = Vec::new();
    for (&f, &m) in freqs.iter().zip(mag_db.iter()) {
        let df = (f - f0).abs();
        if df < 1e-4 {
            continue;
        }
        let ld = df.log10().clamp(log_min, log_max);
        if f < f0 {
            lx.push(-ld);
            ly.push(m);
        } else {
            rx.push(ld);
            ry.push(m);
        }
    }
    let lpath = polyline_path(&lx, &ly, -log_max, -log_min, y_lo, y_hi, px0, px_mid, py0, py1);
    let rpath = polyline_path(&rx, &ry, log_min, log_max, y_lo, y_hi, px_mid, px1, py0, py1);
    svg.push_str(&format!(
        r#"<path d="{}" fill="none" stroke="{}" stroke-width="1.6"/>"#,
        lpath, style.accent_primary
    ));
    svg.push_str(&format!(
        r#"<path d="{}" fill="none" stroke="{}" stroke-width="1.6"/>"#,
        rpath, style.accent_primary
    ));
    svg.push_str("</svg>");
    svg
}

fn xml_escape(s: &str) -> String {
    s.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
}

#[allow(dead_code)]
fn _keep_imports() {
    let _ = (dbp(1.0), undbv(0.0));
}
