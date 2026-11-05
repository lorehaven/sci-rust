//! Cross-spectral estimates: `csd`, `coherence`, `spectrogram` (real input, one-sided), and the Lomb-Scargle periodogram.

use num_core::Complex;
use num_rs::fft::{self, Norm};
use num_rs::ndarray::NdArray;

use super::misc::{Scaling, SegmentDetrend, Trend, detrend};
use super::windows::{Window, get_window};
use crate::{ErrorKind, NumError, Result};

fn value_error(message: impl Into<String>) -> NumError {
    NumError::new(ErrorKind::Value, message)
}

/// The parameters shared by the segment-based estimates.
#[derive(Clone, Copy, Debug)]
pub struct SpectralOptions {
    /// The sampling frequency (`1`).
    pub fs: f64,
    /// The window (`Hann`; the spectrogram's own default is `Tukey(0.25)`).
    pub window: Window,
    /// The segment length (`256`, or the signal length if shorter).
    pub nperseg: Option<usize>,
    /// The overlap (half a segment; an eighth for the spectrogram).
    pub noverlap: Option<usize>,
    /// The length of the transform (the segment length).
    pub nfft: Option<usize>,
    /// What is removed from each segment.
    pub detrend: SegmentDetrend,
    /// Density or spectrum.
    pub scaling: Scaling,
}

impl Default for SpectralOptions {
    fn default() -> Self {
        Self {
            fs: 1.0,
            window: Window::Hann,
            nperseg: None,
            noverlap: None,
            nfft: None,
            detrend: SegmentDetrend::Constant,
            scaling: Scaling::Density,
        }
    }
}

struct Layout {
    nperseg: usize,
    step: usize,
    nfft: usize,
    win: Vec<f64>,
    scale: f64,
}

fn layout(
    n: usize,
    o: &SpectralOptions,
    default_overlap: impl Fn(usize) -> usize,
) -> Result<Layout> {
    let nperseg = o.nperseg.unwrap_or(256).min(n);
    if nperseg == 0 {
        return Err(value_error("nperseg must be positive"));
    }
    let noverlap = o.noverlap.unwrap_or_else(|| default_overlap(nperseg));
    if noverlap >= nperseg {
        return Err(value_error("noverlap must be less than nperseg."));
    }
    let nfft = o.nfft.unwrap_or(nperseg);
    if nfft < nperseg {
        return Err(value_error(
            "nfft must be greater than or equal to nperseg.",
        ));
    }
    let win = get_window(o.window, nperseg, true)?;
    let scale = match o.scaling {
        Scaling::Density => 1.0 / (o.fs * win.iter().map(|w| w * w).sum::<f64>()),
        Scaling::Spectrum => 1.0 / win.iter().sum::<f64>().powi(2),
    };
    Ok(Layout {
        nperseg,
        step: nperseg - noverlap,
        nfft,
        win,
        scale,
    })
}

/// The spectra of the segments of `x`: one vector of `nfft/2 + 1` bins per segment.
fn segment_spectra(x: &[f64], l: &Layout, kind: SegmentDetrend) -> Result<Vec<Vec<Complex<f64>>>> {
    let nseg = (x.len() - (l.nperseg - l.step)) / l.step;
    (0..nseg)
        .map(|s| {
            let seg = &x[s * l.step..s * l.step + l.nperseg];
            let seg: Vec<f64> = match kind {
                SegmentDetrend::Constant => detrend(seg, Trend::Constant)?,
                SegmentDetrend::Linear => detrend(seg, Trend::Linear)?,
                SegmentDetrend::None => seg.to_vec(),
            };
            let w: Vec<f64> = seg.iter().zip(&l.win).map(|(a, b)| a * b).collect();
            Ok(fft::rfft(&NdArray::from_values(w), Some(l.nfft), -1, Norm::Backward)?.to_vec())
        })
        .collect()
}

fn one_sided_gain(nfft: usize, nfreq: usize) -> impl Fn(usize) -> f64 {
    let last = if nfft.is_multiple_of(2) {
        nfreq - 1
    } else {
        nfreq
    };
    move |k| if k > 0 && k < last { 2.0 } else { 1.0 }
}

/// `scipy.signal.csd(x, y, ...)`: the cross power spectral density `conj(X) Y`, averaged over segments; returns
/// `(frequencies, real part, imaginary part)`.
///
/// # Errors
/// `ValueError` for different lengths or bad segment parameters.
pub fn csd(x: &[f64], y: &[f64], o: &SpectralOptions) -> Result<(Vec<f64>, Vec<f64>, Vec<f64>)> {
    if x.len() != y.len() {
        return Err(value_error("x and y must be the same length"));
    }
    let l = layout(x.len(), o, |p| p / 2)?;
    let (sx, sy) = (
        segment_spectra(x, &l, o.detrend)?,
        segment_spectra(y, &l, o.detrend)?,
    );
    let nfreq = l.nfft / 2 + 1;
    let gain = one_sided_gain(l.nfft, nfreq);
    let nseg = sx.len() as f64;
    let (mut re, mut im) = (vec![0.0; nfreq], vec![0.0; nfreq]);
    for (a, b) in sx.iter().zip(&sy) {
        for k in 0..nfreq {
            // conj(a) * b
            re[k] += a[k].re * b[k].re + a[k].im * b[k].im;
            im[k] += a[k].re * b[k].im - a[k].im * b[k].re;
        }
    }
    for k in 0..nfreq {
        let c = l.scale * gain(k) / nseg;
        re[k] *= c;
        im[k] *= c;
    }
    let f = (0..nfreq)
        .map(|k| k as f64 * o.fs / l.nfft as f64)
        .collect();
    Ok((f, re, im))
}

/// `scipy.signal.coherence(x, y, ...)`: `|Pxy|^2 / (Pxx Pyy)`.
///
/// # Errors
/// As [`csd`].
pub fn coherence(x: &[f64], y: &[f64], o: &SpectralOptions) -> Result<(Vec<f64>, Vec<f64>)> {
    let (f, pr, pi) = csd(x, y, o)?;
    let (_, pxx, _) = csd(x, x, o)?;
    let (_, pyy, _) = csd(y, y, o)?;
    let c = (0..f.len())
        .map(|k| (pr[k] * pr[k] + pi[k] * pi[k]) / (pxx[k] * pyy[k]))
        .collect();
    Ok((f, c))
}

/// The frequencies, segment times and power (`power[frequency][time]`) of [`spectrogram`].
pub type Spectrogram = (Vec<f64>, Vec<f64>, Vec<Vec<f64>>);

/// `scipy.signal.spectrogram(x, ...)` (mode `psd`): `(frequencies, segment times, power[frequency][time])`. The default overlap
/// is an eighth of a segment.
///
/// # Errors
/// `ValueError` for bad segment parameters.
pub fn spectrogram(x: &[f64], o: &SpectralOptions) -> Result<Spectrogram> {
    let l = layout(x.len(), o, |p| p / 8)?;
    let spectra = segment_spectra(x, &l, o.detrend)?;
    let nfreq = l.nfft / 2 + 1;
    let gain = one_sided_gain(l.nfft, nfreq);
    let power: Vec<Vec<f64>> = (0..nfreq)
        .map(|k| {
            spectra
                .iter()
                .map(|s| (s[k].re * s[k].re + s[k].im * s[k].im) * l.scale * gain(k))
                .collect()
        })
        .collect();
    let f = (0..nfreq)
        .map(|k| k as f64 * o.fs / l.nfft as f64)
        .collect();
    let t = (0..spectra.len())
        .map(|s| (l.nperseg as f64 / 2.0 + (s * l.step) as f64) / o.fs)
        .collect();
    Ok((f, t, power))
}

/// `scipy.signal.lombscargle(x, y, freqs)`: the unnormalised Lomb-Scargle periodogram at the angular frequencies `freqs`.
///
/// # Errors
/// `ValueError` for different lengths.
pub fn lombscargle(x: &[f64], y: &[f64], freqs: &[f64]) -> Result<Vec<f64>> {
    if x.len() != y.len() {
        return Err(value_error("Input arrays do not have the same size."));
    }
    Ok(freqs
        .iter()
        .map(|&w| {
            let (mut s2, mut c2) = (0.0, 0.0);
            for &t in x {
                s2 += (2.0 * w * t).sin();
                c2 += (2.0 * w * t).cos();
            }
            let tau = s2.atan2(c2) / (2.0 * w);
            let (mut yc, mut ys, mut cc, mut ss) = (0.0, 0.0, 0.0, 0.0);
            for (&t, &v) in x.iter().zip(y) {
                let (s, c) = (w * (t - tau)).sin_cos();
                yc += v * c;
                ys += v * s;
                cc += c * c;
                ss += s * s;
            }
            0.5 * (yc * yc / cc + ys * ys / ss)
        })
        .collect())
}
