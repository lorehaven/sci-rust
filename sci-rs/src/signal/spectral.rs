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

/// The spectra of the segments of `x`, one row of `nfft/2 + 1` bins per segment: the segments are detrended and windowed
/// into one two-dimensional array, which is transformed in one call.
fn segment_spectra(x: &[f64], l: &Layout, kind: SegmentDetrend) -> Result<Vec<Complex<f64>>> {
    let nseg = (x.len() - (l.nperseg - l.step)) / l.step;
    let mut rows = vec![0.0; nseg * l.nfft];
    for (s, row) in rows.chunks_exact_mut(l.nfft).enumerate() {
        let seg = &x[s * l.step..s * l.step + l.nperseg];
        let row = &mut row[..l.nperseg];
        match kind {
            SegmentDetrend::Constant => row.copy_from_slice(&detrend(seg, Trend::Constant)?),
            SegmentDetrend::Linear => row.copy_from_slice(&detrend(seg, Trend::Linear)?),
            SegmentDetrend::None => row.copy_from_slice(seg),
        }
        for (v, w) in row.iter_mut().zip(&l.win) {
            *v *= w;
        }
    }
    let rows = NdArray::from_vec(rows, &[nseg, l.nfft])?;
    Ok(fft::rfft(&rows, None, -1, Norm::Backward)?
        .into_data()
        .into_parts()
        .0)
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
    let nseg = (sx.len() / nfreq) as f64;
    let (mut re, mut im) = (vec![0.0; nfreq], vec![0.0; nfreq]);
    for (a, b) in sx.chunks_exact(nfreq).zip(sy.chunks_exact(nfreq)) {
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
    let nseg = spectra.len() / nfreq;
    let mut power: Vec<Vec<f64>> = (0..nfreq).map(|_| Vec::with_capacity(nseg)).collect();
    // the transposition a few segments at a time, so that their spectra stay in the cache
    for block in spectra.chunks(32 * nfreq) {
        for (k, row) in power.iter_mut().enumerate() {
            let g = gain(k);
            row.extend(
                block
                    .chunks_exact(nfreq)
                    .map(|s| (s[k].re * s[k].re + s[k].im * s[k].im) * l.scale * g),
            );
        }
    }
    let f = (0..nfreq)
        .map(|k| k as f64 * o.fs / l.nfft as f64)
        .collect();
    let t = (0..nseg)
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

/// The short-time Fourier transform of [`stft`]: frequencies, segment times and the transform as `[frequency][time]` of `(re, im)`.
pub type Stft = (Vec<f64>, Vec<f64>, Vec<Vec<(f64, f64)>>);

/// `scipy.signal.stft(x, fs, window, nperseg, noverlap, nfft, detrend, boundary, padded)` for real input, one-sided, with the
/// `spectrum` scaling. SciPy's `stft` does not detrend by default, unlike [`SpectralOptions::default`]: set `detrend` to `None`. `boundary` extends the signal by `nperseg / 2` zeros at each end; `padded` zero-pads it to a whole number of
/// segments.
///
/// # Errors
/// `ValueError` for bad segment parameters.
pub fn stft(x: &[f64], o: &SpectralOptions, boundary: bool, padded: bool) -> Result<Stft> {
    let nperseg = o.nperseg.unwrap_or(256).min(x.len());
    if nperseg == 0 {
        return Err(value_error("nperseg must be positive"));
    }
    let noverlap = o.noverlap.unwrap_or(nperseg / 2);
    if noverlap >= nperseg {
        return Err(value_error("noverlap must be less than nperseg."));
    }
    let nfft = o.nfft.unwrap_or(nperseg);
    if nfft < nperseg {
        return Err(value_error(
            "nfft must be greater than or equal to nperseg.",
        ));
    }
    let step = nperseg - noverlap;
    let mut ext: Vec<f64> = Vec::with_capacity(x.len() + nperseg);
    if boundary {
        ext.extend(std::iter::repeat_n(0.0, nperseg / 2));
    }
    ext.extend_from_slice(x);
    if boundary {
        ext.extend(std::iter::repeat_n(0.0, nperseg / 2));
    }
    if padded {
        let nadd = (step - (ext.len().saturating_sub(nperseg)) % step) % step;
        ext.extend(std::iter::repeat_n(0.0, nadd));
    }
    if ext.len() < nperseg {
        return Err(value_error("signal shorter than a segment"));
    }
    let win = get_window(o.window, nperseg, true)?;
    let scale = 1.0 / win.iter().sum::<f64>();
    let l = Layout {
        nperseg,
        step,
        nfft,
        win,
        scale,
    };
    let spectra = segment_spectra(&ext, &l, o.detrend)?;
    let nfreq = nfft / 2 + 1;
    let nseg = spectra.len() / nfreq;
    let z: Vec<Vec<(f64, f64)>> = (0..nfreq)
        .map(|k| {
            spectra
                .chunks_exact(nfreq)
                .map(|s| (s[k].re * scale, s[k].im * scale))
                .collect()
        })
        .collect();
    let f = (0..nfreq).map(|k| k as f64 * o.fs / nfft as f64).collect();
    let t = (0..nseg)
        .map(|s| ((s * step) as f64 + if boundary { 0.0 } else { nperseg as f64 / 2.0 }) / o.fs)
        .collect();
    Ok((f, t, z))
}

/// `scipy.signal.istft(Zxx, fs, window, nperseg, noverlap, nfft, boundary)` for a one-sided transform with the `spectrum` scaling:
/// the times and the reconstructed signal.
///
/// # Errors
/// `ValueError` for bad segment parameters or an empty transform.
pub fn istft(
    z: &[Vec<(f64, f64)>],
    o: &SpectralOptions,
    boundary: bool,
) -> Result<(Vec<f64>, Vec<f64>)> {
    let nfreq = z.len();
    let nseg = z.first().map_or(0, Vec::len);
    if nfreq < 2 || nseg == 0 {
        return Err(value_error(
            "Zxx needs at least two frequencies and one segment",
        ));
    }
    let n_default = 2 * (nfreq - 1);
    let nperseg = o.nperseg.unwrap_or(n_default);
    let nfft = match o.nfft {
        None if nperseg == n_default + 1 => nperseg,
        None => n_default,
        Some(n) if n < nperseg => {
            return Err(value_error(
                "nfft must be greater than or equal to nperseg.",
            ));
        }
        Some(n) => n,
    };
    let noverlap = o.noverlap.unwrap_or(nperseg / 2);
    if noverlap >= nperseg {
        return Err(value_error("noverlap must be less than nperseg."));
    }
    let step = nperseg - noverlap;
    let win = get_window(o.window, nperseg, true)?;
    let wsum: f64 = win.iter().sum();
    let out_len = nperseg + (nseg - 1) * step;
    let mut x = vec![0.0; out_len];
    let mut norm = vec![0.0; out_len];
    for s in 0..nseg {
        let col: Vec<Complex<f64>> = (0..nfreq)
            .map(|k| Complex {
                re: z[k][s].0,
                im: z[k][s].1,
            })
            .collect();
        let seg = fft::irfft(&NdArray::from_values(col), Some(nfft), -1, Norm::Backward)?.to_vec();
        for i in 0..nperseg {
            x[s * step + i] += seg[i] * wsum * win[i];
            norm[s * step + i] += win[i] * win[i];
        }
    }
    let (lo, hi) = if boundary {
        (nperseg / 2, out_len - nperseg / 2)
    } else {
        (0, out_len)
    };
    let out: Vec<f64> = (lo..hi)
        .map(|i| x[i] / if norm[i] > 1e-10 { norm[i] } else { 1.0 })
        .collect();
    let t = (0..out.len()).map(|i| i as f64 / o.fs).collect();
    Ok((t, out))
}

/// `scipy.signal.group_delay((b, a), w)`: the group delay at the angular frequencies `w` (samples); singular points give 0.
#[must_use]
pub fn group_delay(b: &[f64], a: &[f64], w: &[f64]) -> Vec<f64> {
    let mut c = vec![0.0; b.len() + a.len() - 1];
    for (i, bv) in b.iter().enumerate() {
        for (j, av) in a.iter().rev().enumerate() {
            c[i + j] += bv * av;
        }
    }
    let cr: Vec<f64> = c.iter().enumerate().map(|(k, v)| v * k as f64).collect();
    let eval = |p: &[f64], z: Complex<f64>| {
        p.iter()
            .rev()
            .fold(Complex { re: 0.0, im: 0.0 }, |acc, &v| {
                acc * z + Complex { re: v, im: 0.0 }
            })
    };
    w.iter()
        .map(|&wv| {
            let z = Complex {
                re: wv.cos(),
                im: -wv.sin(),
            };
            let den = eval(&c, z);
            let num = eval(&cr, z);
            if den.re.hypot(den.im) < 10.0 * f64::EPSILON {
                return 0.0;
            }
            let gd = (num / den).re - a.len() as f64 + 1.0;
            if gd.is_finite() { gd } else { 0.0 }
        })
        .collect()
}

#[cfg(test)]
mod batched_transform_tests {
    use super::*;

    #[test]
    fn segments_transformed_together_agree_with_one_at_a_time() {
        let x: Vec<f64> = (0..700)
            .map(|i| (f64::from(i) * 0.31).sin() * 5.0)
            .collect();
        for (nperseg, nfft) in [(64, 64), (50, 75), (63, 63), (6, 16)] {
            let o = SpectralOptions {
                nperseg: Some(nperseg),
                nfft: Some(nfft),
                detrend: SegmentDetrend::None,
                ..SpectralOptions::default()
            };
            let l = layout(x.len(), &o, |p| p / 2).unwrap();
            let got = segment_spectra(&x, &l, o.detrend).unwrap();
            for (s, row) in got.chunks_exact(nfft / 2 + 1).enumerate() {
                let w: Vec<f64> = x[s * l.step..][..nperseg]
                    .iter()
                    .zip(&l.win)
                    .map(|(a, b)| a * b)
                    .collect();
                let one = fft::rfft(&NdArray::from_values(w), Some(nfft), -1, Norm::Backward)
                    .unwrap()
                    .to_vec();
                for (a, b) in row.iter().zip(&one) {
                    assert!((a.re - b.re).abs() <= 1e-12 && (a.im - b.im).abs() <= 1e-12);
                }
            }
        }
    }
}
