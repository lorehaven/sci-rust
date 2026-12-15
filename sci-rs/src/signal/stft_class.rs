//! `scipy.signal.ShortTimeFFT` and `closest_STFT_dual_window`, for real windows and real signals.

#![allow(clippy::cast_precision_loss, clippy::needless_range_loop)]

use num_core::Complex;
use num_rs::fft::{self as nfft, Norm};
use num_rs::ndarray::NdArray;

use crate::{ErrorKind, NumError, Result};

type C = Complex<f64>;

fn value_error(message: impl Into<String>) -> NumError {
    NumError::new(ErrorKind::Value, message)
}

/// The FFT layout of a [`ShortTimeFft`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FftMode {
    /// Non-negative frequencies only (real input).
    Onesided,
    /// Non-negative frequencies with the unpaired ones doubled.
    Onesided2X,
    /// All frequencies in FFT order.
    Twosided,
    /// All frequencies with zero in the middle.
    Centered,
}

/// How the signal is extended beyond its ends.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Padding {
    /// Zeros.
    Zeros,
    /// The edge value.
    Edge,
    /// Even reflection.
    Even,
    /// Odd reflection.
    Odd,
}

/// The scaling a window is normalised to.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StftScaling {
    /// The magnitude of a sinusoid is preserved.
    Magnitude,
    /// The power spectral density is preserved.
    Psd,
}

/// `scipy.signal.closest_STFT_dual_window`'s helper: the canonical dual window `win / DD`.
fn dual_canonical(win: &[f64], hop: usize) -> Result<Vec<f64>> {
    if hop > win.len() {
        return Err(value_error(format!(
            "hop={hop} is larger than window length of {} => STFT not invertible!",
            win.len()
        )));
    }
    let w2: Vec<f64> = win.iter().map(|w| w * w).collect();
    let mut dd = w2.clone();
    let n = win.len();
    let mut k = hop;
    while k < n {
        for i in k..n {
            dd[i] += w2[i - k];
        }
        for i in 0..n - k {
            dd[i] += w2[i + k];
        }
        k += hop;
    }
    let max = dd.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let res = 1e-15 * max;
    if dd.iter().any(|&d| d < res) {
        return Err(value_error("Short-time Fourier Transform not invertible!"));
    }
    Ok(win.iter().zip(&dd).map(|(w, d)| w / d).collect())
}

/// `scipy.signal.closest_STFT_dual_window(win, hop, desired_dual, scaled=)`: the dual window closest to `desired_dual` (a window of
/// ones by default), and the scaling factor applied.
///
/// # Errors
/// `ValueError` for invalid arguments or a non-invertible STFT.
pub fn closest_stft_dual_window(
    win: &[f64],
    hop: usize,
    desired_dual: Option<&[f64]>,
    scaled: bool,
) -> Result<(Vec<f64>, f64)> {
    let ones = vec![1.0; win.len()];
    let desired = desired_dual.unwrap_or(&ones);
    if desired.len() != win.len() || win.iter().chain(desired).any(|v| !v.is_finite()) {
        return Err(value_error(
            "Parameters `win` and `desired_dual` must be finite 1d arrays of equal length",
        ));
    }
    if hop < 1 || hop > win.len() {
        return Err(value_error(format!(
            "Parameter hop={hop} is not an integer between 1 and len(win)={}!",
            win.len()
        )));
    }
    let w_d = dual_canonical(win, hop)?;
    let n = win.len();
    let wdd: Vec<f64> = win.iter().zip(desired).map(|(a, b)| a * b).collect();
    let mut q = wdd.clone();
    let mut k = hop;
    while k < n {
        for i in k..n {
            q[i] += wdd[i - k];
        }
        for i in 0..n - k {
            q[i] += wdd[i + k];
        }
        k += hop;
    }
    let q_d: Vec<f64> = w_d.iter().zip(&q).map(|(a, b)| a * b).collect();
    if !scaled {
        return Ok((
            w_d.iter()
                .zip(desired)
                .zip(&q_d)
                .map(|((w, d), qd)| w + d - qd)
                .collect(),
            1.0,
        ));
    }
    let numerator: f64 = q_d.iter().zip(&w_d).map(|(a, b)| a * b).sum();
    let denominator: f64 = q_d.iter().map(|a| a * a).sum();
    if !(numerator.abs() > 0.0 && denominator > 1e-15) {
        return Err(value_error(
            "Unable to calculate scaled closest dual window due to numerically unstable scaling factor! Try setting parameter `scaled` to False.",
        ));
    }
    let alpha = numerator / denominator;
    Ok((
        w_d.iter()
            .zip(desired)
            .zip(&q_d)
            .map(|((w, d), qd)| w + alpha * (d - qd))
            .collect(),
        alpha,
    ))
}

/// `scipy.signal.ShortTimeFFT`: the short-time Fourier transform with a real window, a hop and a sampling frequency.
#[derive(Clone, Debug)]
pub struct ShortTimeFft {
    win: Vec<f64>,
    dual_win: Option<Vec<f64>>,
    hop: usize,
    fs: f64,
    fft_mode: FftMode,
    mfft: usize,
    scaling: Option<StftScaling>,
    phase_shift: Option<i64>,
}

impl ShortTimeFft {
    /// `ShortTimeFFT(win, hop, fs, fft_mode=, mfft=, dual_win=, scale_to=, phase_shift=)`.
    #[allow(clippy::too_many_arguments)]
    ///
    /// # Errors
    /// `ValueError` for an empty or non-finite window, `hop == 0`, or a `dual_win` of another length.
    pub fn new(
        win: &[f64],
        hop: usize,
        fs: f64,
        fft_mode: FftMode,
        mfft: Option<usize>,
        dual_win: Option<&[f64]>,
        scale_to: Option<StftScaling>,
        phase_shift: Option<i64>,
    ) -> Result<Self> {
        if win.is_empty() || win.iter().any(|v| !v.is_finite()) {
            return Err(value_error("Parameter win must be 1d with finite entries"));
        }
        if hop < 1 {
            return Err(value_error("Parameter hop is not an integer >= 1!"));
        }
        if dual_win.is_some_and(|d| d.len() != win.len() || d.iter().any(|v| !v.is_finite())) {
            return Err(value_error(
                "dual_win must be a finite array of the window's shape",
            ));
        }
        let mfft = mfft.unwrap_or(win.len());
        if mfft < win.len() {
            return Err(value_error("mfft must be >= the window length"));
        }
        let mut s = Self {
            win: win.to_vec(),
            dual_win: dual_win.map(<[f64]>::to_vec),
            hop,
            fs,
            fft_mode,
            mfft,
            scaling: None,
            phase_shift,
        };
        if let Some(sc) = scale_to {
            s.scale_to(sc);
        }
        Ok(s)
    }

    /// `scale_to(scaling)`.
    pub fn scale_to(&mut self, scaling: StftScaling) {
        if self.scaling == Some(scaling) {
            return;
        }
        let fac = match scaling {
            StftScaling::Magnitude => self.fac_magnitude(),
            StftScaling::Psd => self.fac_psd(),
        };
        self.win.iter_mut().for_each(|w| *w *= fac);
        if let Some(d) = &mut self.dual_win {
            d.iter_mut().for_each(|w| *w /= fac);
        }
        self.scaling = Some(scaling);
    }

    /// The magnitude scaling factor.
    #[must_use]
    pub fn fac_magnitude(&self) -> f64 {
        if self.scaling == Some(StftScaling::Magnitude) {
            1.0
        } else {
            1.0 / self.win.iter().sum::<f64>().abs()
        }
    }

    /// The PSD scaling factor.
    #[must_use]
    pub fn fac_psd(&self) -> f64 {
        if self.scaling == Some(StftScaling::Psd) {
            1.0
        } else {
            1.0 / (self.win.iter().map(|w| w * w).sum::<f64>() * self.fs).sqrt()
        }
    }

    /// The window.
    #[must_use]
    pub fn win(&self) -> &[f64] {
        &self.win
    }

    /// The (canonical, unless given) dual window.
    ///
    /// # Errors
    /// `ValueError` if the STFT is not invertible.
    pub fn dual_win(&mut self) -> Result<Vec<f64>> {
        if self.dual_win.is_none() {
            self.dual_win = Some(dual_canonical(&self.win, self.hop)?);
        }
        Ok(self.dual_win.clone().unwrap_or_default())
    }

    /// The window length.
    #[must_use]
    pub fn m_num(&self) -> usize {
        self.win.len()
    }

    /// Half the window length (rounded down).
    #[must_use]
    pub fn m_num_mid(&self) -> usize {
        self.win.len() / 2
    }

    /// The sampling interval.
    #[must_use]
    pub fn t_step(&self) -> f64 {
        1.0 / self.fs
    }

    /// The time between slices.
    #[must_use]
    pub fn delta_t(&self) -> f64 {
        self.t_step() * self.hop as f64
    }

    /// The frequency resolution.
    #[must_use]
    pub fn delta_f(&self) -> f64 {
        1.0 / (self.mfft as f64 * self.t_step())
    }

    /// The number of frequency bins.
    #[must_use]
    pub fn f_pts(&self) -> usize {
        if matches!(self.fft_mode, FftMode::Onesided | FftMode::Onesided2X) {
            self.mfft / 2 + 1
        } else {
            self.mfft
        }
    }

    /// The frequencies of the bins.
    #[must_use]
    pub fn f(&self) -> Vec<f64> {
        let (n, d) = (self.mfft, self.t_step());
        let freq = |k: i64| k as f64 / (n as f64 * d);
        let two: Vec<f64> = (0..n as i64)
            .map(|i| {
                if i < (n as i64 + 1) / 2 {
                    freq(i)
                } else {
                    freq(i - n as i64)
                }
            })
            .collect();
        match self.fft_mode {
            FftMode::Onesided | FftMode::Onesided2X => {
                (0..=n / 2).map(|i| freq(i as i64)).collect()
            }
            FftMode::Twosided => two,
            FftMode::Centered => {
                let shift = n / 2;
                (0..n).map(|i| two[(i + n - shift) % n]).collect()
            }
        }
    }

    /// `(k_min, p_min)`: the first sample and slice index.
    fn pre_padding(&self) -> (i64, i64) {
        let w2: Vec<f64> = self.win.iter().map(|w| w * w).collect();
        let m = self.m_num() as i64;
        let n0 = -(self.m_num_mid() as i64);
        let mut p = 0i64;
        let mut n = n0;
        while n >= n0 - m - 1 {
            let n_next = n - self.hop as i64;
            let tail_zero = if n_next >= 0 {
                w2[n_next as usize..].iter().all(|&v| v == 0.0)
            } else {
                false
            };
            if n_next + m <= 0 || tail_zero {
                return (n, -p);
            }
            p += 1;
            n -= self.hop as i64;
        }
        (n0, 0)
    }

    /// The first sample index touched by the first slice.
    #[must_use]
    pub fn k_min(&self) -> i64 {
        self.pre_padding().0
    }

    /// The index of the first slice (not above 0).
    #[must_use]
    pub fn p_min(&self) -> i64 {
        self.pre_padding().1
    }

    fn post_padding(&self, n: usize) -> Result<(i64, i64)> {
        let m = self.m_num() as i64;
        let mid = self.m_num_mid() as i64;
        if (n as i64) < m - mid {
            return Err(value_error(format!(
                "Parameter n must be >= ceil(m_num/2) = {}!",
                m - mid
            )));
        }
        let w2: Vec<f64> = self.win.iter().map(|w| w * w).collect();
        let hop = self.hop as i64;
        let q1 = n as i64 / hop;
        let mut k = q1 * hop - mid;
        let mut q = q1;
        while k < n as i64 + m {
            let n_next = k + hop;
            let lead = (n as i64 - n_next).max(0) as usize;
            if n_next >= n as i64 || w2[..lead.min(w2.len())].iter().all(|&v| v == 0.0) {
                return Ok((k + m, q + 1));
            }
            k += hop;
            q += 1;
        }
        Err(value_error("internal error in post-padding"))
    }

    /// `k_max(n)`: one past the last sample touched by the last slice.
    ///
    /// # Errors
    /// `ValueError` for a signal shorter than half the window.
    pub fn k_max(&self, n: usize) -> Result<i64> {
        Ok(self.post_padding(n)?.0)
    }

    /// `p_max(n)`: one past the last slice index.
    ///
    /// # Errors
    /// As [`ShortTimeFft::k_max`].
    pub fn p_max(&self, n: usize) -> Result<i64> {
        Ok(self.post_padding(n)?.1)
    }

    /// `p_num(n)`: the number of slices.
    ///
    /// # Errors
    /// As [`ShortTimeFft::k_max`].
    pub fn p_num(&self, n: usize) -> Result<usize> {
        Ok((self.p_max(n)? - self.p_min()) as usize)
    }

    /// `p_range(n, p0, p1)`.
    ///
    /// # Errors
    /// `ValueError` unless `p_min <= p0 < p1 <= p_max`.
    pub fn p_range(&self, n: usize, p0: Option<i64>, p1: Option<i64>) -> Result<(i64, i64)> {
        let pmax = self.p_max(n)?;
        let a = p0.unwrap_or(self.p_min());
        let b = p1.unwrap_or(pmax);
        if !(self.p_min() <= a && a < b && b <= pmax) {
            return Err(value_error(format!(
                "Invalid Parameter p0={a}, p1={b} for signal length n={n}"
            )));
        }
        Ok((a, b))
    }

    /// `t(n, p0, p1, k_offset)`: the time of each slice.
    ///
    /// # Errors
    /// As [`ShortTimeFft::p_range`].
    pub fn t(&self, n: usize, p0: Option<i64>, p1: Option<i64>, k_offset: i64) -> Result<Vec<f64>> {
        let (a, b) = self.p_range(n, p0, p1)?;
        Ok((a..b)
            .map(|p| p as f64 * self.delta_t() + k_offset as f64 * self.t_step())
            .collect())
    }

    /// `lower_border_end`: `(sample, slice)` where the slices stop sticking out to the left.
    #[must_use]
    pub fn lower_border_end(&self) -> (i64, i64) {
        let m0 = self.win.iter().position(|&w| w != 0.0).unwrap_or(0) as i64;
        let k0 = -(self.m_num_mid() as i64) + m0;
        let hop = self.hop as i64;
        let mut k = k0;
        let mut q = 0i64;
        while k <= hop {
            if k + hop >= 0 {
                return (k + self.m_num() as i64, q + 1);
            }
            k += hop;
            q += 1;
        }
        (0, self.p_min().max(0))
    }

    /// `upper_border_begin(n)`: `(sample, slice)` from which the slices stick out to the right.
    ///
    /// # Errors
    /// `ValueError` for a signal shorter than half the window.
    pub fn upper_border_begin(&self, n: usize) -> Result<(i64, i64)> {
        let m = self.m_num() as i64;
        let mid = self.m_num_mid() as i64;
        if (n as i64) < m - mid {
            return Err(value_error("Parameter n must be >= ceil(m_num/2)"));
        }
        let hop = self.hop as i64;
        let w2: Vec<f64> = self.win.iter().map(|w| w * w).collect();
        let q2 = n as i64 / hop + 1;
        let q1 = ((n as i64 - m) / hop - 1).max(-1);
        let mut q = q2;
        while q > q1 {
            let k = q * hop + (m - mid);
            let tail_zero = {
                let from = n as i64 - k;
                from >= 0
                    && w2[from.min(w2.len() as i64) as usize..]
                        .iter()
                        .all(|&v| v == 0.0)
            };
            if k <= n as i64 || tail_zero {
                return Ok(((q + 1) * hop - mid, q + 1));
            }
            q -= 1;
        }
        Err(value_error("internal error in upper_border_begin"))
    }

    fn fft_slice(&self, x: &[f64]) -> Result<Vec<C>> {
        let mut v: Vec<f64> = x.iter().zip(&self.win).map(|(a, w)| a * w).collect();
        if let Some(ps) = self.phase_shift {
            v.resize(self.mfft.max(v.len()), 0.0);
            let n = v.len() as i64;
            let p_s = (ps + self.m_num_mid() as i64).rem_euclid(self.m_num() as i64);
            let shift = p_s.rem_euclid(n) as usize;
            v.rotate_left(shift);
        }
        let len = v.len();
        let arr = NdArray::from_vec(v, &[len])?;
        let n = self.mfft;
        match self.fft_mode {
            FftMode::Onesided => Ok(crate::fft::take(nfft::rfft(
                &arr,
                Some(n),
                -1,
                Norm::Backward,
            )?)),
            FftMode::Onesided2X => {
                let mut out = crate::fft::take(nfft::rfft(&arr, Some(n), -1, Norm::Backward)?);
                let fac = if self.scaling == Some(StftScaling::Psd) {
                    2.0_f64.sqrt()
                } else {
                    2.0
                };
                let end = if n.is_multiple_of(2) {
                    out.len() - 1
                } else {
                    out.len()
                };
                for z in &mut out[1..end] {
                    *z = Complex::new(z.re * fac, z.im * fac);
                }
                Ok(out)
            }
            FftMode::Twosided => Ok(crate::fft::take(nfft::fft(
                &arr,
                Some(n),
                -1,
                Norm::Backward,
            )?)),
            FftMode::Centered => {
                let f = crate::fft::take(nfft::fft(&arr, Some(n), -1, Norm::Backward)?);
                let shift = n / 2;
                Ok((0..n).map(|i| f[(i + n - shift) % n]).collect())
            }
        }
    }

    fn ifft_slice(&self, s: &[C]) -> Result<Vec<C>> {
        let n = self.mfft;
        let mut x: Vec<C> = match self.fft_mode {
            FftMode::Twosided => nfft::ifft(
                &NdArray::from_vec(s.to_vec(), &[s.len()])?,
                Some(n),
                -1,
                Norm::Backward,
            )?
            .to_vec(),
            FftMode::Centered => {
                let shift = n / 2;
                let un: Vec<C> = (0..n).map(|i| s[(i + shift) % n]).collect();
                crate::fft::take(nfft::ifft(
                    &NdArray::from_vec(un, &[n])?,
                    Some(n),
                    -1,
                    Norm::Backward,
                )?)
            }
            FftMode::Onesided | FftMode::Onesided2X => {
                let mut sc = s.to_vec();
                if self.fft_mode == FftMode::Onesided2X {
                    let fac = if self.scaling == Some(StftScaling::Psd) {
                        2.0_f64.sqrt()
                    } else {
                        2.0
                    };
                    let end = if n.is_multiple_of(2) {
                        sc.len() - 1
                    } else {
                        sc.len()
                    };
                    for z in &mut sc[1..end] {
                        *z = Complex::new(z.re / fac, z.im / fac);
                    }
                }
                nfft::irfft(
                    &NdArray::from_vec(sc, &[s.len()])?,
                    Some(n),
                    -1,
                    Norm::Backward,
                )?
                .to_vec()
                .into_iter()
                .map(|r| Complex::new(r, 0.0))
                .collect()
            }
        };
        if let Some(ps) = self.phase_shift {
            let p_s = (ps + self.m_num_mid() as i64).rem_euclid(self.m_num() as i64);
            let len = x.len() as i64;
            let shift = p_s.rem_euclid(len) as usize;
            x.rotate_right(shift);
        }
        x.truncate(self.m_num());
        Ok(x)
    }

    fn padded_slices(
        &self,
        x: &[f64],
        k_off: i64,
        p0: i64,
        p1: i64,
        padding: Padding,
    ) -> Vec<Vec<f64>> {
        let n = x.len() as i64;
        let mid = self.m_num_mid() as i64;
        let hop = self.hop as i64;
        let n1 = (p1 - p0) * hop;
        let k0 = p0 * hop - mid + k_off;
        let sample = |i: i64| -> f64 {
            if (0..n).contains(&i) {
                return x[i as usize];
            }
            match padding {
                Padding::Zeros => 0.0,
                Padding::Edge => x[i.clamp(0, n - 1) as usize],
                Padding::Even | Padding::Odd => {
                    // reflect about the end points (not repeating them)
                    let period = 2 * (n - 1).max(1);
                    let mut j = i.rem_euclid(period);
                    let mut flips = 0;
                    if j >= n {
                        j = period - j;
                    }
                    // count the odd reflections for 'odd' padding
                    let reps = i.div_euclid(period);
                    let _ = &mut flips;
                    if padding == Padding::Even {
                        x[j as usize]
                    } else {
                        // odd reflection: 2 * edge - mirrored value, applied once per fold
                        let folds = if i < 0 {
                            (-i - 1) / (n - 1).max(1) + 1
                        } else {
                            (i - (n - 1) + (n - 1).max(1) - 1) / (n - 1).max(1)
                        };
                        let _ = reps;
                        let mut v = x[j as usize];
                        let edge = if i < 0 { x[0] } else { x[(n - 1) as usize] };
                        if folds % 2 == 1 {
                            v = 2.0 * edge - v;
                        }
                        v
                    }
                }
            }
        };
        (0..n1 / hop)
            .map(|s| {
                (0..self.m_num() as i64)
                    .map(|j| sample(k0 + s * hop + j))
                    .collect()
            })
            .collect()
    }

    /// `stft(x, p0, p1, k_offset=, padding=)`: the transform of a real signal, indexed `[frequency][slice]`.
    ///
    /// # Errors
    /// `ValueError` for a signal shorter than half the window, a bad slice range, or `Onesided` modes with a window longer than `mfft`.
    pub fn stft(
        &self,
        x: &[f64],
        p0: Option<i64>,
        p1: Option<i64>,
        k_offset: i64,
        padding: Padding,
    ) -> Result<Vec<Vec<C>>> {
        let (a, b) = self.p_range(x.len(), p0, p1)?;
        let slices = self.padded_slices(x, k_offset, a, b, padding);
        let cols: Vec<Vec<C>> = slices
            .iter()
            .map(|s| self.fft_slice(s))
            .collect::<Result<_>>()?;
        let f = self.f_pts();
        Ok((0..f)
            .map(|i| cols.iter().map(|c| c[i]).collect())
            .collect())
    }

    /// `spectrogram(x)`: the squared magnitude of the transform.
    ///
    /// # Errors
    /// As [`ShortTimeFft::stft`].
    pub fn spectrogram(
        &self,
        x: &[f64],
        p0: Option<i64>,
        p1: Option<i64>,
        k_offset: i64,
        padding: Padding,
    ) -> Result<Vec<Vec<f64>>> {
        Ok(self
            .stft(x, p0, p1, k_offset, padding)?
            .iter()
            .map(|r| r.iter().map(|z| z.norm_sqr()).collect())
            .collect())
    }

    /// `istft(S, k0, k1)`: the signal from a transform `[frequency][slice]` computed with this object's window.
    ///
    /// # Errors
    /// `ValueError` for a transform of the wrong shape or a bad sample range.
    pub fn istft(&mut self, s: &[Vec<C>], k0: i64, k1: Option<i64>) -> Result<Vec<C>> {
        let dual = self.dual_win()?;
        let slices = s.first().map_or(0, Vec::len);
        if s.len() != self.f_pts() {
            return Err(value_error(format!(
                "S.shape[f_axis]={} must be equal to f_pts={}",
                s.len(),
                self.f_pts()
            )));
        }
        let n_min = (self.m_num() - self.m_num_mid()) as i64;
        let hop = self.hop as i64;
        let p_min = self.p_min();
        let q_max = slices as i64 + p_min;
        let k_max = (q_max - 1) * hop + self.m_num() as i64 - self.m_num_mid() as i64;
        let k1 = k1.unwrap_or(k_max);
        if !(self.k_min() <= k0 && k0 < k1 && k1 <= k_max) || k1 - k0 < n_min {
            return Err(value_error("invalid sample range for istft"));
        }
        let q0 = if k0 >= 0 {
            k0 / hop + p_min
        } else {
            k0.div_euclid(hop)
        };
        // p_max(k1): the slices that touch samples before k1
        let q1 = self.p_max(usize::try_from(k1).unwrap_or(0))?.min(q_max);
        let k_q0 = self.nearest_k_p(k0, true);
        let k_q1 = self.nearest_k_p(k1, false);
        let n_pts = (k_q1 - k_q0 + self.m_num() as i64 - self.m_num_mid() as i64) as usize;
        let mut x = vec![Complex::new(0.0, 0.0); n_pts];
        for q in q0..q1 {
            let col: Vec<C> = s.iter().map(|r| r[(q - p_min) as usize]).collect();
            let xs: Vec<C> = self
                .ifft_slice(&col)?
                .iter()
                .zip(&dual)
                .map(|(z, d)| Complex::new(z.re * d, z.im * d))
                .collect();
            let mut i0 = q * hop - self.m_num_mid() as i64;
            let i1 = (i0 + self.m_num() as i64).min(n_pts as i64 + k0);
            let mut j0 = 0i64;
            let j1 = i1 - i0;
            if i0 < k0 {
                j0 += k0 - i0;
                i0 = k0;
            }
            for (off, j) in (j0..j1).enumerate() {
                let idx = (i0 - k0) as usize + off;
                if idx < x.len() {
                    x[idx] += xs[j as usize];
                }
            }
        }
        x.truncate((k1 - k0) as usize);
        Ok(x)
    }

    /// `nearest_k_p(k, left)`: the multiple of the hop nearest to `k` on the given side.
    #[must_use]
    pub fn nearest_k_p(&self, k: i64, left: bool) -> i64 {
        let hop = self.hop as i64;
        let (q, r) = (k.div_euclid(hop), k.rem_euclid(hop));
        if r == 0 {
            k
        } else if left {
            q * hop
        } else {
            (q + 1) * hop
        }
    }
}
