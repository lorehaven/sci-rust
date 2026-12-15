//! Savitzky-Golay filters, FIR design (`firwin`), `detrend`, `hilbert`, `medfilt`, `resample`, spectral estimates (`periodogram`,
//! `welch`) and waveform generators.

use std::f64::consts::PI;

use num_core::Complex;
use num_rs::fft::{self, Norm};
use num_rs::ndarray::NdArray;

use super::filter::{Mode, convolve};
use super::windows::{Window, get_window};
use crate::{ErrorKind, NumError, Result};

fn value_error(message: impl Into<String>) -> NumError {
    NumError::new(ErrorKind::Value, message)
}

fn mean(a: &[f64]) -> f64 {
    a.iter().sum::<f64>() / a.len() as f64
}

/// `scipy.signal.savgol_coeffs(window_length, polyorder, deriv, delta, pos, use='conv')`.
///
/// # Errors
/// `ValueError` for a polynomial order not below the window or `pos` outside the window.
pub fn savgol_coeffs(
    window_length: usize,
    polyorder: usize,
    deriv: usize,
    delta: f64,
    pos: Option<usize>,
    use_conv: bool,
) -> Result<Vec<f64>> {
    if polyorder >= window_length {
        return Err(value_error("polyorder must be less than window_length."));
    }
    let halflen = window_length / 2;
    let rem = window_length % 2;
    let pos_f = match pos {
        Some(p) => {
            if p >= window_length {
                return Err(value_error(
                    "pos must be nonnegative and less than window_length.",
                ));
            }
            p as f64
        }
        None => {
            if rem == 0 {
                halflen as f64 - 0.5
            } else {
                halflen as f64
            }
        }
    };
    let mut x: Vec<f64> = (0..window_length).map(|i| i as f64 - pos_f).collect();
    if use_conv {
        x.reverse();
    }
    let order = polyorder + 1;
    // A[i][j] = x[j] ** i
    let mut a = vec![0.0; order * window_length];
    for i in 0..order {
        for j in 0..window_length {
            a[i * window_length + j] = x[j].powi(i as i32);
        }
    }
    let mut y = vec![0.0; order];
    if deriv <= polyorder {
        let fact: f64 = (1..=deriv).map(|v| v as f64).product();
        y[deriv] = fact / delta.powi(deriv as i32);
    }
    let am = NdArray::from_vec(a, &[order, window_length])?;
    let ym = NdArray::from_values(y);
    Ok(crate::linalg::lstsq(&am, &ym, None)?.solution.to_vec())
}

/// How the ends are treated by [`savgol_filter`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum SavgolMode {
    /// Fit a polynomial to the last `window_length` values (the default).
    #[default]
    Interp,
    /// Reflect about the edge sample.
    Mirror,
    /// Repeat the edge value.
    Nearest,
    /// Pad with zeros.
    Constant,
    /// Wrap around.
    Wrap,
}

fn polyfit_eval(xs: &[f64], ys: &[f64], deg: usize, at: &[f64], deriv: usize) -> Result<Vec<f64>> {
    let n = xs.len();
    let mut a = vec![0.0; n * (deg + 1)];
    for i in 0..n {
        for j in 0..=deg {
            a[i * (deg + 1) + j] = xs[i].powi(j as i32);
        }
    }
    let am = NdArray::from_vec(a, &[n, deg + 1])?;
    let ym = NdArray::from_values(ys.to_vec());
    let coef = crate::linalg::lstsq(&am, &ym, None)?.solution.to_vec();
    Ok(at
        .iter()
        .map(|&t| {
            (deriv..=deg)
                .map(|j| {
                    let fall: f64 = (0..deriv).map(|q| (j - q) as f64).product();
                    coef[j] * fall * t.powi((j - deriv) as i32)
                })
                .sum()
        })
        .collect())
}

/// `y[j] = sum_k coeffs[k] * x[j + coeffs.len() - 1 - k]`, sixteen outputs side by side, each added up in the order of the
/// coefficients from -0.0 (as the sum of an iterator does). `x` holds `y.len() + coeffs.len() - 1` values. Never inlined, so
/// that the loop is compiled the same way whatever calls it.
#[inline(never)]
fn correlate_inside(x: &[f64], coeffs: &[f64], y: &mut [f64]) {
    const LANES: usize = 16;
    let wl = coeffs.len();
    let (chunks, rest) = y.as_chunks_mut::<LANES>();
    let done = chunks.len() * LANES;
    for (c, out) in chunks.iter_mut().enumerate() {
        let w = &x[c * LANES..][..LANES + wl - 1];
        let mut acc = [-0.0_f64; LANES];
        for (k, &coeff) in coeffs.iter().enumerate() {
            let from = &w[wl - 1 - k..][..LANES];
            for (a, &v) in acc.iter_mut().zip(from) {
                *a += coeff * v;
            }
        }
        *out = acc;
    }
    for (j, out) in rest.iter_mut().enumerate() {
        let w = &x[done + j..][..wl];
        let mut acc = -0.0_f64;
        for (&coeff, &v) in coeffs.iter().zip(w.iter().rev()) {
            acc += coeff * v;
        }
        *out = acc;
    }
}

/// `scipy.signal.savgol_filter(x, window_length, polyorder, deriv, delta, mode, cval)`.
///
/// # Errors
/// `ValueError` for bad window parameters, or a window longer than the signal in `Interp` mode.
pub fn savgol_filter(
    x: &[f64],
    window_length: usize,
    polyorder: usize,
    deriv: usize,
    delta: f64,
    mode: SavgolMode,
    cval: f64,
) -> Result<Vec<f64>> {
    let coeffs = savgol_coeffs(window_length, polyorder, deriv, delta, None, true)?;
    let n = x.len();
    let half = window_length / 2;
    let sample = |i: isize| -> f64 {
        let n = n as isize;
        match mode {
            SavgolMode::Constant => {
                if i < 0 || i >= n {
                    cval
                } else {
                    x[i as usize]
                }
            }
            SavgolMode::Nearest => x[i.clamp(0, n - 1) as usize],
            SavgolMode::Wrap => x[i.rem_euclid(n) as usize],
            _ => {
                // mirror: reflect about the edge sample
                let period = 2 * (n - 1);
                if period == 0 {
                    return x[0];
                }
                let mut j = i.rem_euclid(period);
                if j >= n {
                    j = period - j;
                }
                x[j as usize]
            }
        }
    };
    if mode == SavgolMode::Interp && window_length > n {
        return Err(value_error(
            "If mode is 'interp', window_length must be less than or equal to the size of x.",
        ));
    }
    let at_edge = |i: isize| -> f64 {
        // correlate with the coefficients, convolution mode: y[i] = sum_k coeffs[k] * x[i + half - k]
        (0..window_length)
            .map(|k| coeffs[k] * sample(i + half as isize - k as isize))
            .sum()
    };
    let wl = window_length;
    // the outputs whose window lies inside the signal: no boundary mode to apply (see `correlate_inside`)
    let lo = (wl.saturating_sub(1 + half)).min(n);
    let hi = n.saturating_sub(half).max(lo);
    let mut y = vec![0.0; n];
    for i in (0..lo).chain(hi..n) {
        y[i] = at_edge(i as isize);
    }
    if lo < hi {
        correlate_inside(&x[lo + half + 1 - wl..hi + half], &coeffs, &mut y[lo..hi]);
    }
    if mode == SavgolMode::Interp {
        let wl = window_length;
        let xs: Vec<f64> = (0..wl).map(|i| i as f64).collect();
        let left_at: Vec<f64> = (0..half).map(|i| i as f64).collect();
        let left = polyfit_eval(&xs, &x[..wl], polyorder, &left_at, deriv)?;
        let right_at: Vec<f64> = (n - half..n).map(|i| (i + wl - n) as f64).collect();
        let right = polyfit_eval(&xs, &x[n - wl..], polyorder, &right_at, deriv)?;
        let scale = 1.0 / delta.powi(deriv as i32);
        for (i, v) in left.iter().enumerate() {
            y[i] = v * scale;
        }
        for (i, v) in right.iter().enumerate() {
            y[n - half + i] = v * scale;
        }
    }
    Ok(y)
}

fn sinc(x: f64) -> f64 {
    if x == 0.0 {
        1.0
    } else {
        (PI * x).sin() / (PI * x)
    }
}

/// `scipy.signal.firwin(numtaps, cutoff, window, pass_zero, scale, fs)` for a window without parameters or with them given in
/// [`Window`].
///
/// # Errors
/// `ValueError` for cutoffs outside `(0, fs/2)`, or an even number of taps for a filter that passes the Nyquist frequency.
pub fn firwin(
    numtaps: usize,
    cutoff: &[f64],
    window: Window,
    pass_zero: bool,
    scale: bool,
    fs: Option<f64>,
) -> Result<Vec<f64>> {
    let nyq = 0.5 * fs.unwrap_or(2.0);
    let cut: Vec<f64> = cutoff.iter().map(|c| c / nyq).collect();
    if cut.is_empty() {
        return Err(value_error("At least one cutoff frequency must be given."));
    }
    if cut.iter().any(|c| *c <= 0.0 || *c >= 1.0) {
        return Err(value_error(
            "Invalid cutoff frequency: frequencies must be greater than 0 and less than fs/2.",
        ));
    }
    if cut.windows(2).any(|w| w[1] <= w[0]) {
        return Err(value_error(
            "Invalid cutoff frequencies: the frequencies must be strictly increasing.",
        ));
    }
    let pass_nyquist = (!cut.len().is_multiple_of(2)) ^ pass_zero;
    if pass_nyquist && numtaps.is_multiple_of(2) {
        return Err(value_error(
            "A filter with an even number of coefficients must have zero response at the Nyquist frequency.",
        ));
    }
    let mut full = Vec::new();
    if pass_zero {
        full.push(0.0);
    }
    full.extend_from_slice(&cut);
    if pass_nyquist {
        full.push(1.0);
    }
    let bands: Vec<(f64, f64)> = full.chunks(2).map(|b| (b[0], b[1])).collect();
    let alpha = 0.5 * (numtaps as f64 - 1.0);
    let m: Vec<f64> = (0..numtaps).map(|i| i as f64 - alpha).collect();
    let mut h = vec![0.0; numtaps];
    for &(left, right) in &bands {
        for (hv, mv) in h.iter_mut().zip(&m) {
            *hv += right * sinc(right * mv);
            *hv -= left * sinc(left * mv);
        }
    }
    let win = get_window(window, numtaps, false)?;
    for (hv, w) in h.iter_mut().zip(&win) {
        *hv *= w;
    }
    if scale {
        let (left, right) = bands[0];
        let freq = if left == 0.0 {
            0.0
        } else if right == 1.0 {
            1.0
        } else {
            0.5 * (left + right)
        };
        let s: f64 = h
            .iter()
            .zip(&m)
            .map(|(hv, mv)| hv * (PI * mv * freq).cos())
            .sum();
        h.iter_mut().for_each(|v| *v /= s);
    }
    Ok(h)
}

/// The kind of trend removed by [`detrend`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Trend {
    /// A straight line.
    Linear,
    /// The mean.
    Constant,
}

/// `scipy.signal.detrend(data, type)`.
///
/// # Errors
/// `ValueError` for an empty signal.
pub fn detrend(data: &[f64], kind: Trend) -> Result<Vec<f64>> {
    if data.is_empty() {
        return Err(value_error("data must not be empty"));
    }
    match kind {
        Trend::Constant => {
            let m = mean(data);
            Ok(data.iter().map(|v| v - m).collect())
        }
        Trend::Linear => {
            let n = data.len();
            let mut a = vec![0.0; n * 2];
            for i in 0..n {
                a[i * 2] = (i + 1) as f64 / n as f64;
                a[i * 2 + 1] = 1.0;
            }
            let am = NdArray::from_vec(a.clone(), &[n, 2])?;
            let coef = crate::linalg::lstsq(&am, &NdArray::from_values(data.to_vec()), None)?
                .solution
                .to_vec();
            Ok((0..n)
                .map(|i| data[i] - (a[i * 2] * coef[0] + a[i * 2 + 1] * coef[1]))
                .collect())
        }
    }
}

/// `scipy.signal.hilbert(x)`: the analytic signal.
///
/// # Errors
/// `ValueError` for an empty signal.
pub fn hilbert(x: &[f64]) -> Result<Vec<Complex<f64>>> {
    let n = x.len();
    if n == 0 {
        return Err(value_error("N must be positive."));
    }
    let xf = crate::fft::take(fft::fft(
        &NdArray::from_values(x.to_vec()),
        None,
        -1,
        Norm::Backward,
    )?);
    let mut h = vec![0.0; n];
    if n.is_multiple_of(2) {
        h[0] = 1.0;
        h[n / 2] = 1.0;
        for v in &mut h[1..n / 2] {
            *v = 2.0;
        }
    } else {
        h[0] = 1.0;
        for v in &mut h[1..n.div_ceil(2)] {
            *v = 2.0;
        }
    }
    let prod: Vec<Complex<f64>> = xf
        .iter()
        .zip(&h)
        .map(|(z, w)| Complex {
            re: z.re * w,
            im: z.im * w,
        })
        .collect();
    Ok(crate::fft::take(fft::ifft(
        &NdArray::from_values(prod),
        None,
        -1,
        Norm::Backward,
    )?))
}

/// How many entries of the sorted `w` are below `v`: what `partition_point(|&x| x < v)` gives, as a count, which for the short
/// windows of a median filter is a branch-free pass instead of a bisection with unpredictable branches.
#[inline]
fn count_below(w: &[f64], v: f64) -> usize {
    if w.len() > 64 {
        return w.partition_point(|&x| x < v);
    }
    w.iter().map(|&x| usize::from(x < v)).sum()
}

/// The longest window [`medfilt`] takes through a selection network.
const NETWORK_MAX: usize = 25;

/// The comparators of Batcher's merge-exchange sort of `n` values, without those that cannot change the middle one.
fn median_network(n: usize) -> Vec<(usize, usize)> {
    let mut all = Vec::new();
    let top = n.next_power_of_two() / 2;
    let mut p = top;
    while p > 0 {
        let (mut q, mut r, mut d) = (top, 0, p);
        loop {
            all.extend((0..n - d).filter(|i| i & p == r).map(|i| (i, i + d)));
            if q == p {
                break;
            }
            d = q - p;
            q /= 2;
            r = p;
        }
        p /= 2;
    }
    let mut needed = vec![false; n];
    needed[n / 2] = true;
    let mut kept: Vec<(usize, usize)> = all
        .into_iter()
        .rev()
        .filter(|&(a, b)| {
            let used = needed[a] || needed[b];
            if used {
                needed[a] = true;
                needed[b] = true;
            }
            used
        })
        .collect();
    kept.reverse();
    kept
}

/// The medians of the `n` windows of `k` values (odd, at most [`NETWORK_MAX`]) starting at each place of `padded`, which holds
/// no NaN and no -0.0.
fn median_by_network(padded: &[f64], k: usize, n: usize) -> Vec<f64> {
    /// The medians of the `L` windows from `i`: lane `t` of `w[q]` is value `q` of window `i + t`.
    #[inline(always)]
    fn block<const L: usize>(
        padded: &[f64],
        network: &[(usize, usize)],
        k: usize,
        i: usize,
        out: &mut [f64],
    ) {
        let mut w = [[0.0_f64; L]; NETWORK_MAX];
        for (q, w) in w[..k].iter_mut().enumerate() {
            w.copy_from_slice(&padded[i + q..i + q + L]);
        }
        for &(a, b) in network {
            let (x, y) = (w[a], w[b]);
            w[a] = std::array::from_fn(|t| if x[t] < y[t] { x[t] } else { y[t] });
            w[b] = std::array::from_fn(|t| if y[t] > x[t] { y[t] } else { x[t] });
        }
        out.copy_from_slice(&w[k / 2]);
    }
    let network = median_network(k);
    let mut out = vec![0.0; n];
    // not through `wide`: measured slower with 512-bit registers
    let (chunks, rest) = out.as_chunks_mut::<16>();
    let mut i = 0;
    for o in chunks {
        block::<16>(padded, &network, k, i, o);
        i += 16;
    }
    for o in rest.chunks_mut(1) {
        block::<1>(padded, &network, k, i, o);
        i += 1;
    }
    out
}

/// `scipy.signal.medfilt(volume, kernel_size)`: the median filter with zero padding.
///
/// # Errors
/// `ValueError` for an even kernel.
pub fn medfilt(volume: &[f64], kernel_size: usize) -> Result<Vec<f64>> {
    if kernel_size.is_multiple_of(2) {
        return Err(value_error("Each element of kernel_size should be odd."));
    }
    let half = kernel_size / 2;
    let n = volume.len();
    if n == 0 {
        return Ok(Vec::new());
    }
    if volume.iter().any(|v| v.is_nan()) {
        // NaN has no place in an order: each window sorted on its own, as before
        return Ok((0..n)
            .map(|i| {
                let mut w: Vec<f64> = (0..kernel_size)
                    .map(|q| {
                        let j = (i + q) as isize - half as isize;
                        if j < 0 || j >= n as isize {
                            0.0
                        } else {
                            volume[j as usize]
                        }
                    })
                    .collect();
                w.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
                w[w.len() / 2]
            })
            .collect());
    }
    // the signal padded with zeros, and the window kept sorted while it slides: the value leaving and the value entering each find
    // their place by bisection and the entries between them move over by one
    let mut padded = vec![0.0; half];
    padded.extend_from_slice(volume);
    padded.resize(n + 2 * half, 0.0);
    // short windows: a selection network over several neighbouring windows at once. Its comparisons take -0.0 and 0.0 as
    // equal, so it is not used where the signal has a -0.0
    if kernel_size <= NETWORK_MAX && !volume.iter().any(|v| v.to_bits() == (-0.0_f64).to_bits()) {
        return Ok(median_by_network(&padded, kernel_size, n));
    }
    let mut w: Vec<f64> = padded[..kernel_size].to_vec();
    w.sort_by(f64::total_cmp);
    let mut out = Vec::with_capacity(n);
    out.push(w[half]);
    for i in 1..n {
        let (gone, came) = (padded[i - 1], padded[i + kernel_size - 1]);
        let from = count_below(&w, gone);
        let to = count_below(&w, came);
        if to > from {
            // the new value belongs after the old one's place: the entries in between move down
            w.copy_within(from + 1..to, from);
            w[to - 1] = came;
        } else {
            w.copy_within(to..from, to + 1);
            w[to] = came;
        }
        out.push(w[half]);
    }
    Ok(out)
}

/// `scipy.signal.resample(x, num)` for real input: Fourier-method resampling.
///
/// # Errors
/// `ValueError` for `num` of zero or an empty signal.
pub fn resample(x: &[f64], num: usize) -> Result<Vec<f64>> {
    let nx = x.len();
    if nx == 0 || num == 0 {
        return Err(value_error(
            "resample needs a non-empty signal and a positive number of samples",
        ));
    }
    let big_x = crate::fft::take(fft::rfft(
        &NdArray::from_values(x.to_vec()),
        None,
        -1,
        Norm::Backward,
    )?);
    let n = num.min(nx);
    let nyq = n / 2 + 1;
    let mut y = vec![Complex { re: 0.0, im: 0.0 }; num / 2 + 1];
    y[..nyq].copy_from_slice(&big_x[..nyq]);
    if n.is_multiple_of(2) {
        if num < nx {
            let v = y[n / 2];
            y[n / 2] = Complex {
                re: v.re * 2.0,
                im: v.im * 2.0,
            };
        } else if nx < num {
            let v = y[n / 2];
            y[n / 2] = Complex {
                re: v.re * 0.5,
                im: v.im * 0.5,
            };
        }
    }
    let out = crate::fft::take(fft::irfft(
        &NdArray::from_values(y),
        Some(num),
        -1,
        Norm::Backward,
    )?);
    Ok(out.iter().map(|v| v * (num as f64 / nx as f64)).collect())
}

/// The scaling of a spectral estimate.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum Scaling {
    /// Power spectral density, V²/Hz.
    #[default]
    Density,
    /// Power spectrum, V².
    Spectrum,
}

/// The trend removed from each segment.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum SegmentDetrend {
    /// The mean.
    #[default]
    Constant,
    /// A line.
    Linear,
    /// Nothing.
    None,
}

/// `scipy.signal.welch(x, fs, window, nperseg, noverlap, nfft, detrend, scaling)` for real input, one-sided; returns
/// `(frequencies, power)`.
///
/// # Errors
/// `ValueError` for bad segment parameters.
#[allow(clippy::too_many_arguments)]
pub fn welch(
    x: &[f64],
    fs: f64,
    window: Window,
    nperseg: Option<usize>,
    noverlap: Option<usize>,
    nfft: Option<usize>,
    detrend_kind: SegmentDetrend,
    scaling: Scaling,
) -> Result<(Vec<f64>, Vec<f64>)> {
    let n = x.len();
    let mut nperseg = nperseg.unwrap_or(256);
    if nperseg > n {
        nperseg = n;
    }
    if nperseg == 0 {
        return Err(value_error("nperseg must be positive"));
    }
    let noverlap = noverlap.unwrap_or(nperseg / 2);
    if noverlap >= nperseg {
        return Err(value_error("noverlap must be less than nperseg."));
    }
    let nfft = nfft.unwrap_or(nperseg);
    if nfft < nperseg {
        return Err(value_error(
            "nfft must be greater than or equal to nperseg.",
        ));
    }
    let win = get_window(window, nperseg, true)?;
    let scale = match scaling {
        Scaling::Density => 1.0 / (fs * win.iter().map(|w| w * w).sum::<f64>()),
        Scaling::Spectrum => 1.0 / win.iter().sum::<f64>().powi(2),
    };
    let step = nperseg - noverlap;
    let nseg = (n - noverlap) / step;
    let nfreq = nfft / 2 + 1;
    let mut acc = vec![0.0; nfreq];
    for s in 0..nseg {
        let seg = &x[s * step..s * step + nperseg];
        let seg: Vec<f64> = match detrend_kind {
            SegmentDetrend::Constant => detrend(seg, Trend::Constant)?,
            SegmentDetrend::Linear => detrend(seg, Trend::Linear)?,
            SegmentDetrend::None => seg.to_vec(),
        };
        let windowed: Vec<f64> = seg.iter().zip(&win).map(|(a, b)| a * b).collect();
        let spec = fft::rfft(
            &NdArray::from_values(windowed),
            Some(nfft),
            -1,
            Norm::Backward,
        )?
        .to_vec();
        for (a, z) in acc.iter_mut().zip(&spec) {
            *a += z.re * z.re + z.im * z.im;
        }
    }
    let mut p: Vec<f64> = acc.iter().map(|v| v * scale / nseg as f64).collect();
    // one-sided: double all but the DC and (for even nfft) the Nyquist bin
    let last = if nfft.is_multiple_of(2) {
        nfreq - 1
    } else {
        nfreq
    };
    for v in &mut p[1..last] {
        *v *= 2.0;
    }
    let f: Vec<f64> = (0..nfreq).map(|k| k as f64 * fs / nfft as f64).collect();
    Ok((f, p))
}

/// `scipy.signal.periodogram(x, fs, window='boxcar', nfft, detrend='constant', scaling)` for real input, one-sided.
///
/// # Errors
/// `ValueError` for an empty signal.
pub fn periodogram(
    x: &[f64],
    fs: f64,
    window: Window,
    nfft: Option<usize>,
    detrend_kind: SegmentDetrend,
    scaling: Scaling,
) -> Result<(Vec<f64>, Vec<f64>)> {
    welch(
        x,
        fs,
        window,
        Some(x.len()),
        Some(0),
        nfft,
        detrend_kind,
        scaling,
    )
}

/// `scipy.signal.sawtooth(t, width)`.
#[must_use]
pub fn sawtooth(t: f64, width: f64) -> f64 {
    if !(0.0..=1.0).contains(&width) {
        return f64::NAN;
    }
    let tmod = t.rem_euclid(2.0 * PI);
    let w = 2.0 * PI * width;
    if tmod < w {
        tmod / (PI * width) - 1.0
    } else {
        (PI * (width + 1.0) - tmod) / (PI * (1.0 - width))
    }
}

/// `scipy.signal.square(t, duty)`.
#[must_use]
pub fn square(t: f64, duty: f64) -> f64 {
    if !(0.0..=1.0).contains(&duty) {
        return f64::NAN;
    }
    let tmod = t.rem_euclid(2.0 * PI);
    if tmod < 2.0 * PI * duty { 1.0 } else { -1.0 }
}

/// The sweep of [`chirp`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ChirpMethod {
    /// Linear frequency.
    Linear,
    /// Quadratic frequency.
    Quadratic,
    /// Logarithmic frequency.
    Logarithmic,
    /// Hyperbolic frequency.
    Hyperbolic,
}

/// `scipy.signal.chirp(t, f0, t1, f1, method, phi)` at one time (`vertex_zero` true).
#[must_use]
pub fn chirp(t: f64, f0: f64, t1: f64, f1: f64, method: ChirpMethod, phi: f64) -> f64 {
    let phase = match method {
        ChirpMethod::Linear => {
            let beta = (f1 - f0) / t1;
            2.0 * PI * (f0 * t + 0.5 * beta * t * t)
        }
        ChirpMethod::Quadratic => {
            let beta = (f1 - f0) / (t1 * t1);
            2.0 * PI * (f0 * t + beta * t.powi(3) / 3.0)
        }
        ChirpMethod::Logarithmic => {
            if f0 * f1 <= 0.0 {
                return f64::NAN;
            }
            if f0 == f1 {
                2.0 * PI * f0 * t
            } else {
                let beta = t1 / (f1 / f0).ln();
                2.0 * PI * beta * f0 * ((f1 / f0).powf(t / t1) - 1.0)
            }
        }
        ChirpMethod::Hyperbolic => {
            if f0 * f1 <= 0.0 {
                return f64::NAN;
            }
            if f0 == f1 {
                2.0 * PI * f0 * t
            } else {
                let sing = -f1 * t1 / (f0 - f1);
                2.0 * PI * (-sing * f0) * ((1.0 - t / sing).abs()).ln()
            }
        }
    };
    (phase + phi * PI / 180.0).cos()
}

/// `scipy.signal.unit_impulse(shape, idx)` in one dimension: a one at `idx` (the first sample for `None`).
#[must_use]
pub fn unit_impulse(shape: usize, idx: Option<usize>) -> Vec<f64> {
    let mut v = vec![0.0; shape];
    let at = idx.unwrap_or(0);
    if at < shape {
        v[at] = 1.0;
    }
    v
}

/// `scipy.signal.decimate(x, q)` with the default order-8 Chebyshev type I filter and zero-phase filtering.
///
/// # Errors
/// `ValueError` for `q < 1` or a signal too short for the filter.
pub fn decimate(x: &[f64], q: usize) -> Result<Vec<f64>> {
    if q < 1 {
        return Err(value_error("q must be a positive integer"));
    }
    if q == 1 {
        return Ok(x.to_vec());
    }
    let sos = super::iir::iirfilter_sos(
        8,
        super::iir::Wn::One(0.8 / q as f64),
        super::iir::BandType::Lowpass,
        false,
        super::iir::FilterType::Cheby1(0.05),
        None,
    )?;
    let y = super::filter::sosfiltfilt(&sos, x, None)?;
    Ok(y.iter().step_by(q).copied().collect())
}

/// `numpy.convolve(a, v, 'full')`, exposed for the callers that want the plain convolution.
///
/// # Errors
/// `ValueError` for an empty input.
pub fn full_convolve(a: &[f64], v: &[f64]) -> Result<Vec<f64>> {
    convolve(a, v, Mode::Full)
}

#[cfg(test)]
mod medfilt_tests {
    use super::*;

    /// The sliding sorted window against sorting every window on its own (zero padded), for ties, short signals and kernels longer
    /// than the signal.
    #[test]
    fn medfilt_equals_sorting_each_window() {
        let mut state = 5_u64;
        let mut next = || {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (state >> 33) % 7
        };
        for n in [0_usize, 1, 2, 3, 10, 50, 300] {
            let v: Vec<f64> = (0..n).map(|_| next() as f64 - 3.0).collect();
            for k in [1_usize, 3, 5, 11, 21, 71, 201] {
                let got = medfilt(&v, k).expect("odd kernel");
                let half = k / 2;
                let want: Vec<f64> = (0..n)
                    .map(|i| {
                        let mut w: Vec<f64> = (0..k)
                            .map(|q| {
                                let j = (i + q) as isize - half as isize;
                                if j < 0 || j >= n as isize {
                                    0.0
                                } else {
                                    v[j as usize]
                                }
                            })
                            .collect();
                        w.sort_by(f64::total_cmp);
                        w[half]
                    })
                    .collect();
                assert_eq!(got.len(), want.len());
                for (g, w) in got.iter().zip(&want) {
                    assert_eq!(g, w, "n={n} k={k}");
                }
            }
        }
    }
}

#[cfg(test)]
mod median_network_tests {
    use super::*;

    #[test]
    fn the_network_gives_the_median_of_every_short_window() {
        let x: Vec<f64> = (0..203).map(|i| f64::from(i * i * 31 % 17) - 8.0).collect();
        for k in (1..=NETWORK_MAX).step_by(2) {
            let y = medfilt(&x, k).unwrap();
            let half = (k / 2) as isize;
            for (i, v) in y.iter().enumerate() {
                let mut w: Vec<f64> = (i as isize - half..=i as isize + half)
                    .map(|j| {
                        usize::try_from(j)
                            .ok()
                            .and_then(|j| x.get(j))
                            .map_or(0.0, |v| *v)
                    })
                    .collect();
                w.sort_by(f64::total_cmp);
                assert_eq!(v.to_bits(), w[k / 2].to_bits(), "{k} {i}");
            }
        }
    }
}
