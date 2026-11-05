//! More of `scipy.signal`: `sos2tf`, `findfreqs`, `band_stop_obj`, `sweep_poly`, `firwin_2d`, `max_len_seq`, `hilbert2`, `iircomb`,
//! `minimum_phase`, `envelope`, `oaconvolve` and the chirp z-transform (`czt`, `zoom_fft`, `CZT`, `ZoomFFT`).

#![allow(clippy::cast_precision_loss, clippy::needless_range_loop)]

use std::f64::consts::PI;

use num_core::Complex;
use num_rs::fft::{self, Norm};
use num_rs::ndarray::NdArray;

use super::filter::{Mode, Sos, fftconvolve};
use super::iir::roots;
use super::misc::firwin;
use super::windows::Window;
use crate::special as sp;
use crate::{ErrorKind, NumError, Result};

type C = Complex<f64>;

fn value_error(message: impl Into<String>) -> NumError {
    NumError::new(ErrorKind::Value, message)
}

fn polymul(a: &[f64], b: &[f64]) -> Vec<f64> {
    let mut out = vec![0.0; a.len() + b.len() - 1];
    for (i, x) in a.iter().enumerate() {
        for (j, y) in b.iter().enumerate() {
            out[i + j] += x * y;
        }
    }
    out
}

/// `scipy.signal.sos2tf(sos)`: the transfer function `(b, a)` of cascaded second-order sections.
#[must_use]
pub fn sos2tf(sos: &[Sos]) -> (Vec<f64>, Vec<f64>) {
    let (mut b, mut a) = (vec![1.0], vec![1.0]);
    for s in sos {
        b = polymul(&b, &s[..3]);
        a = polymul(&a, &s[3..]);
    }
    (b, a)
}

/// Whether `findfreqs` takes polynomial coefficients or zeros and poles.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FindFreqsKind {
    /// `num` and `den` are polynomial coefficients.
    Ba,
    /// `num` and `den` are zeros and poles (complex values given as `(re, im)`).
    Zp,
}

/// numpy's `round` of a float to an integer (half to even).
fn round_even(x: f64) -> f64 {
    let r = x.round();
    if (x - x.trunc()).abs() == 0.5 && r % 2.0 != 0.0 {
        r - x.signum()
    } else {
        r
    }
}

/// `scipy.signal.findfreqs(num, den, N, kind='ba')`: a frequency grid (rad/s) that covers the interesting part of a response.
///
/// # Errors
/// `ValueError` for a polynomial with no coefficients.
pub fn findfreqs(num: &[f64], den: &[f64], n: usize, kind: FindFreqsKind) -> Result<Vec<f64>> {
    if num.is_empty() || den.is_empty() {
        return Err(value_error("`num` and `den` must not be empty."));
    }
    let (mut ep, tz): (Vec<C>, Vec<C>) = match kind {
        FindFreqsKind::Ba => (roots(den)?, roots(num)?),
        FindFreqsKind::Zp => (
            den.iter().map(|&d| C { re: d, im: 0.0 }).collect(),
            num.iter().map(|&d| C { re: d, im: 0.0 }).collect(),
        ),
    };
    if ep.is_empty() {
        ep = vec![C {
            re: -1000.0,
            im: 0.0,
        }];
    }
    let mut ez: Vec<C> = ep.into_iter().filter(|z| z.im >= 0.0).collect();
    ez.extend(
        tz.into_iter()
            .filter(|z| z.re.hypot(z.im) < 1e5 && z.im >= 0.0),
    );
    let integ: Vec<f64> = ez
        .iter()
        .map(|z| if z.re.hypot(z.im) < 1e-10 { 1.0 } else { 0.0 })
        .collect();
    let hmax = ez
        .iter()
        .zip(&integ)
        .map(|(z, i)| 3.0 * (z.re + i).abs() + 1.5 * z.im)
        .fold(f64::NEG_INFINITY, f64::max);
    let hfreq = round_even(hmax.log10() + 0.5);
    let lmin = ez
        .iter()
        .zip(&integ)
        .map(|(z, i)| (z.re + i).abs() + 2.0 * z.im)
        .fold(f64::INFINITY, f64::min);
    let lfreq = round_even((0.1 * lmin).log10() - 0.5);
    Ok((0..n)
        .map(|k| {
            let t = if n == 1 {
                0.0
            } else {
                k as f64 / (n - 1) as f64
            };
            10.0_f64.powf(lfreq + (hfreq - lfreq) * t)
        })
        .collect())
}

/// The filter family of [`band_stop_obj`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BandStopType {
    /// Butterworth.
    Butter,
    /// Chebyshev (either type).
    Cheby,
    /// Elliptic.
    Ellip,
}

/// `scipy.signal.band_stop_obj(wp, ind, passb, stopb, gpass, gstop, type)`: the order estimate that the band-stop order functions
/// minimise over a passband edge.
///
/// # Errors
/// `ValueError` for non-positive `gpass` / `gstop` or `gpass >= gstop`.
pub fn band_stop_obj(
    wp: f64,
    ind: usize,
    passb: [f64; 2],
    stopb: &[f64],
    gpass: f64,
    gstop: f64,
    kind: BandStopType,
) -> Result<f64> {
    if gpass <= 0.0 || gstop <= 0.0 {
        return Err(value_error("gpass and gstop must be positive."));
    }
    if gpass >= gstop {
        return Err(value_error("gpass should be smaller than gstop"));
    }
    let mut pb = passb;
    pb[ind] = wp;
    let nat = stopb
        .iter()
        .map(|s| (s * (pb[0] - pb[1]) / (s * s - pb[0] * pb[1])).abs())
        .fold(f64::INFINITY, f64::min);
    let g_stop = 10.0_f64.powf(0.1 * gstop.abs());
    let g_pass = 10.0_f64.powf(0.1 * gpass.abs());
    Ok(match kind {
        BandStopType::Butter => ((g_stop - 1.0) / (g_pass - 1.0)).log10() / (2.0 * nat.log10()),
        BandStopType::Cheby => ((g_stop - 1.0) / (g_pass - 1.0)).sqrt().acosh() / nat.acosh(),
        BandStopType::Ellip => {
            let arg1 = ((g_pass - 1.0) / (g_stop - 1.0)).sqrt();
            let arg0 = 1.0 / nat;
            let (d00, d01) = (sp::ellipk(arg0 * arg0), sp::ellipk(1.0 - arg0 * arg0));
            let (d10, d11) = (sp::ellipk(arg1 * arg1), sp::ellipk(1.0 - arg1 * arg1));
            d00 * d11 / (d01 * d10)
        }
    })
}

/// `scipy.signal.sweep_poly(t, poly, phi)`: a swept-frequency cosine whose instantaneous frequency is the polynomial `poly`
/// (highest degree first); `phi` is in degrees.
#[must_use]
pub fn sweep_poly(t: &[f64], poly: &[f64], phi: f64) -> Vec<f64> {
    // integrate the polynomial: coefficient of degree d becomes c / (d + 1), plus a zero constant
    let deg = poly.len();
    let mut integ: Vec<f64> = poly
        .iter()
        .enumerate()
        .map(|(i, c)| c / (deg - i) as f64)
        .collect();
    integ.push(0.0);
    t.iter()
        .map(|&x| {
            let v = integ.iter().fold(0.0, |acc, c| acc * x + c);
            (2.0 * PI * v + phi * PI / 180.0).cos()
        })
        .collect()
}

/// `scipy.signal.firwin_2d(hsize, window, fc, fs, circular)` (SciPy accepts `pass_zero` and `scale` but ignores them): a 2-D FIR filter from 1-D windows (`window.0`
/// along the first axis, `window.1` along the second; the circular design uses only `window.0`). The result has shape
/// `hsize.0 x hsize.1` (separable) or `hsize.1 x hsize.0` (circular, as SciPy's meshgrid orders it).
///
/// # Errors
/// `ValueError` for a circular design without `fc`, or what `firwin` rejects.
pub fn firwin_2d(
    hsize: (usize, usize),
    window: (Window, Window),
    fc: Option<&[f64]>,
    fs: Option<f64>,
    circular: bool,
) -> Result<Vec<Vec<f64>>> {
    if circular {
        let Some(fc) = fc else {
            return Err(value_error(
                "Cutoff frequency `fc` must be provided when `circular` is True",
            ));
        };
        let n_r = hsize.0.max(hsize.1) * 8;
        let win_r = firwin(n_r, fc, window.0, true, true, fs)?;
        let lin = |n: usize, a: f64, b: f64| -> Vec<f64> {
            (0..n)
                .map(|i| {
                    if n == 1 {
                        a
                    } else {
                        a + (b - a) * i as f64 / (n - 1) as f64
                    }
                })
                .collect()
        };
        let f1 = lin(hsize.0, -1.0, 1.0);
        let f2 = lin(hsize.1, -1.0, 1.0);
        let grid = lin(n_r, 0.0, 1.0);
        let interp = |r: f64| -> f64 {
            if r <= grid[0] {
                return win_r[0];
            }
            if r >= grid[n_r - 1] {
                return win_r[n_r - 1];
            }
            let j = grid.partition_point(|g| *g <= r) - 1;
            let t = (r - grid[j]) / (grid[j + 1] - grid[j]);
            win_r[j] + t * (win_r[j + 1] - win_r[j])
        };
        return Ok(f2
            .iter()
            .map(|b| f1.iter().map(|a| interp((a * a + b * b).sqrt())).collect())
            .collect());
    }
    let cut = fc.ok_or_else(|| value_error("`fc` is required"))?;
    let row = firwin(hsize.0, cut, window.0, true, true, fs)?;
    let col = firwin(hsize.1, cut, window.1, true, true, fs)?;
    Ok(row
        .iter()
        .map(|r| col.iter().map(|c| r * c).collect())
        .collect())
}

fn mls_taps(nbits: usize) -> Option<&'static [usize]> {
    Some(match nbits {
        2 => &[1],
        3 => &[2],
        4 => &[3],
        5 => &[3],
        6 => &[5],
        7 => &[6],
        8 => &[7, 6, 1],
        9 => &[5],
        10 => &[7],
        11 => &[9],
        12 => &[11, 10, 4],
        13 => &[12, 11, 8],
        14 => &[13, 12, 2],
        15 => &[14],
        16 => &[15, 13, 4],
        17 => &[14],
        18 => &[11],
        19 => &[18, 17, 14],
        20 => &[17],
        21 => &[19],
        22 => &[21],
        23 => &[18],
        24 => &[23, 22, 17],
        25 => &[22],
        26 => &[25, 24, 20],
        27 => &[26, 25, 22],
        28 => &[25],
        29 => &[27],
        30 => &[29, 28, 7],
        31 => &[28],
        32 => &[31, 30, 10],
        _ => return None,
    })
}

/// `scipy.signal.max_len_seq(nbits, state, length, taps)`: a maximum length sequence of zeros and ones, and the final register
/// state.
///
/// # Errors
/// `ValueError` for unknown `nbits` without `taps`, a bad `taps`, or an all-zero or mis-sized `state`.
pub fn max_len_seq(
    nbits: usize,
    state: Option<&[u8]>,
    length: Option<usize>,
    taps: Option<&[usize]>,
) -> Result<(Vec<u8>, Vec<u8>)> {
    let taps: Vec<usize> = match taps {
        None => mls_taps(nbits)
            .ok_or_else(|| value_error("nbits must be between 2 and 32 if taps is None"))?
            .to_vec(),
        Some(t) => {
            let mut v = t.to_vec();
            v.sort_unstable();
            v.dedup();
            v.reverse();
            if v.is_empty() || v.iter().any(|&x| x > nbits) {
                return Err(value_error(
                    "taps must be non-empty with values between zero and nbits (inclusive)",
                ));
            }
            v
        }
    };
    let length = length.unwrap_or((1usize << nbits) - 1);
    let mut st: Vec<u8> = match state {
        None => vec![1; nbits],
        Some(s) => s.iter().map(|&b| u8::from(b != 0)).collect(),
    };
    if st.len() != nbits {
        return Err(value_error("state must be a 1-D array of size nbits"));
    }
    if st.iter().all(|&b| b == 0) {
        return Err(value_error("state must not be all zeros"));
    }
    let mut seq = Vec::with_capacity(length);
    let mut idx = 0usize;
    for _ in 0..length {
        let mut feedback = st[idx];
        seq.push(feedback);
        for &t in &taps {
            feedback ^= st[(t + idx) % nbits];
        }
        st[idx] = feedback;
        idx = (idx + 1) % nbits;
    }
    let mut out = vec![0u8; nbits];
    out[..nbits - idx].copy_from_slice(&st[idx..]);
    out[nbits - idx..].copy_from_slice(&st[..idx]);
    Ok((seq, out))
}

fn fft_axis(a: &NdArray<C>, n: usize, axis: isize, inverse: bool) -> Result<NdArray<C>> {
    if inverse {
        fft::ifft(a, Some(n), axis, Norm::Backward)
    } else {
        fft::fft(a, Some(n), axis, Norm::Backward)
    }
}

/// `scipy.signal.hilbert2(x, N)`: the analytic signal of a real matrix along both axes.
///
/// # Errors
/// `ValueError` for an empty or ragged input, or a zero size.
pub fn hilbert2(x: &[Vec<f64>], n: Option<(usize, usize)>) -> Result<Vec<Vec<C>>> {
    let rows = x.len();
    let cols = x.first().map_or(0, Vec::len);
    if rows == 0 || cols == 0 || x.iter().any(|r| r.len() != cols) {
        return Err(value_error("x must be a non-empty matrix"));
    }
    let (n0, n1) = n.unwrap_or((rows, cols));
    if n0 == 0 || n1 == 0 {
        return Err(value_error("N must be positive."));
    }
    let flat: Vec<f64> = x.iter().flatten().copied().collect();
    let a = NdArray::from_vec(flat, &[rows, cols])?;
    let xf = fft::fft2(&a, Some(&[n0, n1]), None, Norm::Backward)?;
    let mut m = xf.to_vec();
    let (k0, k1) = (n0.div_ceil(2), n1.div_ceil(2));
    for i in 0..n0 {
        for j in 0..n1 {
            let mut f = 1.0;
            if (1..k0).contains(&i) {
                f *= 2.0;
            }
            if (1..k1).contains(&j) {
                f *= 2.0;
            }
            if i >= k0 || j >= k1 {
                f = 0.0;
            }
            let v = &mut m[i * n1 + j];
            v.re *= f;
            v.im *= f;
        }
    }
    let back = fft::ifft2(
        &NdArray::from_vec(m, &[n0, n1])?,
        None,
        None,
        Norm::Backward,
    )?
    .to_vec();
    Ok(back.chunks(n1).map(<[C]>::to_vec).collect())
}

/// `scipy.signal.iircomb(w0, Q, ftype, fs, pass_zero)`: a notching or peaking comb filter `(b, a)`.
///
/// # Errors
/// `ValueError` for `w0` outside `(0, fs/2)`, `fs` not divisible by `w0`, or an unknown `ftype`.
pub fn iircomb(
    w0: f64,
    q: f64,
    ftype: &str,
    fs: f64,
    pass_zero: bool,
) -> Result<(Vec<f64>, Vec<f64>)> {
    let ftype = ftype.to_lowercase();
    if !(0.0 < w0 && w0 < fs / 2.0) {
        return Err(value_error(format!(
            "w0 must be between 0 and {} (Nyquist), but given {w0}.",
            fs / 2.0
        )));
    }
    if ftype != "notch" && ftype != "peak" {
        return Err(value_error("ftype must be either notch or peak."));
    }
    let n = (fs / w0).round() as usize;
    if (w0 - fs / n as f64).abs() / fs > 1e-14 {
        return Err(value_error("fs must be divisible by w0."));
    }
    let w0r = 2.0 * PI * w0 / fs;
    let w_delta = w0r / q;
    let (g0, g) = if ftype == "notch" {
        (1.0, 0.0)
    } else {
        (0.0, 1.0)
    };
    let beta = (n as f64 * w_delta / 4.0).tan();
    let ax = (1.0 - beta) / (1.0 + beta);
    let bx = (g0 + g * beta) / (1.0 + beta);
    let cx = (g0 - g * beta) / (1.0 + beta);
    let negative = (ftype == "peak" && pass_zero) || (ftype == "notch" && !pass_zero);
    let sgn = if negative { -1.0 } else { 1.0 };
    let mut b = vec![0.0; n + 1];
    b[0] = bx;
    b[n] = sgn * cx;
    let mut a = vec![0.0; n + 1];
    a[0] = 1.0;
    a[n] = sgn * ax;
    Ok((b, a))
}

/// The method of [`minimum_phase`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MinPhaseMethod {
    /// The homomorphic (cepstral) method.
    Homomorphic,
    /// The Hilbert-transform method.
    Hilbert,
}

fn real_fft(h: &[f64], n: usize) -> Result<Vec<C>> {
    Ok(fft::fft(
        &NdArray::from_values(h.to_vec()),
        Some(n),
        -1,
        Norm::Backward,
    )?
    .to_vec())
}

fn cfft(v: Vec<C>, inverse: bool) -> Result<Vec<C>> {
    let n = v.len();
    Ok(fft_axis(&NdArray::from_values(v), n, -1, inverse)?.to_vec())
}

/// `scipy.signal.minimum_phase(h, method, n_fft, half)`: the minimum-phase filter with the magnitude response of the
/// linear-phase `h`.
///
/// # Errors
/// `ValueError` for fewer than three taps, `n_fft` below the length, or `half = false` with the Hilbert method.
pub fn minimum_phase(
    h: &[f64],
    method: MinPhaseMethod,
    n_fft: Option<usize>,
    half: bool,
) -> Result<Vec<f64>> {
    if h.len() <= 2 {
        return Err(value_error("h must be 1-D and at least 2 samples long"));
    }
    if method == MinPhaseMethod::Hilbert && !half {
        return Err(value_error(
            "`half=False` is only supported when `method='homomorphic'`",
        ));
    }
    let n_half = h.len() / 2;
    let n_fft = n_fft
        .unwrap_or_else(|| 2usize.pow((2.0 * (h.len() as f64 - 1.0) / 0.01).log2().ceil() as u32));
    if n_fft < h.len() {
        return Err(value_error(format!(
            "n_fft must be at least len(h)=={}",
            h.len()
        )));
    }
    let h_min: Vec<f64> = match method {
        MinPhaseMethod::Hilbert => {
            let spec = real_fft(h, n_fft)?;
            let step = 2.0 * PI / n_fft as f64 * n_half as f64;
            let mut hh: Vec<f64> = spec
                .iter()
                .enumerate()
                .map(|(k, z)| {
                    let w = k as f64 * step;
                    z.re * w.cos() - z.im * w.sin()
                })
                .collect();
            let dp = hh.iter().copied().fold(f64::NEG_INFINITY, f64::max) - 1.0;
            let ds = -hh.iter().copied().fold(f64::INFINITY, f64::min);
            let s = 4.0 / ((1.0 + dp + ds).sqrt() + (1.0 - dp + ds).sqrt()).powi(2);
            for v in &mut hh {
                *v = ((*v + ds) * s).sqrt() + 1e-10;
            }
            // the modified discrete Hilbert transform of the magnitude
            let nn = hh.len();
            let logs: Vec<C> = hh
                .iter()
                .map(|v| C {
                    re: v.ln(),
                    im: 0.0,
                })
                .collect();
            let cep = cfft(logs, true)?;
            let midpt = nn / 2;
            let mut sig = vec![0.0; nn];
            for v in &mut sig[1..midpt + nn % 2] {
                *v = 1.0;
            }
            for v in &mut sig[midpt + 1..] {
                *v = -1.0;
            }
            let weighted: Vec<C> = cep
                .iter()
                .zip(&sig)
                .map(|(z, w)| C {
                    re: z.re * w,
                    im: z.im * w,
                })
                .collect();
            let sp2 = cfft(weighted, false)?;
            let prod: Vec<C> = sp2
                .iter()
                .zip(&hh)
                .map(|(z, mag)| {
                    let m = z.re.exp() * mag;
                    C {
                        re: m * z.im.cos(),
                        im: m * z.im.sin(),
                    }
                })
                .collect();
            cfft(prod, true)?.iter().map(|z| z.re).collect()
        }
        MinPhaseMethod::Homomorphic => {
            let spec = real_fft(h, n_fft)?;
            let mut mag: Vec<f64> = spec.iter().map(|z| z.re.hypot(z.im)).collect();
            let smallest = mag
                .iter()
                .copied()
                .filter(|v| *v > 0.0)
                .fold(f64::INFINITY, f64::min);
            for v in &mut mag {
                *v += 1e-7 * smallest;
                *v = v.ln();
                if half {
                    *v *= 0.5;
                }
            }
            let cep = cfft(mag.iter().map(|&v| C { re: v, im: 0.0 }).collect(), true)?;
            let mut win = vec![0.0; n_fft];
            win[0] = 1.0;
            let stop = n_fft / 2;
            for w in &mut win[1..stop] {
                *w = 2.0;
            }
            win[stop] = 1.0 + (n_fft % 2) as f64;
            let weighted: Vec<C> = cep
                .iter()
                .zip(&win)
                .map(|(z, w)| C {
                    re: z.re * w,
                    im: 0.0,
                })
                .collect();
            let sp2 = cfft(weighted, false)?;
            let ex: Vec<C> = sp2
                .iter()
                .map(|z| {
                    let m = z.re.exp();
                    C {
                        re: m * z.im.cos(),
                        im: m * z.im.sin(),
                    }
                })
                .collect();
            cfft(ex, true)?.iter().map(|z| z.re).collect()
        }
    };
    let n_out = if half { n_half + h.len() % 2 } else { h.len() };
    Ok(h_min[..n_out].to_vec())
}

/// `scipy.signal.oaconvolve(in1, in2, mode)` for one-dimensional inputs (the overlap-add and the plain FFT convolution agree).
///
/// # Errors
/// As [`fftconvolve`].
pub fn oaconvolve(in1: &[f64], in2: &[f64], mode: Mode) -> Result<Vec<f64>> {
    fftconvolve(in1, in2, mode)
}

/// The chirp z-transform `scipy.signal.CZT`: `X_k = sum_n x_n (a w^-k)^-n`, `k = 0..m`.
#[derive(Clone, Copy, Debug)]
pub struct Czt {
    n: usize,
    m: usize,
    w: C,
    a: C,
}

fn cpow_polar(base_ln: C, e: f64) -> C {
    let m = (base_ln.re * e).exp();
    C {
        re: m * (base_ln.im * e).cos(),
        im: m * (base_ln.im * e).sin(),
    }
}

fn cln(z: C) -> C {
    C {
        re: z.re.hypot(z.im).ln(),
        im: z.im.atan2(z.re),
    }
}

impl Czt {
    /// A transform of `n` points to `m` points (default `n`), on the spiral `a w^-k` (`w` defaults to `exp(-2 pi i / m)`).
    ///
    /// # Errors
    /// `ValueError` for `n < 1` or `m < 1`.
    pub fn new(n: usize, m: Option<usize>, w: Option<C>, a: C) -> Result<Self> {
        let m = m.unwrap_or(n);
        if n < 1 || m < 1 {
            return Err(value_error("Invalid number of CZT data points specified."));
        }
        let w = w.unwrap_or(C {
            re: (-2.0 * PI / m as f64).cos(),
            im: (-2.0 * PI / m as f64).sin(),
        });
        Ok(Self { n, m, w, a })
    }

    /// The spiral's `w`.
    #[must_use]
    pub fn w(&self) -> C {
        self.w
    }

    /// The spiral's `a`.
    #[must_use]
    pub fn a(&self) -> C {
        self.a
    }

    /// The points `a w^-k` where the transform is evaluated.
    #[must_use]
    pub fn points(&self) -> Vec<C> {
        super::more::czt_points(self.m, Some(self.w), self.a)
    }

    /// The transform of `x`.
    ///
    /// # Errors
    /// `ValueError` unless `x` has the length given at construction.
    pub fn transform(&self, x: &[C]) -> Result<Vec<C>> {
        if x.len() != self.n {
            return Err(value_error(format!(
                "CZT defined for length {}, not {}",
                self.n,
                x.len()
            )));
        }
        let (la, lw) = (cln(self.a), cln(self.w));
        let mut out = Vec::with_capacity(self.m);
        for k in 0..self.m {
            let mut acc = C { re: 0.0, im: 0.0 };
            for (n, xn) in x.iter().enumerate() {
                // x_n a^-n w^(n k)
                let ln = C {
                    re: -la.re * n as f64 + lw.re * (n * k) as f64,
                    im: -la.im * n as f64 + lw.im * (n * k) as f64,
                };
                let f = cpow_polar(ln, 1.0);
                acc.re += xn.re * f.re - xn.im * f.im;
                acc.im += xn.re * f.im + xn.im * f.re;
            }
            out.push(acc);
        }
        Ok(out)
    }
}

/// `scipy.signal.czt(x, m, w, a)`.
///
/// # Errors
/// As [`Czt::new`].
pub fn czt(x: &[C], m: Option<usize>, w: Option<C>, a: C) -> Result<Vec<C>> {
    Czt::new(x.len(), m, w, a)?.transform(x)
}

/// `scipy.signal.ZoomFFT(n, fn, m, fs, endpoint)`: a chirp z-transform over the frequency band `fn = (f1, f2)`.
///
/// # Errors
/// `ValueError` for `n < 1` or `m < 1`.
pub fn zoom_fft_plan(
    n: usize,
    fn_: (f64, f64),
    m: Option<usize>,
    fs: f64,
    endpoint: bool,
) -> Result<Czt> {
    let m = m.unwrap_or(n);
    if n < 1 || m < 1 {
        return Err(value_error("Invalid number of CZT data points specified."));
    }
    let (f1, f2) = fn_;
    let mf = m as f64;
    let scale = if endpoint {
        ((f2 - f1) * mf) / (fs * (mf - 1.0))
    } else {
        (f2 - f1) / fs
    };
    let a = C {
        re: (2.0 * PI * f1 / fs).cos(),
        im: (2.0 * PI * f1 / fs).sin(),
    };
    let ang = -2.0 * PI / mf * scale;
    let w = C {
        re: ang.cos(),
        im: ang.sin(),
    };
    Ok(Czt { n, m, w, a })
}

/// `scipy.signal.zoom_fft(x, fn, m, fs, endpoint)`.
///
/// # Errors
/// As [`zoom_fft_plan`].
pub fn zoom_fft(
    x: &[C],
    fn_: (f64, f64),
    m: Option<usize>,
    fs: f64,
    endpoint: bool,
) -> Result<Vec<C>> {
    zoom_fft_plan(x.len(), fn_, m, fs, endpoint)?.transform(x)
}

/// What `envelope` keeps of the signal outside the band.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EnvelopeResidual {
    /// Only the envelope.
    None,
    /// The envelope and the low-pass residual.
    Lowpass,
    /// The envelope and everything outside the band.
    All,
}

/// `scipy.signal.envelope(z, bp_in, n_out, squared, residual)` for a real signal: the envelope and (optionally) the residual.
///
/// # Errors
/// `ValueError` for an empty signal or a band outside `-n/2 <= start < stop <= (n+1)/2`.
pub fn envelope(
    z: &[f64],
    bp_in: (Option<i64>, Option<i64>),
    n_out: Option<usize>,
    squared: bool,
    residual: EnvelopeResidual,
) -> Result<(Vec<f64>, Option<Vec<f64>>)> {
    let n = z.len() as i64;
    if n == 0 {
        return Err(value_error("z.shape[axis] not > 0"));
    }
    let n_out = n_out.map_or(n, |v| v as i64);
    if n_out <= 0 {
        return Err(value_error("n_out is not a positive integer or None!"));
    }
    let fak = n_out as f64 / n as f64;
    let start = bp_in.0.unwrap_or(-(n / 2));
    let stop = bp_in.1.unwrap_or((n + 1) / 2);
    if !(-n / 2 <= start && start < stop && stop <= (n + 1) / 2) {
        return Err(value_error(
            "`-n//2 <= bp_in[0] < bp_in[1] <= (n+1)//2` does not hold",
        ));
    }
    // spectrum of the real signal: only the non-negative bins, the others zero
    let full = fft::fft(&NdArray::from_values(z.to_vec()), None, -1, Norm::Backward)?.to_vec();
    let nu = n as usize;
    let mut zbins = vec![C { re: 0.0, im: 0.0 }; nu];
    zbins[..nu / 2 + 1].copy_from_slice(&full[..nu / 2 + 1]);
    let scale = |v: &mut C, f: f64| {
        v.re *= f;
        v.im *= f;
    };
    if start > 0 {
        for i in start..stop {
            scale(&mut zbins[i as usize], 2.0);
        }
    } else if stop > 0 {
        for i in 1..stop {
            scale(&mut zbins[i as usize], 2.0);
        }
    }
    let at = |i: i64| -> C { zbins[i.rem_euclid(n) as usize] };
    // the baseband band, in fftshift order for a band that straddles zero
    let band: Vec<C> = (start..stop).map(at).collect();
    let ifft_n = fft::ifft(
        &NdArray::from_values(band),
        Some(n_out as usize),
        -1,
        Norm::Backward,
    )?
    .to_vec();
    let z_bb: Vec<C> = ifft_n
        .iter()
        .map(|v| C {
            re: v.re * fak,
            im: v.im * fak,
        })
        .collect();
    let env: Vec<f64> = z_bb
        .iter()
        .map(|v| {
            if squared {
                v.re * v.re + v.im * v.im
            } else {
                v.re.hypot(v.im)
            }
        })
        .collect();
    if residual == EnvelopeResidual::None {
        return Ok((env, None));
    }
    // the residual: zero the band (and, for the low-pass, the positive bins above it), then back to the time domain
    let mut res = zbins.clone();
    let zero = C { re: 0.0, im: 0.0 };
    if !(start <= 0 && 0 < stop) {
        for i in start..stop {
            res[i.rem_euclid(n) as usize] = zero;
        }
    } else {
        for i in 0..stop {
            res[i as usize] = zero;
        }
        for i in start..0 {
            res[i.rem_euclid(n) as usize] = zero;
        }
    }
    if residual == EnvelopeResidual::Lowpass {
        if stop > 0 {
            for i in stop..(n + 1) / 2 {
                res[i as usize] = zero;
            }
        } else {
            for i in start..0 {
                res[i.rem_euclid(n) as usize] = zero;
            }
            for i in 0..(n + 1) / 2 {
                res[i as usize] = zero;
            }
        }
    }
    let m = (n.min(n_out)) as usize;
    if n_out != n && m.is_multiple_of(2) {
        let f = if n_out < n { 2.0 } else { 0.5 };
        scale(&mut res[m / 2], f);
    }
    let half: Vec<C> = res[..nu / 2 + 1].to_vec();
    let out = fft::irfft(
        &NdArray::from_values(half),
        Some(n_out as usize),
        -1,
        Norm::Backward,
    )?
    .to_vec();
    Ok((env, Some(out.iter().map(|v| v * fak).collect())))
}

/// The method `choose_conv_method` picks.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ConvMethod {
    /// The direct sum.
    Direct,
    /// Through the FFT.
    Fft,
}

/// `scipy.signal.choose_conv_method(in1, in2, mode)` (without `measure`) for one-dimensional inputs of the given lengths: the
/// faster of the direct and FFT convolutions, by SciPy's fitted operation-count model.
#[must_use]
pub fn choose_conv_method(len1: usize, len2: usize, mode: Mode) -> ConvMethod {
    let (s1, s2) = (len1 as f64, len2 as f64);
    let direct_ops = match mode {
        Mode::Full => s1 * s2,
        Mode::Valid => {
            if s2 >= s1 {
                (s2 - s1 + 1.0) * s1
            } else {
                (s1 - s2 + 1.0) * s2
            }
        }
        Mode::Same => {
            if s1 < s2 {
                s1 * s2
            } else {
                s1 * s2 - (len2 / 2) as f64 * len2.div_ceil(2) as f64
            }
        }
    };
    let n = s1 + s2 - 1.0;
    let fft_ops = 3.0 * n * n.ln();
    let offset = -1e-3;
    let (o_fft, o_direct, o_offset) = match mode {
        Mode::Valid => (1.890_957_37e-9, 2.136_498_5e-10, offset),
        Mode::Full => (1.764_907_0e-9, 2.141_483_1e-10, offset),
        Mode::Same => {
            if len2 <= len1 {
                (3.264_665_4e-9, 2.847_827_7e-10, offset)
            } else {
                (3.216_354_04e-9, 1.177_325_3e-8, -1e-5)
            }
        }
    };
    if o_fft * fft_ops < o_direct * direct_ops + o_offset {
        ConvMethod::Fft
    } else {
        ConvMethod::Direct
    }
}

/// `scipy.signal.sepfir2d(input, hrow, hcol)`: a separable FIR filter (`hrow` along the columns, `hcol` down the rows) with
/// mirror-symmetric (`reflect`) boundaries.
///
/// # Errors
/// `ValueError` for an empty or ragged image, or filters that are empty or of even length.
pub fn sepfir2d(input: &[Vec<f64>], hrow: &[f64], hcol: &[f64]) -> Result<Vec<Vec<f64>>> {
    let rows = input.len();
    let cols = input.first().map_or(0, Vec::len);
    if rows == 0
        || cols == 0
        || input.iter().any(|r| r.len() != cols)
        || hrow.is_empty()
        || hcol.is_empty()
    {
        return Err(value_error(
            "input must be a non-empty matrix and the filters non-empty",
        ));
    }
    if hrow.len().is_multiple_of(2) || hcol.len().is_multiple_of(2) {
        return Err(value_error("hrow and hcol must be odd length"));
    }
    // a one-dimensional convolution with `reflect` extension, kernel centred at len / 2
    let conv = |line: &[f64], h: &[f64]| -> Vec<f64> {
        let n = line.len() as i64;
        let reflect = |mut i: i64| -> usize {
            let period = 2 * n;
            i = i.rem_euclid(period);
            (if i >= n { period - 1 - i } else { i }) as usize
        };
        let centre = (h.len() / 2) as i64;
        (0..n)
            .map(|i| {
                h.iter()
                    .enumerate()
                    .map(|(k, hk)| hk * line[reflect(i + centre - k as i64)])
                    .sum()
            })
            .collect()
    };
    let by_rows: Vec<Vec<f64>> = input.iter().map(|r| conv(r, hrow)).collect();
    let mut out = vec![vec![0.0; cols]; rows];
    for j in 0..cols {
        let column: Vec<f64> = by_rows.iter().map(|r| r[j]).collect();
        for (i, v) in conv(&column, hcol).into_iter().enumerate() {
            out[i][j] = v;
        }
    }
    Ok(out)
}
