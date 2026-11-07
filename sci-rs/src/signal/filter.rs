//! Linear filtering: `lfilter`, `lfilter_zi`, `filtfilt`, `sosfilt`, `sosfilt_zi`, `sosfiltfilt`, `convolve`, `correlate`,
//! `fftconvolve`, `deconvolve`, `freqz`.

use std::f64::consts::PI;

use num_core::Complex;
use num_rs::fft::{self, Norm};
use num_rs::ndarray::NdArray;

use crate::{ErrorKind, NumError, Result};

fn value_error(message: impl Into<String>) -> NumError {
    NumError::new(ErrorKind::Value, message)
}

/// The output of [`lfilter`]: the filtered signal and the final filter state.
#[derive(Clone, Debug, PartialEq)]
pub struct Filtered {
    /// The filtered signal.
    pub y: Vec<f64>,
    /// The final state of the filter delays.
    pub zf: Vec<f64>,
}

fn normalised(b: &[f64], a: &[f64]) -> Result<(Vec<f64>, Vec<f64>)> {
    if a.is_empty() || a[0] == 0.0 {
        return Err(value_error(
            "BUG: a[0] must be nonzero... the first denominator coefficient may not be zero",
        ));
    }
    if b.is_empty() {
        return Err(value_error("b must not be empty"));
    }
    let n = a.len().max(b.len());
    let a0 = a[0];
    let mut bb: Vec<f64> = b.iter().map(|v| v / a0).collect();
    let mut aa: Vec<f64> = a.iter().map(|v| v / a0).collect();
    bb.resize(n, 0.0);
    aa.resize(n, 0.0);
    Ok((bb, aa))
}

/// `scipy.signal.lfilter(b, a, x, zi)`: the IIR or FIR filter `a y = b x` in transposed direct form II.
///
/// # Errors
/// `ValueError` for a zero leading denominator coefficient or a state of the wrong length.
pub fn lfilter(b: &[f64], a: &[f64], x: &[f64], zi: Option<&[f64]>) -> Result<Filtered> {
    let (bb, aa) = normalised(b, a)?;
    let n = bb.len();
    let mut z = match zi {
        Some(z) => {
            if z.len() != n - 1 {
                return Err(value_error(format!(
                    "The number of initial conditions must be max([len(a),len(b)]) - 1. Got {} but expected {}",
                    z.len(),
                    n - 1
                )));
            }
            z.to_vec()
        }
        None => vec![0.0; n - 1],
    };
    let mut y = Vec::with_capacity(x.len());
    for &xi in x {
        if n == 1 {
            y.push(bb[0] * xi);
            continue;
        }
        let yi = bb[0] * xi + z[0];
        for j in 0..n - 2 {
            z[j] = bb[j + 1] * xi + z[j + 1] - aa[j + 1] * yi;
        }
        z[n - 2] = bb[n - 1] * xi - aa[n - 1] * yi;
        y.push(yi);
    }
    Ok(Filtered { y, zf: z })
}

/// `scipy.signal.lfilter_zi(b, a)`: the initial state for a step response of steady state.
///
/// # Errors
/// `ValueError` for a zero leading coefficient or a singular system.
pub fn lfilter_zi(b: &[f64], a: &[f64]) -> Result<Vec<f64>> {
    let (bb, aa) = normalised(b, a)?;
    let n = bb.len();
    if n < 2 {
        return Ok(Vec::new());
    }
    // I - A with A the transposed companion matrix of a
    let m = n - 1;
    let mut iminus = vec![0.0; m * m];
    for i in 0..m {
        iminus[i * m + i] = 1.0;
    }
    // companion(a) has first row -a[1:]/a[0] and ones on the sub-diagonal; its transpose has the first column -a[1:]
    for i in 0..m {
        iminus[i * m] += aa[i + 1];
        if i + 1 < m {
            iminus[i * m + i + 1] -= 1.0;
        }
    }
    let rhs: Vec<f64> = (0..m).map(|i| bb[i + 1] - aa[i + 1] * bb[0]).collect();
    let am = NdArray::from_vec(iminus, &[m, m])?;
    let bm = NdArray::from_values(rhs);
    Ok(crate::linalg::solve(&am, &bm, crate::linalg::AssumeA::General, false, false)?.to_vec())
}

fn odd_ext(x: &[f64], n: usize) -> Result<Vec<f64>> {
    if n < 1 {
        return Ok(x.to_vec());
    }
    if n > x.len() - 1 {
        return Err(value_error(format!(
            "The extension length n ({n}) is too big. It must not exceed x.shape[axis]-1, which is {}.",
            x.len() - 1
        )));
    }
    let len = x.len();
    let left_end = x[0];
    let right_end = x[len - 1];
    let mut out: Vec<f64> = (1..=n).rev().map(|i| 2.0 * left_end - x[i]).collect();
    out.extend_from_slice(x);
    out.extend((1..=n).map(|i| 2.0 * right_end - x[len - 1 - i]));
    Ok(out)
}

/// `scipy.signal.filtfilt(b, a, x, padlen)`: zero-phase forward-backward filtering with odd padding.
///
/// # Errors
/// `ValueError` if `x` is not longer than the pad.
pub fn filtfilt(b: &[f64], a: &[f64], x: &[f64], padlen: Option<usize>) -> Result<Vec<f64>> {
    let ntaps = a.len().max(b.len());
    let edge = padlen.unwrap_or(3 * ntaps);
    if x.len() <= edge {
        return Err(value_error(format!(
            "The length of the input vector x must be greater than padlen, which is {edge}."
        )));
    }
    let ext = odd_ext(x, edge)?;
    let zi = lfilter_zi(b, a)?;
    let x0 = ext[0];
    let zi0: Vec<f64> = zi.iter().map(|v| v * x0).collect();
    let first = lfilter(b, a, &ext, Some(&zi0))?;
    let y0 = first.y[first.y.len() - 1];
    let rev: Vec<f64> = first.y.iter().rev().copied().collect();
    let zi1: Vec<f64> = zi.iter().map(|v| v * y0).collect();
    let second = lfilter(b, a, &rev, Some(&zi1))?;
    let y: Vec<f64> = second.y.iter().rev().copied().collect();
    Ok(y[edge..y.len() - edge].to_vec())
}

/// A second-order section: `[b0, b1, b2, a0, a1, a2]`.
pub type Sos = [f64; 6];

/// `scipy.signal.sosfilt(sos, x, zi)`: the cascade of second-order sections. `zi` is two delays per section.
///
/// # Errors
/// `ValueError` for a section with a zero `a0` or a state of the wrong size.
pub fn sosfilt(
    sos: &[Sos],
    x: &[f64],
    zi: Option<&[[f64; 2]]>,
) -> Result<(Vec<f64>, Vec<[f64; 2]>)> {
    let mut state: Vec<[f64; 2]> = match zi {
        Some(z) => {
            if z.len() != sos.len() {
                return Err(value_error("Invalid zi shape."));
            }
            z.to_vec()
        }
        None => vec![[0.0; 2]; sos.len()],
    };
    for s in sos {
        if s[3] != 1.0 {
            return Err(value_error(
                "The sos must be normalised: a0 == 1... (a0 is 1 in every section)",
            ));
        }
    }
    // a sample goes through all the sections before the next one starts: the recurrences of the sections do not wait for each other
    // (the arithmetic of each section is the same whichever way the loops are nested)
    let mut y = x.to_vec();
    for v in &mut y {
        let mut xi = *v;
        for (s, st) in sos.iter().zip(state.iter_mut()) {
            let yi = s[0] * xi + st[0];
            st[0] = s[1] * xi - s[4] * yi + st[1];
            st[1] = s[2] * xi - s[5] * yi;
            xi = yi;
        }
        *v = xi;
    }
    Ok((y, state))
}

/// `scipy.signal.sosfilt_zi(sos)`: the steady-state initial conditions for a step of unit height.
///
/// # Errors
/// As [`lfilter_zi`].
pub fn sosfilt_zi(sos: &[Sos]) -> Result<Vec<[f64; 2]>> {
    let mut zi = Vec::with_capacity(sos.len());
    let mut scale = 1.0;
    for s in sos {
        let b = [s[0], s[1], s[2]];
        let a = [s[3], s[4], s[5]];
        let z = lfilter_zi(&b, &a)?;
        zi.push([scale * z[0], scale * z[1]]);
        // the dc gain of the section scales the next one
        scale *= b.iter().sum::<f64>() / a.iter().sum::<f64>();
    }
    Ok(zi)
}

/// `scipy.signal.sosfiltfilt(sos, x, padlen)`.
///
/// # Errors
/// `ValueError` if `x` is not longer than the pad.
pub fn sosfiltfilt(sos: &[Sos], x: &[f64], padlen: Option<usize>) -> Result<Vec<f64>> {
    let zeros_b = sos.iter().filter(|s| s[2] == 0.0).count();
    let zeros_a = sos.iter().filter(|s| s[5] == 0.0).count();
    let ntaps = 2 * sos.len() + 1 - zeros_b.min(zeros_a);
    let edge = padlen.unwrap_or(3 * ntaps);
    if x.len() <= edge {
        return Err(value_error(format!(
            "The length of the input vector x must be greater than padlen, which is {edge}."
        )));
    }
    let ext = odd_ext(x, edge)?;
    let zi = sosfilt_zi(sos)?;
    let x0 = ext[0];
    let zi0: Vec<[f64; 2]> = zi.iter().map(|z| [z[0] * x0, z[1] * x0]).collect();
    let (y, _) = sosfilt(sos, &ext, Some(&zi0))?;
    let y0 = y[y.len() - 1];
    let rev: Vec<f64> = y.iter().rev().copied().collect();
    let zi1: Vec<[f64; 2]> = zi.iter().map(|z| [z[0] * y0, z[1] * y0]).collect();
    let (y2, _) = sosfilt(sos, &rev, Some(&zi1))?;
    let out: Vec<f64> = y2.iter().rev().copied().collect();
    Ok(out[edge..out.len() - edge].to_vec())
}

/// The size of the output of a convolution or correlation.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum Mode {
    /// The full discrete linear convolution.
    #[default]
    Full,
    /// The central part, of the length of the larger input.
    Same,
    /// Only where the inputs overlap completely.
    Valid,
}

fn crop(full: Vec<f64>, n1: usize, n2: usize, mode: Mode) -> Vec<f64> {
    match mode {
        Mode::Full => full,
        Mode::Same => {
            let start = (full.len() - n1) / 2;
            full[start..start + n1].to_vec()
        }
        Mode::Valid => {
            let len = n1.max(n2) - n1.min(n2) + 1;
            let start = n1.min(n2) - 1;
            full[start..start + len].to_vec()
        }
    }
}

/// `numpy.convolve` by the definition.
fn convolve_direct(a: &[f64], v: &[f64]) -> Vec<f64> {
    let mut out = vec![0.0; a.len() + v.len() - 1];
    for (i, x) in a.iter().enumerate() {
        for (j, y) in v.iter().enumerate() {
            out[i + j] += x * y;
        }
    }
    out
}

/// `scipy.signal.fftconvolve(in1, in2, mode)`.
///
/// # Errors
/// `ValueError` for an empty input.
pub fn fftconvolve(in1: &[f64], in2: &[f64], mode: Mode) -> Result<Vec<f64>> {
    if in1.is_empty() || in2.is_empty() {
        return Err(value_error("inputs must not be empty"));
    }
    let n = in1.len() + in2.len() - 1;
    let size = crate::fft::next_fast_len(n.max(1), true);
    let fa = fft::rfft(
        &NdArray::from_values(in1.to_vec()),
        Some(size),
        -1,
        Norm::Backward,
    )?;
    let fb = fft::rfft(
        &NdArray::from_values(in2.to_vec()),
        Some(size),
        -1,
        Norm::Backward,
    )?;
    let prod: Vec<Complex<f64>> = fa
        .to_vec()
        .iter()
        .zip(fb.to_vec().iter())
        .map(|(p, q)| Complex {
            re: p.re * q.re - p.im * q.im,
            im: p.re * q.im + p.im * q.re,
        })
        .collect();
    let back = fft::irfft(&NdArray::from_values(prod), Some(size), -1, Norm::Backward)?;
    let mut full = back.to_vec();
    full.truncate(n);
    Ok(crop(full, in1.len(), in2.len(), mode))
}

/// `scipy.signal.convolve(in1, in2, mode)` choosing between the direct and the FFT method as SciPy does for one-dimensional input.
///
/// # Errors
/// `ValueError` for an empty input.
pub fn convolve(in1: &[f64], in2: &[f64], mode: Mode) -> Result<Vec<f64>> {
    if in1.is_empty() || in2.is_empty() {
        return Err(value_error("inputs must not be empty"));
    }
    let (n1, n2) = (in1.len(), in2.len());
    // the rule of `choose_conv_method`: the FFT wins for large products of lengths
    let direct_ops = (n1 * n2) as f64;
    let fft_ops = 3.0 * ((n1 + n2) as f64) * ((n1 + n2) as f64).log2();
    if direct_ops > 100.0 * fft_ops.max(1.0) / 10.0 && n1.min(n2) > 64 {
        return fftconvolve(in1, in2, mode);
    }
    Ok(crop(convolve_direct(in1, in2), n1, n2, mode))
}

/// `scipy.signal.correlate(in1, in2, mode)`.
///
/// # Errors
/// `ValueError` for an empty input.
pub fn correlate(in1: &[f64], in2: &[f64], mode: Mode) -> Result<Vec<f64>> {
    if in1.is_empty() || in2.is_empty() {
        return Err(value_error("inputs must not be empty"));
    }
    if mode == Mode::Valid && in2.len() > in1.len() {
        // swap, and reverse the output as SciPy does
        let mut r = correlate(in2, in1, mode)?;
        r.reverse();
        return Ok(r);
    }
    let rev: Vec<f64> = in2.iter().rev().copied().collect();
    let full = convolve_direct(in1, &rev);
    Ok(crop(full, in1.len(), in2.len(), mode))
}

/// `scipy.signal.deconvolve(signal, divisor)`: the quotient and remainder of the polynomial division by filtering.
///
/// # Errors
/// `ValueError` for a zero leading coefficient of the divisor.
pub fn deconvolve(signal: &[f64], divisor: &[f64]) -> Result<(Vec<f64>, Vec<f64>)> {
    let (n, d) = (signal.len(), divisor.len());
    if divisor.is_empty() || divisor[0] == 0.0 {
        return Err(value_error(
            "BUG: the first divisor coefficient may not be zero",
        ));
    }
    if n < d {
        return Ok((vec![0.0], signal.to_vec()));
    }
    let mut imp = vec![0.0; n - d + 1];
    imp[0] = 1.0;
    let quot = lfilter(signal, divisor, &imp, None)?.y;
    let conv = convolve_direct(divisor, &quot);
    let rem: Vec<f64> = signal.iter().zip(&conv).map(|(s, c)| s - c).collect();
    Ok((quot, rem))
}

/// `scipy.signal.freqz(b, a, worN)`: the frequency response at `worN` frequencies in `[0, pi)`. Returns `(w, h)`.
///
/// # Errors
/// `ValueError` for `worN` of zero.
pub fn freqz(
    b: &[f64],
    a: &[f64],
    worn: usize,
    whole: bool,
) -> Result<(Vec<f64>, Vec<Complex<f64>>)> {
    if worn == 0 {
        return Err(value_error("worN must be positive"));
    }
    let lastpoint = if whole { 2.0 * PI } else { PI };
    let w: Vec<f64> = (0..worn)
        .map(|i| lastpoint * i as f64 / worn as f64)
        .collect();
    let h = w
        .iter()
        .map(|&wi| {
            let eval = |c: &[f64]| -> Complex<f64> {
                // polynomial in z^-1 evaluated at e^{-i w}
                let (mut re, mut im) = (0.0, 0.0);
                for (k, ck) in c.iter().enumerate() {
                    re += ck * (wi * k as f64).cos();
                    im -= ck * (wi * k as f64).sin();
                }
                Complex { re, im }
            };
            let (num, den) = (eval(b), eval(a));
            let d = den.re * den.re + den.im * den.im;
            Complex {
                re: (num.re * den.re + num.im * den.im) / d,
                im: (num.im * den.re - num.re * den.im) / d,
            }
        })
        .collect();
    Ok((w, h))
}
