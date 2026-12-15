//! Filter-design helpers: `kaiser_beta`, `kaiser_atten`, `kaiserord`, `firwin2`, the analog frequency response `freqs`, and the
//! single-input single-output conversions `tf2ss` and `ss2tf`.

#![allow(clippy::needless_range_loop)]

use std::f64::consts::PI;

use num_core::Complex;
use num_rs::fft::{self, Norm};
use num_rs::ndarray::NdArray;

use super::windows::{Window, get_window};
use crate::{ErrorKind, NumError, Result};

fn value_error(message: impl Into<String>) -> NumError {
    NumError::new(ErrorKind::Value, message)
}

/// `scipy.signal.kaiser_beta(a)`: the Kaiser window parameter for an attenuation of `a` dB.
#[must_use]
pub fn kaiser_beta(a: f64) -> f64 {
    if a > 50.0 {
        0.1102 * (a - 8.7)
    } else if a > 21.0 {
        0.5842 * (a - 21.0).powf(0.4) + 0.07886 * (a - 21.0)
    } else {
        0.0
    }
}

/// `scipy.signal.kaiser_atten(numtaps, width)`: the attenuation in dB of a Kaiser-window FIR filter.
#[must_use]
pub fn kaiser_atten(numtaps: usize, width: f64) -> f64 {
    2.285 * (numtaps as f64 - 1.0) * PI * width + 7.95
}

/// `scipy.signal.kaiserord(ripple, width)`: the number of taps and the Kaiser `beta` for a ripple in dB and a transition width
/// (as a fraction of the Nyquist frequency).
///
/// # Errors
/// `ValueError` for a ripple below 8 dB in magnitude.
pub fn kaiserord(ripple: f64, width: f64) -> Result<(usize, f64)> {
    let a = ripple.abs();
    if a < 8.0 {
        return Err(value_error(
            "Requested maximum ripple attenuation is too small for the Kaiser formula.",
        ));
    }
    let beta = kaiser_beta(a);
    let numtaps = (a - 7.95) / 2.285 / (PI * width) + 1.0;
    Ok((numtaps.ceil() as usize, beta))
}

/// `scipy.signal.freqs(b, a, worN)`: the frequency response of an analog filter at the angular frequencies `w`, as `(re, im)`.
#[must_use]
pub fn freqs(b: &[f64], a: &[f64], w: &[f64]) -> Vec<(f64, f64)> {
    let eval = |p: &[f64], s: Complex<f64>| {
        p.iter().fold(Complex { re: 0.0, im: 0.0 }, |acc, &c| {
            acc * s + Complex { re: c, im: 0.0 }
        })
    };
    w.iter()
        .map(|&x| {
            let s = Complex { re: 0.0, im: x };
            let h = eval(b, s) / eval(a, s);
            (h.re, h.im)
        })
        .collect()
}

/// `scipy.signal.firwin2(numtaps, freq, gain, nfreqs, window)` for a symmetric (type I or II) filter; `freq` runs from 0 to 1
/// (the Nyquist frequency).
///
/// # Errors
/// `ValueError` for bad `freq` or `gain`, or an even `numtaps` with a non-zero gain at the Nyquist frequency.
pub fn firwin2(
    numtaps: usize,
    freq: &[f64],
    gain: &[f64],
    nfreqs: Option<usize>,
    window: Window,
) -> Result<Vec<f64>> {
    if freq.len() != gain.len() {
        return Err(value_error("freq and gain must be of same length."));
    }
    let nfreqs =
        nfreqs.unwrap_or_else(|| 1 + (1usize << numtaps.next_power_of_two().trailing_zeros()));
    if numtaps >= nfreqs {
        return Err(value_error(format!(
            "ntaps must be less than nfreqs, but firwin2 was called with ntaps={numtaps} and nfreqs={nfreqs}"
        )));
    }
    if freq.first() != Some(&0.0) || freq.last() != Some(&1.0) {
        return Err(value_error("freq must start with 0 and end with fs/2."));
    }
    if freq.windows(2).any(|w| w[1] < w[0]) {
        return Err(value_error("freq must be nondecreasing."));
    }
    if numtaps.is_multiple_of(2) && gain.last() != Some(&0.0) {
        return Err(value_error(
            "A Type II filter must have zero gain at the Nyquist frequency.",
        ));
    }
    let mut freq = freq.to_vec();
    let eps = f64::EPSILON * nfreqs as f64;
    for k in 0..freq.len().saturating_sub(1) {
        if freq[k] == freq[k + 1] {
            freq[k] -= eps;
            freq[k + 1] += eps;
        }
    }
    if freq.windows(2).any(|w| w[1] < w[0]) {
        return Err(value_error(
            "freq cannot contain numbers that are too close (within eps * (nfreqs - 1)) to a repeated value",
        ));
    }
    let x: Vec<f64> = (0..nfreqs)
        .map(|i| i as f64 / (nfreqs - 1) as f64)
        .collect();
    let fx: Vec<f64> = x
        .iter()
        .map(|&v| {
            // linear interpolation of gain at freq, held at the ends
            let j = freq.partition_point(|&f| f <= v);
            if j == 0 {
                gain[0]
            } else if j >= freq.len() {
                gain[gain.len() - 1]
            } else {
                let (x0, x1) = (freq[j - 1], freq[j]);
                if x1 == x0 {
                    gain[j]
                } else {
                    gain[j - 1] + (gain[j] - gain[j - 1]) * (v - x0) / (x1 - x0)
                }
            }
        })
        .collect();
    let spectrum: Vec<Complex<f64>> = x
        .iter()
        .zip(&fx)
        .map(|(&xv, &g)| {
            let ph = -(numtaps as f64 - 1.0) / 2.0 * PI * xv;
            Complex {
                re: g * ph.cos(),
                im: g * ph.sin(),
            }
        })
        .collect();
    let full = crate::fft::take(fft::irfft(
        &NdArray::from_values(spectrum),
        None,
        -1,
        Norm::Backward,
    )?);
    let wind = get_window(window, numtaps, false)?;
    Ok(full.iter().zip(&wind).map(|(a, b)| a * b).collect())
}

/// The state-space form of a single-input single-output system.
#[derive(Clone, Debug, PartialEq)]
pub struct StateSpace {
    /// The state matrix, `n x n`.
    pub a: Vec<Vec<f64>>,
    /// The input column, `n`.
    pub b: Vec<f64>,
    /// The output row, `n`.
    pub c: Vec<f64>,
    /// The feed-through.
    pub d: f64,
}

/// `scipy.signal.tf2ss(num, den)` for one input and one output (controller canonical form).
///
/// # Errors
/// `ValueError` for an improper transfer function or a zero leading denominator coefficient.
pub fn tf2ss(num: &[f64], den: &[f64]) -> Result<StateSpace> {
    let den: Vec<f64> = den.iter().copied().skip_while(|v| *v == 0.0).collect();
    let Some(&d0) = den.first() else {
        return Err(value_error(
            "Denominator must have a non-zero leading coefficient",
        ));
    };
    let mut num: Vec<f64> = num.iter().copied().skip_while(|v| *v == 0.0).collect();
    if num.is_empty() {
        num.push(0.0);
    }
    let k = den.len();
    if num.len() > k {
        return Err(value_error(
            "Improper transfer function. `num` is longer than `den`.",
        ));
    }
    let den: Vec<f64> = den.iter().map(|v| v / d0).collect();
    let mut padded = vec![0.0; k - num.len()];
    padded.extend(num.iter().map(|v| v / d0));
    let n = k - 1;
    if n == 0 {
        return Ok(StateSpace {
            a: Vec::new(),
            b: Vec::new(),
            c: Vec::new(),
            d: padded[0],
        });
    }
    let mut a = vec![vec![0.0; n]; n];
    for j in 0..n {
        a[0][j] = -den[j + 1];
    }
    for i in 1..n {
        a[i][i - 1] = 1.0;
    }
    let mut b = vec![0.0; n];
    b[0] = 1.0;
    let c = (0..n)
        .map(|j| padded[j + 1] - padded[0] * den[j + 1])
        .collect();
    Ok(StateSpace {
        a,
        b,
        c,
        d: padded[0],
    })
}

fn char_poly(m: &[Vec<f64>]) -> Result<Vec<f64>> {
    let n = m.len();
    let flat: Vec<f64> = m.iter().flatten().copied().collect();
    let ev = crate::linalg::eigvals(&NdArray::from_vec(flat, &[n, n])?)?.to_vec();
    let mut p = vec![Complex { re: 1.0, im: 0.0 }];
    for r in ev {
        let mut next = vec![Complex { re: 0.0, im: 0.0 }; p.len() + 1];
        for (i, &pi) in p.iter().enumerate() {
            next[i] += pi;
            next[i + 1] -= pi * r;
        }
        p = next;
    }
    Ok(p.iter().map(|z| z.re).collect())
}

/// `scipy.signal.ss2tf(A, B, C, D)` for one input and one output: `(num, den)`, with `num` as long as `den`.
///
/// # Errors
/// `ValueError` for shapes that do not fit.
pub fn ss2tf(s: &StateSpace) -> Result<(Vec<f64>, Vec<f64>)> {
    let n = s.a.len();
    if n == 0 {
        return Ok((vec![s.d], vec![1.0]));
    }
    if s.a.iter().any(|r| r.len() != n) || s.b.len() != n || s.c.len() != n {
        return Err(value_error("A must be square and B, C must match it"));
    }
    let den = char_poly(&s.a)?;
    let abc: Vec<Vec<f64>> = (0..n)
        .map(|i| (0..n).map(|j| s.a[i][j] - s.b[i] * s.c[j]).collect())
        .collect();
    let num: Vec<f64> = char_poly(&abc)?
        .iter()
        .zip(&den)
        .map(|(p, d)| p + (s.d - 1.0) * d)
        .collect();
    Ok((num, den))
}
