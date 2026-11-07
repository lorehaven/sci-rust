//! More of `scipy.signal`: transfer-function band transforms (`lp2lp`, `lp2hp`, `lp2bp`, `lp2bs`, `bilinear`, `normalize`),
//! `iirnotch`/`iirpeak`, frequency responses from zeros and poles (`freqz_zpk`, `freqs_zpk`, `sosfreqz`), two-dimensional
//! filtering (`convolve2d`, `correlate2d`, `medfilt2d`, `order_filter`), `wiener`, extrema (`argrelextrema`), `correlation_lags`,
//! `vectorstrength`, `gauss_spline`, `gausspulse`, `czt_points`, `check_COLA` and `check_NOLA`.

use std::f64::consts::PI;

use num_core::Complex;

use super::filter::{Mode, Sos};
use super::iir::Zpk;
use crate::{ErrorKind, NumError, Result};

fn value_error(message: impl Into<String>) -> NumError {
    NumError::new(ErrorKind::Value, message)
}

fn comb(n: usize, k: usize) -> f64 {
    (0..k).fold(1.0, |acc, i| acc * (n - i) as f64 / (i + 1) as f64)
}

fn trim_leading_zeros(v: &[f64]) -> Vec<f64> {
    let start = v
        .iter()
        .position(|x| *x != 0.0)
        .unwrap_or(v.len().saturating_sub(1));
    v[start..].to_vec()
}

/// `scipy.signal.normalize(b, a)`: the denominator made monic and the leading numerator zeros dropped.
///
/// # Errors
/// `ValueError` for an all-zero denominator.
pub fn normalize(b: &[f64], a: &[f64]) -> Result<(Vec<f64>, Vec<f64>)> {
    if a.iter().all(|v| *v == 0.0) {
        return Err(value_error(
            "Denominator must have at least on nonzero element.",
        ));
    }
    let den = trim_leading_zeros(a);
    let lead = den[0];
    let den: Vec<f64> = den.iter().map(|v| v / lead).collect();
    let mut num: Vec<f64> = b.iter().map(|v| v / lead).collect();
    let mut zeros = num.iter().take_while(|v| v.abs() <= 1e-14).count();
    if zeros == num.len() {
        zeros -= 1;
    }
    num.drain(..zeros);
    Ok((num, den))
}

/// `scipy.signal.lp2lp(b, a, wo)`.
///
/// # Errors
/// As [`normalize`].
pub fn lp2lp(b: &[f64], a: &[f64], wo: f64) -> Result<(Vec<f64>, Vec<f64>)> {
    let (d, n) = (a.len(), b.len());
    let m = d.max(n);
    let pwo: Vec<f64> = (0..m).map(|i| wo.powi((m - 1 - i) as i32)).collect();
    let (s1, s2) = (n.saturating_sub(d), d.saturating_sub(n));
    let nb: Vec<f64> = b
        .iter()
        .enumerate()
        .map(|(i, v)| v * pwo[s1] / pwo[s2 + i])
        .collect();
    let na: Vec<f64> = a
        .iter()
        .enumerate()
        .map(|(i, v)| v * pwo[s1] / pwo[s1 + i])
        .collect();
    normalize(&nb, &na)
}

/// `scipy.signal.lp2hp(b, a, wo)`.
///
/// # Errors
/// As [`normalize`].
pub fn lp2hp(b: &[f64], a: &[f64], wo: f64) -> Result<(Vec<f64>, Vec<f64>)> {
    let (d, n) = (a.len(), b.len());
    let pwo: Vec<f64> = (0..d.max(n))
        .map(|i| if wo == 1.0 { 1.0 } else { wo.powi(i as i32) })
        .collect();
    let rev = |v: &[f64]| -> Vec<f64> { v.iter().rev().copied().collect() };
    let (outb, outa) = if d >= n {
        let outa: Vec<f64> = rev(a).iter().zip(&pwo).map(|(x, p)| x * p).collect();
        let mut outb = vec![0.0; d];
        for (i, (x, p)) in rev(b).iter().zip(&pwo).enumerate() {
            outb[i] = x * p;
        }
        (outb, outa)
    } else {
        let outb: Vec<f64> = rev(b).iter().zip(&pwo).map(|(x, p)| x * p).collect();
        let mut outa = vec![0.0; n];
        for (i, (x, p)) in rev(a).iter().zip(&pwo).enumerate() {
            outa[i] = x * p;
        }
        (outb, outa)
    };
    normalize(&outb, &outa)
}

/// `scipy.signal.lp2bp(b, a, wo, bw)`.
///
/// # Errors
/// As [`normalize`].
pub fn lp2bp(b: &[f64], a: &[f64], wo: f64, bw: f64) -> Result<(Vec<f64>, Vec<f64>)> {
    let (dd, nn) = (a.len() - 1, b.len() - 1);
    let ma = nn.max(dd);
    let (np, dp) = (nn + ma, dd + ma);
    let wosq = wo * wo;
    let build = |poly: &[f64], deg: usize, size: usize| -> Vec<f64> {
        let mut out = vec![0.0; size + 1];
        for j in 0..=size {
            let mut val = 0.0;
            for i in 0..=deg {
                for k in 0..=i {
                    if ma + 2 * k == j + i {
                        val += comb(i, k) * poly[deg - i] * wosq.powi((i - k) as i32)
                            / bw.powi(i as i32);
                    }
                }
            }
            out[size - j] = val;
        }
        out
    };
    normalize(&build(b, nn, np), &build(a, dd, dp))
}

/// `scipy.signal.lp2bs(b, a, wo, bw)`.
///
/// # Errors
/// As [`normalize`].
pub fn lp2bs(b: &[f64], a: &[f64], wo: f64, bw: f64) -> Result<(Vec<f64>, Vec<f64>)> {
    let (dd, nn) = (a.len() - 1, b.len() - 1);
    let m = nn.max(dd);
    let size = 2 * m;
    let wosq = wo * wo;
    let build = |poly: &[f64], deg: usize| -> Vec<f64> {
        let mut out = vec![0.0; size + 1];
        for j in 0..=size {
            let mut val = 0.0;
            for i in 0..=deg {
                for k in 0..=(m - i) {
                    if i + 2 * k == j {
                        val += comb(m - i, k)
                            * poly[deg - i]
                            * wosq.powi((m - i - k) as i32)
                            * bw.powi(i as i32);
                    }
                }
            }
            out[size - j] = val;
        }
        out
    };
    normalize(&build(b, nn), &build(a, dd))
}

fn poly_mul(a: &[f64], b: &[f64]) -> Vec<f64> {
    let mut out = vec![0.0; a.len() + b.len() - 1];
    for (i, x) in a.iter().enumerate() {
        for (j, y) in b.iter().enumerate() {
            out[i + j] += x * y;
        }
    }
    out
}

/// `scipy.signal.bilinear(b, a, fs)`.
///
/// # Errors
/// As [`normalize`].
pub fn bilinear(b: &[f64], a: &[f64], fs: f64) -> Result<(Vec<f64>, Vec<f64>)> {
    let (b, a) = (trim_leading_zeros(b), trim_leading_zeros(a));
    let fac = (2.0 * fs).sqrt();
    // low-order-first polynomials in z
    let zp1 = [1.0 / fac, 1.0 / fac];
    let zm1 = [-fac, fac];
    let n = a.len().max(b.len()) - 1;
    let powp = |p: &[f64; 2], e: usize| (0..e).fold(vec![1.0], |acc, _| poly_mul(&acc, p));
    let build = |c: &[f64]| -> Vec<f64> {
        let mut total = vec![0.0; n + 1];
        for (q, coef) in c.iter().rev().enumerate() {
            let term = poly_mul(&powp(&zp1, n - q), &powp(&zm1, q));
            for (t, v) in total.iter_mut().zip(&term) {
                *t += coef * v;
            }
        }
        total.reverse();
        total
    };
    normalize(&build(&b), &build(&a))
}

fn notch_peak(w0: f64, q: f64, fs: f64, notch: bool) -> Result<(Vec<f64>, Vec<f64>)> {
    let w0 = 2.0 * w0 / fs;
    if !(0.0..=1.0).contains(&w0) {
        return Err(value_error("w0 should be such that 0 < w0 < 1"));
    }
    let bw = w0 / q * PI;
    let w0 = w0 * PI;
    let beta = (bw / 2.0).tan();
    let gain = 1.0 / (1.0 + beta);
    let b = if notch {
        vec![gain, gain * -2.0 * w0.cos(), gain]
    } else {
        vec![1.0 - gain, 0.0, -(1.0 - gain)]
    };
    Ok((b, vec![1.0, -2.0 * gain * w0.cos(), 2.0 * gain - 1.0]))
}

/// `scipy.signal.iirnotch(w0, Q, fs)`.
///
/// # Errors
/// `ValueError` for `w0` outside the Nyquist range.
pub fn iirnotch(w0: f64, q: f64, fs: f64) -> Result<(Vec<f64>, Vec<f64>)> {
    notch_peak(w0, q, fs, true)
}

/// `scipy.signal.iirpeak(w0, Q, fs)`.
///
/// # Errors
/// As [`iirnotch`].
pub fn iirpeak(w0: f64, q: f64, fs: f64) -> Result<(Vec<f64>, Vec<f64>)> {
    notch_peak(w0, q, fs, false)
}

/// `scipy.signal.freqz_zpk(z, p, k, worN, whole)`: `worN` points of `[0, pi)` (or `[0, 2 pi)`).
///
/// # Errors
/// `ValueError` for `worN` of zero.
pub fn freqz_zpk(f: &Zpk, worn: usize, whole: bool) -> Result<(Vec<f64>, Vec<Complex<f64>>)> {
    if worn == 0 {
        return Err(value_error("worN must be positive"));
    }
    let last = if whole { 2.0 * PI } else { PI };
    let w: Vec<f64> = (0..worn).map(|i| last * i as f64 / worn as f64).collect();
    let h = w
        .iter()
        .map(|&wi| {
            let ejw = Complex {
                re: wi.cos(),
                im: wi.sin(),
            };
            let num =
                f.z.iter()
                    .fold(Complex { re: f.k, im: 0.0 }, |acc, z| acc * (ejw - *z));
            let den =
                f.p.iter()
                    .fold(Complex { re: 1.0, im: 0.0 }, |acc, p| acc * (ejw - *p));
            num / den
        })
        .collect();
    Ok((w, h))
}

/// `scipy.signal.freqs_zpk(z, p, k, worN)` at the given angular frequencies.
#[must_use]
pub fn freqs_zpk(f: &Zpk, w: &[f64]) -> Vec<Complex<f64>> {
    w.iter()
        .map(|&wi| {
            let s = Complex { re: 0.0, im: wi };
            let num =
                f.z.iter()
                    .fold(Complex { re: f.k, im: 0.0 }, |acc, z| acc * (s - *z));
            let den =
                f.p.iter()
                    .fold(Complex { re: 1.0, im: 0.0 }, |acc, p| acc * (s - *p));
            num / den
        })
        .collect()
}

/// `scipy.signal.sosfreqz(sos, worN, whole)`.
///
/// # Errors
/// `ValueError` for `worN` of zero.
pub fn sosfreqz(sos: &[Sos], worn: usize, whole: bool) -> Result<(Vec<f64>, Vec<Complex<f64>>)> {
    let mut acc: Option<(Vec<f64>, Vec<Complex<f64>>)> = None;
    for s in sos {
        let (w, h) = super::filter::freqz(&s[..3], &s[3..], worn, whole)?;
        acc = Some(match acc {
            None => (w, h),
            Some((w0, h0)) => (w0, h0.iter().zip(&h).map(|(x, y)| *x * *y).collect()),
        });
    }
    acc.ok_or_else(|| value_error("sos must have at least one section"))
}

/// The boundary of [`convolve2d`] and [`correlate2d`].
#[derive(Clone, Copy, Debug, PartialEq, Default)]
pub enum Boundary {
    /// Pad with a constant (the default, with the `fillvalue`).
    #[default]
    Fill,
    /// Circular.
    Wrap,
    /// Symmetric (mirror including the edge).
    Symm,
}

type Image = Vec<Vec<f64>>;

fn dims(a: &Image) -> (usize, usize) {
    (a.len(), a.first().map_or(0, Vec::len))
}

fn sample(x: &Image, i: isize, j: isize, boundary: Boundary, fill: f64) -> f64 {
    let (r, c) = dims(x);
    let (ri, ci) = (r as isize, c as isize);
    match boundary {
        Boundary::Fill => {
            if i < 0 || j < 0 || i >= ri || j >= ci {
                fill
            } else {
                x[i as usize][j as usize]
            }
        }
        Boundary::Wrap => x[i.rem_euclid(ri) as usize][j.rem_euclid(ci) as usize],
        Boundary::Symm => {
            let m = |k: isize, n: isize| -> usize {
                let p = k.rem_euclid(2 * n);
                (if p >= n { 2 * n - 1 - p } else { p }) as usize
            };
            x[m(i, ri)][m(j, ci)]
        }
    }
}

fn conv2(
    x: &Image,
    k: &Image,
    mode: Mode,
    boundary: Boundary,
    fill: f64,
    corr: bool,
) -> Result<Image> {
    let ((r1, c1), (r2, c2)) = (dims(x), dims(k));
    if r1 == 0 || c1 == 0 || r2 == 0 || c2 == 0 {
        return Err(value_error("inputs must not be empty"));
    }
    let (fr, fc) = (r1 + r2 - 1, c1 + c2 - 1);
    let (r0, c0, nr, nc) = match mode {
        Mode::Full => (0, 0, fr, fc),
        // a correlation centres on the other side of an even kernel
        Mode::Same if corr => (r2 / 2, c2 / 2, r1, c1),
        Mode::Same => ((r2 - 1) / 2, (c2 - 1) / 2, r1, c1),
        Mode::Valid => {
            if r2 > r1 || c2 > c1 {
                return Err(value_error(
                    "For 'valid' mode, one must be at least as large as the other in every dimension",
                ));
            }
            (r2 - 1, c2 - 1, r1 - r2 + 1, c1 - c2 + 1)
        }
    };
    let mut out = vec![vec![0.0; nc]; nr];
    for (i, row) in out.iter_mut().enumerate() {
        for (j, cell) in row.iter_mut().enumerate() {
            let (oi, oj) = ((i + r0) as isize, (j + c0) as isize);
            let mut s = 0.0;
            for (p, kr) in k.iter().enumerate() {
                for (q, kv) in kr.iter().enumerate() {
                    s += kv * sample(x, oi - p as isize, oj - q as isize, boundary, fill);
                }
            }
            *cell = s;
        }
    }
    Ok(out)
}

/// `scipy.signal.convolve2d(in1, in2, mode, boundary, fillvalue)`.
///
/// # Errors
/// `ValueError` for empty inputs or `valid` mode with neither input at least as large as the other.
pub fn convolve2d(
    in1: &Image,
    in2: &Image,
    mode: Mode,
    boundary: Boundary,
    fillvalue: f64,
) -> Result<Image> {
    let ((r1, c1), (r2, c2)) = (dims(in1), dims(in2));
    if mode == Mode::Valid && (r2 > r1 || c2 > c1) && r1 <= r2 && c1 <= c2 {
        return conv2(in2, in1, mode, boundary, fillvalue, false);
    }
    conv2(in1, in2, mode, boundary, fillvalue, false)
}

/// `scipy.signal.correlate2d(in1, in2, mode, boundary, fillvalue)`.
///
/// # Errors
/// As [`convolve2d`].
pub fn correlate2d(
    in1: &Image,
    in2: &Image,
    mode: Mode,
    boundary: Boundary,
    fillvalue: f64,
) -> Result<Image> {
    let flipped: Image = in2
        .iter()
        .rev()
        .map(|r| r.iter().rev().copied().collect())
        .collect();
    conv2(in1, &flipped, mode, boundary, fillvalue, true)
}

fn window_values(
    a: &Image,
    i: usize,
    j: usize,
    kr: usize,
    kc: usize,
    domain: Option<&Vec<Vec<bool>>>,
) -> Vec<f64> {
    let (r, c) = dims(a);
    let mut v = Vec::new();
    for p in 0..kr {
        for q in 0..kc {
            if domain.is_some_and(|d| !d[p][q]) {
                continue;
            }
            let (ii, jj) = (
                (i + p) as isize - (kr / 2) as isize,
                (j + q) as isize - (kc / 2) as isize,
            );
            v.push(
                if ii < 0 || jj < 0 || ii >= r as isize || jj >= c as isize {
                    0.0
                } else {
                    a[ii as usize][jj as usize]
                },
            );
        }
    }
    v
}

/// `scipy.signal.medfilt2d(input, kernel_size)`: the median filter with zero padding.
///
/// # Errors
/// `ValueError` for an even kernel size.
pub fn medfilt2d(input: &Image, kernel_size: (usize, usize)) -> Result<Image> {
    if kernel_size.0.is_multiple_of(2) || kernel_size.1.is_multiple_of(2) {
        return Err(value_error("Each element of kernel_size should be odd."));
    }
    let (r, c) = dims(input);
    if r == 0 || c == 0 {
        return Ok(input.clone());
    }
    // the median of the window with zeros beyond the edges: the rank filter of `ndimage` with the constant mode
    let flat: Vec<f64> = input.iter().flatten().copied().collect();
    let img = num_rs::ndarray::NdArray::from_vec(flat, &[r, c])?;
    let mid = (kernel_size.0 * kernel_size.1 / 2) as isize;
    let out = crate::ndimage::rank_filter(
        &img,
        mid,
        &[kernel_size.0, kernel_size.1],
        crate::ndimage::BoundaryMode::Constant,
        0.0,
    )?
    .to_vec();
    Ok(out.chunks(c).map(<[f64]>::to_vec).collect())
}

/// `scipy.signal.order_filter(a, domain, rank)` for a 2-D array: the `rank`-th smallest value under the footprint (zero padded).
///
/// # Errors
/// `ValueError` for an even footprint size or a `rank` beyond the footprint.
pub fn order_filter(a: &Image, domain: &[Vec<bool>], rank: usize) -> Result<Image> {
    let (kr, kc) = dims(
        &domain
            .iter()
            .map(|r| r.iter().map(|_| 0.0).collect())
            .collect(),
    );
    if kr.is_multiple_of(2) || kc.is_multiple_of(2) {
        return Err(value_error(
            "Each dimension of domain argument should have an odd number of elements.",
        ));
    }
    let count = domain.iter().flatten().filter(|b| **b).count();
    if rank >= count {
        return Err(value_error(
            "rank must be less than the number of elements of the footprint",
        ));
    }
    let dom = domain.to_vec();
    let (r, c) = dims(a);
    Ok((0..r)
        .map(|i| {
            (0..c)
                .map(|j| {
                    let mut v = window_values(a, i, j, kr, kc, Some(&dom));
                    v.sort_by(f64::total_cmp);
                    v[rank]
                })
                .collect()
        })
        .collect())
}

/// `scipy.signal.wiener(im, mysize, noise)` for a 1-D signal: the adaptive Wiener filter.
///
/// # Errors
/// `ValueError` for an even window.
pub fn wiener(im: &[f64], mysize: usize, noise: Option<f64>) -> Result<Vec<f64>> {
    if mysize.is_multiple_of(2) {
        return Err(value_error("mysize should be odd"));
    }
    let n = im.len();
    let half = mysize / 2;
    // the mean over the window of the values `vals` (zero beyond the edges); four windows at a time, each summed in the order of the
    // window, starting from -0.0 as the sum of an iterator does
    let local = |vals: &[f64]| -> Vec<f64> {
        let mut padded = vec![0.0; half];
        padded.extend_from_slice(vals);
        padded.resize(n + 2 * half, 0.0);
        let size = mysize as f64;
        let mut out = vec![0.0; n];
        let mut i = 0;
        while i + 4 <= n {
            let w = &padded[i..i + mysize + 3];
            let mut acc = [-0.0_f64; 4];
            for p in 0..mysize {
                acc[0] += w[p];
                acc[1] += w[p + 1];
                acc[2] += w[p + 2];
                acc[3] += w[p + 3];
            }
            for (o, a) in out[i..i + 4].iter_mut().zip(acc) {
                *o = a / size;
            }
            i += 4;
        }
        while i < n {
            let mut acc = -0.0_f64;
            for v in &padded[i..i + mysize] {
                acc += v;
            }
            out[i] = acc / size;
            i += 1;
        }
        out
    };
    let lmean = local(im);
    let squares: Vec<f64> = im.iter().map(|v| v * v).collect();
    let lvar: Vec<f64> = local(&squares)
        .iter()
        .zip(&lmean)
        .map(|(s, m)| s - m * m)
        .collect();
    let noise = noise.unwrap_or_else(|| lvar.iter().sum::<f64>() / n as f64);
    Ok((0..n)
        .map(|i| {
            if lvar[i] < noise {
                lmean[i]
            } else {
                (im[i] - lmean[i]) * (1.0 - noise / lvar[i]) + lmean[i]
            }
        })
        .collect())
}

/// `scipy.signal.argrelextrema(data, comparator, order, mode)` for 1-D data; `wrap` selects the wrap mode (else clip).
///
/// # Errors
/// `ValueError` for an `order` below one.
pub fn argrelextrema(
    data: &[f64],
    comparator: impl Fn(f64, f64) -> bool,
    order: usize,
    wrap: bool,
) -> Result<Vec<usize>> {
    if order < 1 {
        return Err(value_error("Order must be an int >= 1"));
    }
    let n = data.len() as isize;
    let at = |i: isize| -> f64 {
        data[(if wrap {
            i.rem_euclid(n)
        } else {
            i.clamp(0, n - 1)
        }) as usize]
    };
    Ok((0..n)
        .filter(|&i| {
            (1..=order as isize).all(|s| {
                comparator(data[i as usize], at(i + s)) && comparator(data[i as usize], at(i - s))
            })
        })
        .map(|i| i as usize)
        .collect())
}

/// `scipy.signal.argrelmax(data, order, mode)`.
///
/// # Errors
/// As [`argrelextrema`].
pub fn argrelmax(data: &[f64], order: usize, wrap: bool) -> Result<Vec<usize>> {
    argrelextrema(data, |a, b| a > b, order, wrap)
}

/// `scipy.signal.argrelmin(data, order, mode)`.
///
/// # Errors
/// As [`argrelextrema`].
pub fn argrelmin(data: &[f64], order: usize, wrap: bool) -> Result<Vec<usize>> {
    argrelextrema(data, |a, b| a < b, order, wrap)
}

/// `scipy.signal.correlation_lags(in1_len, in2_len, mode)`.
#[must_use]
pub fn correlation_lags(in1_len: usize, in2_len: usize, mode: Mode) -> Vec<isize> {
    let (n1, n2) = (in1_len as isize, in2_len as isize);
    let full: Vec<isize> = (-n2 + 1..n1).collect();
    match mode {
        Mode::Full => full,
        Mode::Same => {
            let mid = full.len() / 2;
            let bound = in1_len / 2;
            if in1_len.is_multiple_of(2) {
                full[mid - bound..mid + bound].to_vec()
            } else {
                full[mid - bound..=mid + bound].to_vec()
            }
        }
        Mode::Valid => {
            let bound = n1 - n2;
            if bound >= 0 {
                (0..=bound).collect()
            } else {
                (bound..=0).collect()
            }
        }
    }
}

/// `scipy.signal.vectorstrength(events, period)` for one period: the strength and the phase (radians) of the synchronisation.
///
/// # Errors
/// `ValueError` for no events or a non-positive period.
pub fn vectorstrength(events: &[f64], period: f64) -> Result<(f64, f64)> {
    if events.is_empty() || period <= 0.0 {
        return Err(value_error("events must be non-empty and period positive"));
    }
    let n = events.len() as f64;
    let (re, im) = events.iter().fold((0.0, 0.0), |(re, im), e| {
        let a = 2.0 * PI * e / period;
        (re + a.cos(), im + a.sin())
    });
    let (re, im) = (re / n, im / n);
    Ok((re.hypot(im), im.atan2(re)))
}

/// `scipy.signal.gauss_spline(x, n)`: the Gaussian approximation of the B-spline of order `n`.
#[must_use]
pub fn gauss_spline(x: &[f64], n: f64) -> Vec<f64> {
    let signsq = (n + 1.0) / 12.0;
    x.iter()
        .map(|v| 1.0 / (2.0 * PI * signsq).sqrt() * (-v * v / (2.0 * signsq)).exp())
        .collect()
}

/// `scipy.signal.gausspulse(t, fc, bw, bwr)` with `retquad` and `retenv`: the in-phase part, the quadrature part and the envelope.
///
/// # Errors
/// `ValueError` for a non-positive `fc` or `bw`, or `bwr` of 0 or above.
pub fn gausspulse(t: &[f64], fc: f64, bw: f64, bwr: f64) -> Result<(Vec<f64>, Vec<f64>, Vec<f64>)> {
    if fc < 0.0 {
        return Err(value_error(
            "Center frequency (fc=".to_string() + &fc.to_string() + ") must be >=0.",
        ));
    }
    if bw <= 0.0 {
        return Err(value_error("Fractional bandwidth (bw) must be > 0."));
    }
    if bwr >= 0.0 {
        return Err(value_error(
            "Reference level for bandwidth (bwr) must be < 0 dB",
        ));
    }
    let r = 10f64.powf(bwr / 20.0);
    let a = -(PI * fc * bw).powi(2) / (4.0 * r.ln());
    let env: Vec<f64> = t.iter().map(|x| (-a * x * x).exp()).collect();
    let i = t
        .iter()
        .zip(&env)
        .map(|(x, e)| e * (2.0 * PI * fc * x).cos())
        .collect();
    let q = t
        .iter()
        .zip(&env)
        .map(|(x, e)| e * (2.0 * PI * fc * x).sin())
        .collect();
    Ok((i, q, env))
}

/// `scipy.signal.czt_points(m, w, a)`: the points `a * w^-k` on which the chirp z-transform is evaluated; `w` defaults to
/// `exp(-2 pi i / m)`.
#[must_use]
pub fn czt_points(m: usize, w: Option<Complex<f64>>, a: Complex<f64>) -> Vec<Complex<f64>> {
    let w = w.unwrap_or_else(|| {
        let t = -2.0 * PI / m as f64;
        Complex {
            re: t.cos(),
            im: t.sin(),
        }
    });
    let (r, th) = (w.re.hypot(w.im), w.im.atan2(w.re));
    (0..m)
        .map(|k| {
            let k = k as f64;
            let wk = Complex {
                re: (-k * th).cos() * r.powf(-k),
                im: (-k * th).sin() * r.powf(-k),
            };
            a * wk
        })
        .collect()
}

fn overlap_bins(win: &[f64], nperseg: usize, noverlap: usize, square: bool) -> Result<Vec<f64>> {
    if nperseg < 1 {
        return Err(value_error("nperseg must be a positive integer"));
    }
    if noverlap >= nperseg {
        return Err(value_error("noverlap must be less than nperseg."));
    }
    if win.len() != nperseg {
        return Err(value_error("window must have length of nperseg"));
    }
    let step = nperseg - noverlap;
    let f = |v: f64| if square { v * v } else { v };
    let mut bins = vec![0.0; step];
    for ii in 0..nperseg / step {
        for (b, v) in bins.iter_mut().zip(&win[ii * step..(ii + 1) * step]) {
            *b += f(*v);
        }
    }
    let rem = nperseg % step;
    if rem != 0 {
        for (b, v) in bins[..rem].iter_mut().zip(&win[nperseg - rem..]) {
            *b += f(*v);
        }
    }
    Ok(bins)
}

/// `scipy.signal.check_COLA(window, nperseg, noverlap, tol)` for a window given as samples.
///
/// # Errors
/// `ValueError` for bad `nperseg`/`noverlap` or a window of the wrong length.
pub fn check_cola(window: &[f64], nperseg: usize, noverlap: usize, tol: f64) -> Result<bool> {
    let bins = overlap_bins(window, nperseg, noverlap, false)?;
    let mut sorted = bins.clone();
    sorted.sort_by(f64::total_cmp);
    let n = sorted.len();
    let median = if n % 2 == 1 {
        sorted[n / 2]
    } else {
        0.5 * (sorted[n / 2 - 1] + sorted[n / 2])
    };
    Ok(bins.iter().map(|b| (b - median).abs()).fold(0.0, f64::max) < tol)
}

/// `scipy.signal.check_NOLA(window, nperseg, noverlap, tol)` for a window given as samples.
///
/// # Errors
/// As [`check_cola`].
pub fn check_nola(window: &[f64], nperseg: usize, noverlap: usize, tol: f64) -> Result<bool> {
    let bins = overlap_bins(window, nperseg, noverlap, true)?;
    Ok(bins.iter().copied().fold(f64::INFINITY, f64::min) > tol)
}
