//! The discrete cosine and sine transforms of types 1 to 4, through complex transforms of length `O(n)`.

use std::f64::consts::PI;

use num_core::Complex;
use num_rs::fft::{self, Norm};
use num_rs::ndarray::NdArray;

use crate::{NumError, Result};

type C = Complex<f64>;

fn c(re: f64, im: f64) -> C {
    Complex { re, im }
}

fn cis(angle: f64) -> C {
    c(angle.cos(), angle.sin())
}

/// A complex transform of one lane.
fn cfft(v: Vec<C>, inverse: bool) -> Result<Vec<C>> {
    let n = v.len();
    let a = NdArray::from_values(v);
    let out = if inverse {
        // unnormalised inverse
        fft::ifft(&a, None, 0, Norm::Forward)?
    } else {
        fft::fft(&a, None, 0, Norm::Backward)?
    };
    debug_assert_eq!(out.size(), n);
    Ok(out.to_vec())
}

/// The kind of transform: cosine or sine.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Kind {
    Cos,
    Sin,
}

/// The plain transform of one lane (the definition's scaling, with the factor 2): `y_k = 2 sum ...`.
fn raw(kind: Kind, ty: usize, x: &[f64]) -> Result<Vec<f64>> {
    let n = x.len();
    match (kind, ty) {
        (Kind::Cos, 1) => {
            if n < 2 {
                return Err(NumError::new(
                    crate::ErrorKind::Runtime,
                    "invalid number of data points (1) specified",
                ));
            }
            let mut v: Vec<C> = x.iter().map(|&r| c(r, 0.0)).collect();
            v.extend(x[1..n - 1].iter().rev().map(|&r| c(r, 0.0)));
            Ok(cfft(v, false)?.iter().take(n).map(|z| z.re).collect())
        }
        (Kind::Cos, 2) => {
            // Makhoul's algorithm: a real transform of length n of the even-odd reordered input
            let mut v = vec![0.0; n];
            for i in 0..n.div_ceil(2) {
                v[i] = x[2 * i];
            }
            for i in 0..n / 2 {
                v[n - 1 - i] = x[2 * i + 1];
            }
            let half = fft::rfft(&NdArray::from_values(v), None, -1, Norm::Backward)?.to_vec();
            Ok((0..n)
                .map(|k| {
                    let z = if k < half.len() {
                        half[k]
                    } else {
                        c(half[n - k].re, -half[n - k].im)
                    };
                    let w = cis(-PI * k as f64 / (2.0 * n as f64));
                    2.0 * (z.re * w.re - z.im * w.im)
                })
                .collect())
        }
        (Kind::Cos, 3) => {
            let mut a = vec![c(0.0, 0.0); 2 * n];
            for (i, &r) in x.iter().enumerate() {
                let f = if i == 0 { 1.0 } else { 2.0 };
                let w = cis(PI * i as f64 / (2.0 * n as f64));
                a[i] = c(f * r * w.re, f * r * w.im);
            }
            let out = cfft(a, true)?;
            Ok(out.iter().take(n).map(|z| z.re).collect())
        }
        (Kind::Cos, 4) => {
            let mut a = vec![c(0.0, 0.0); 2 * n];
            for (i, &r) in x.iter().enumerate() {
                let w = cis(-PI * i as f64 / (2.0 * n as f64));
                a[i] = c(r * w.re, r * w.im);
            }
            let big = cfft(a, false)?;
            Ok((0..n)
                .map(|k| {
                    let w = cis(-PI * (2 * k + 1) as f64 / (4.0 * n as f64));
                    2.0 * (big[k].re * w.re - big[k].im * w.im)
                })
                .collect())
        }
        (Kind::Sin, 1) => {
            let mut v = vec![c(0.0, 0.0)];
            v.extend(x.iter().map(|&r| c(r, 0.0)));
            v.push(c(0.0, 0.0));
            v.extend(x.iter().rev().map(|&r| c(-r, 0.0)));
            let big = cfft(v, false)?;
            Ok((1..=n).map(|k| -big[k].im).collect())
        }
        (Kind::Sin, 2) => {
            let alt: Vec<f64> = x
                .iter()
                .enumerate()
                .map(|(i, &r)| if i % 2 == 0 { r } else { -r })
                .collect();
            let mut y = raw(Kind::Cos, 2, &alt)?;
            y.reverse();
            Ok(y)
        }
        (Kind::Sin, 3) => {
            let rev: Vec<f64> = x.iter().rev().copied().collect();
            let y = raw(Kind::Cos, 3, &rev)?;
            Ok(y.iter()
                .enumerate()
                .map(|(k, &v)| if k % 2 == 0 { v } else { -v })
                .collect())
        }
        (Kind::Sin, 4) => {
            let alt: Vec<f64> = x
                .iter()
                .enumerate()
                .map(|(i, &r)| if i % 2 == 0 { r } else { -r })
                .collect();
            let mut y = raw(Kind::Cos, 4, &alt)?;
            y.reverse();
            Ok(y)
        }
        _ => Err(NumError::new(
            crate::ErrorKind::Value,
            format!("Invalid DCT/DST type {ty}, must be 1, 2, 3 or 4"),
        )),
    }
}

/// The scaling of a lane of `n` points: the "effective" length of the definition's normalisation.
fn eff_len(kind: Kind, ty: usize, n: usize) -> f64 {
    match (kind, ty) {
        (Kind::Cos, 1) => 2.0 * (n as f64 - 1.0),
        (Kind::Sin, 1) => 2.0 * (n as f64 + 1.0),
        _ => 2.0 * n as f64,
    }
}

/// One lane, `inverse` meaning the inverse transform (the transform of the partner type, scaled as `norm` says).
fn lane(kind: Kind, ty: usize, x: &[f64], norm: Norm, inverse: bool) -> Result<Vec<f64>> {
    let n = x.len();
    if n == 0 {
        return Err(NumError::new(
            crate::ErrorKind::Value,
            "Invalid number of data points (0) specified",
        ));
    }
    if !(1..=4).contains(&ty) {
        return Err(NumError::new(
            crate::ErrorKind::Value,
            format!("Invalid DCT/DST type {ty}, must be 1, 2, 3 or 4"),
        ));
    }
    let ty = if inverse { [0, 1, 3, 2, 4][ty] } else { ty };
    let nf = n as f64;
    let mut v = x.to_vec();
    if norm != Norm::Ortho {
        let mut y = raw(kind, ty, &v)?;
        let eff = eff_len(kind, ty, n);
        let f = match (norm, inverse) {
            (Norm::Backward, false) | (Norm::Forward, true) => 1.0,
            _ => 1.0 / eff,
        };
        if f != 1.0 {
            y.iter_mut().for_each(|e| *e *= f);
        }
        return Ok(y);
    }
    let r2 = 2.0_f64.sqrt();
    // orthonormal scaling: before and after the plain transform
    let (mut all, mut first_out, mut last_out) = (1.0 / (2.0 * nf).sqrt(), 1.0, 1.0);
    match (kind, ty) {
        (Kind::Cos, 1) => {
            v[0] *= r2;
            v[n - 1] *= r2;
            all = 1.0 / (2.0 * (nf - 1.0)).sqrt();
            first_out = 1.0 / r2;
            last_out = 1.0 / r2;
        }
        (Kind::Cos, 2) => first_out = 1.0 / r2,
        (Kind::Sin, 2) => last_out = 1.0 / r2,
        (Kind::Cos, 3) => {
            v.iter_mut().for_each(|e| *e *= all);
            v[0] = x[0] / nf.sqrt();
            all = 1.0;
        }
        (Kind::Sin, 3) => {
            v.iter_mut().for_each(|e| *e *= all);
            v[n - 1] = x[n - 1] / nf.sqrt();
            all = 1.0;
        }
        (Kind::Sin, 1) => all = 1.0 / (2.0 * (nf + 1.0)).sqrt(),
        _ => {}
    }
    let mut y = raw(kind, ty, &v)?;
    y.iter_mut().for_each(|e| *e *= all);
    y[0] *= first_out;
    y[n - 1] *= last_out;
    Ok(y)
}

/// Applies a one-lane transform along an axis.
fn along(
    x: &NdArray<f64>,
    axis: isize,
    f: impl Fn(&[f64]) -> Result<Vec<f64>>,
) -> Result<NdArray<f64>> {
    let nd = x.ndim();
    let ax = if axis < 0 { axis + nd as isize } else { axis };
    if ax < 0 || ax >= nd as isize {
        return Err(NumError::new(
            crate::ErrorKind::Axis,
            format!("axis {axis} is out of bounds for array of dimension {nd}"),
        ));
    }
    let moved = x.moveaxis(&[ax], &[-1])?.copy();
    let len = moved.shape()[nd - 1];
    let flat = moved.to_vec();
    let mut out = Vec::with_capacity(flat.len());
    for chunk in flat.chunks(len.max(1)) {
        out.extend(f(chunk)?);
    }
    let shape = moved.shape().to_vec();
    NdArray::from_vec(out, &shape)?
        .moveaxis(&[-1], &[ax])
        .map(|v| v.copy())
}

macro_rules! real_transform {
    ($name:ident, $inv:ident, $kind:expr, $doc:literal, $idoc:literal) => {
        #[doc = $doc]
        ///
        /// # Errors
        /// `ValueError` for an unknown type or an empty lane; `RuntimeError` for a lane of one point in type 1 of the cosine; `AxisError`.
        pub fn $name(x: &NdArray<f64>, ty: usize, axis: isize, norm: Norm) -> Result<NdArray<f64>> {
            along(x, axis, |l| lane($kind, ty, l, norm, false))
        }

        #[doc = $idoc]
        ///
        /// # Errors
        /// As the forward transform.
        pub fn $inv(x: &NdArray<f64>, ty: usize, axis: isize, norm: Norm) -> Result<NdArray<f64>> {
            along(x, axis, |l| lane($kind, ty, l, norm, true))
        }
    };
}

real_transform!(
    dct,
    idct,
    Kind::Cos,
    "`scipy.fft.dct(x, type, axis, norm)`: the discrete cosine transform of type 1 to 4.",
    "`scipy.fft.idct(x, type, axis, norm)`: the inverse discrete cosine transform."
);
real_transform!(
    dst,
    idst,
    Kind::Sin,
    "`scipy.fft.dst(x, type, axis, norm)`: the discrete sine transform of type 1 to 4.",
    "`scipy.fft.idst(x, type, axis, norm)`: the inverse discrete sine transform."
);

fn over_axes(
    x: &NdArray<f64>,
    axes: Option<&[isize]>,
    f: impl Fn(&NdArray<f64>, isize) -> Result<NdArray<f64>>,
) -> Result<NdArray<f64>> {
    let nd = x.ndim() as isize;
    let all: Vec<isize> = (0..nd).collect();
    let mut out = x.clone();
    for &a in axes.unwrap_or(&all) {
        out = f(&out, a)?;
    }
    Ok(out)
}

/// `scipy.fft.dctn(x, type, axes, norm)`: the cosine transform over several axes (all by default).
///
/// # Errors
/// As [`dct`].
pub fn dctn(
    x: &NdArray<f64>,
    ty: usize,
    axes: Option<&[isize]>,
    norm: Norm,
) -> Result<NdArray<f64>> {
    over_axes(x, axes, |a, ax| dct(a, ty, ax, norm))
}

/// `scipy.fft.idctn(x, type, axes, norm)`.
///
/// # Errors
/// As [`dct`].
pub fn idctn(
    x: &NdArray<f64>,
    ty: usize,
    axes: Option<&[isize]>,
    norm: Norm,
) -> Result<NdArray<f64>> {
    over_axes(x, axes, |a, ax| idct(a, ty, ax, norm))
}

/// `scipy.fft.dstn(x, type, axes, norm)`: the sine transform over several axes (all by default).
///
/// # Errors
/// As [`dst`].
pub fn dstn(
    x: &NdArray<f64>,
    ty: usize,
    axes: Option<&[isize]>,
    norm: Norm,
) -> Result<NdArray<f64>> {
    over_axes(x, axes, |a, ax| dst(a, ty, ax, norm))
}

/// `scipy.fft.idstn(x, type, axes, norm)`.
///
/// # Errors
/// As [`dst`].
pub fn idstn(
    x: &NdArray<f64>,
    ty: usize,
    axes: Option<&[isize]>,
    norm: Norm,
) -> Result<NdArray<f64>> {
    over_axes(x, axes, |a, ax| idst(a, ty, ax, norm))
}
