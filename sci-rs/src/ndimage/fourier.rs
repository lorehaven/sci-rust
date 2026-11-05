//! The Fourier-domain filters of `scipy.ndimage`: `fourier_gaussian`, `fourier_uniform`, `fourier_shift` and `fourier_ellipsoid`.
//! Each multiplies a spectrum (the result of `fft`, or of `rfft` along `axis` when `n >= 0`) by the transform of a kernel.

use std::f64::consts::PI;

use num_core::Complex;
use num_rs::ndarray::NdArray;

use crate::special as sp;
use crate::{ErrorKind, NumError, Result};

type C = Complex<f64>;

fn value_error(message: impl Into<String>) -> NumError {
    NumError::new(ErrorKind::Value, message)
}

/// The per-axis parameter: one value for all axes, or one per axis.
fn per_axis(values: &[f64], ndim: usize, what: &str) -> Result<Vec<f64>> {
    match values.len() {
        1 => Ok(vec![values[0]; ndim]),
        n if n == ndim => Ok(values.to_vec()),
        _ => Err(value_error(format!(
            "{what} must be a scalar or have one value per axis"
        ))),
    }
}

/// Visits every element of the spectrum with its frequency (cycles per sample) along each axis.
fn apply(
    input: &NdArray<C>,
    n: isize,
    axis: isize,
    kernel: impl Fn(&[f64]) -> C,
) -> Result<NdArray<C>> {
    let shape = input.shape().to_vec();
    let ndim = shape.len() as isize;
    if ndim == 0 {
        return Err(value_error("input must have at least one dimension"));
    }
    let ax = if axis < 0 { axis + ndim } else { axis };
    if ax < 0 || ax >= ndim {
        return Err(value_error("axis out of range"));
    }
    let ax = ax as usize;
    let data = input.to_vec();
    let mut index = vec![0usize; shape.len()];
    let mut out = Vec::with_capacity(data.len());
    let mut freqs = vec![0.0; shape.len()];
    for z in &data {
        for (a, &i) in index.iter().enumerate() {
            let len = shape[a];
            freqs[a] = if a == ax && n >= 0 {
                i as f64 / n as f64
            } else {
                let k = if i < len.div_ceil(2) {
                    i as f64
                } else {
                    i as f64 - len as f64
                };
                k / len as f64
            };
        }
        let f = kernel(&freqs);
        out.push(C {
            re: z.re * f.re - z.im * f.im,
            im: z.re * f.im + z.im * f.re,
        });
        for a in (0..shape.len()).rev() {
            index[a] += 1;
            if index[a] < shape[a] {
                break;
            }
            index[a] = 0;
        }
    }
    NdArray::from_vec(out, &shape)
}

/// `scipy.ndimage.fourier_gaussian(input, sigma, n, axis)`: the spectrum times that of a Gaussian of standard deviation `sigma`.
///
/// # Errors
/// `ValueError` for a bad `sigma` length or `axis`.
pub fn fourier_gaussian(
    input: &NdArray<C>,
    sigma: &[f64],
    n: isize,
    axis: isize,
) -> Result<NdArray<C>> {
    let s = per_axis(sigma, input.shape().len(), "sigma")?;
    apply(input, n, axis, |f| {
        let e: f64 = f
            .iter()
            .zip(&s)
            .map(|(f, s)| (2.0 * PI * s * f).powi(2))
            .sum();
        C {
            re: (-0.5 * e).exp(),
            im: 0.0,
        }
    })
}

fn sinc(x: f64) -> f64 {
    if x == 0.0 {
        1.0
    } else {
        (PI * x).sin() / (PI * x)
    }
}

/// `scipy.ndimage.fourier_uniform(input, size, n, axis)`: the spectrum times that of a box of the given `size`.
///
/// # Errors
/// `ValueError` for a bad `size` length or `axis`.
pub fn fourier_uniform(
    input: &NdArray<C>,
    size: &[f64],
    n: isize,
    axis: isize,
) -> Result<NdArray<C>> {
    let s = per_axis(size, input.shape().len(), "size")?;
    apply(input, n, axis, |f| C {
        re: f.iter().zip(&s).map(|(f, s)| sinc(f * s)).product(),
        im: 0.0,
    })
}

/// `scipy.ndimage.fourier_shift(input, shift, n, axis)`: the spectrum of the input translated by `shift` samples.
///
/// # Errors
/// `ValueError` for a bad `shift` length or `axis`.
pub fn fourier_shift(
    input: &NdArray<C>,
    shift: &[f64],
    n: isize,
    axis: isize,
) -> Result<NdArray<C>> {
    let s = per_axis(shift, input.shape().len(), "shift")?;
    apply(input, n, axis, |f| {
        let phase: f64 = f.iter().zip(&s).map(|(f, s)| -2.0 * PI * f * s).sum();
        C {
            re: phase.cos(),
            im: phase.sin(),
        }
    })
}

/// `scipy.ndimage.fourier_ellipsoid(input, size, n, axis)`: the spectrum times that of a filled ellipsoid (one to three axes).
///
/// # Errors
/// `ValueError` for a bad `size` length or `axis`, or an input with more than three dimensions.
pub fn fourier_ellipsoid(
    input: &NdArray<C>,
    size: &[f64],
    n: isize,
    axis: isize,
) -> Result<NdArray<C>> {
    let ndim = input.shape().len();
    if !(1..=3).contains(&ndim) {
        return Err(value_error("Only 1, 2 and 3 dimensions are supported"));
    }
    let s = per_axis(size, ndim, "size")?;
    apply(input, n, axis, |f| {
        let r: f64 = f
            .iter()
            .zip(&s)
            .map(|(f, s)| (f * s).powi(2))
            .sum::<f64>()
            .sqrt();
        let x = PI * r;
        let v = if x == 0.0 {
            1.0
        } else {
            match ndim {
                1 => x.sin() / x,
                2 => 2.0 * sp::j1(x) / x,
                _ => 3.0 * (x.sin() - x * x.cos()) / x.powi(3),
            }
        };
        C { re: v, im: 0.0 }
    })
}
