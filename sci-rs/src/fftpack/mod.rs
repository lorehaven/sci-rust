//! `scipy.fftpack`: the legacy interface. Most names are those of [`crate::fft`]; `rfft` and `irfft` use FFTPACK's packed
//! half-complex format, and the pseudo-differential operators (`diff`, `hilbert`, `tilbert`, `cs_diff` and the others, `shift`) act
//! on the Fourier coefficients of a periodic real sequence.

pub mod convolve;

use std::f64::consts::PI;

use num_core::Complex;
use num_rs::fft::{self as nfft, Norm};
use num_rs::ndarray::NdArray;

use crate::Result;

macro_rules! real_transform {
    ($name:ident, $nname:ident, $doc:literal) => {
        #[doc = $doc]
        ///
        /// # Errors
        /// As [`crate::fft`].
        pub fn $name(x: &NdArray<f64>, ty: usize, axis: isize, norm: Norm) -> Result<NdArray<f64>> {
            crate::fft::$name(x, ty, axis, norm)
        }

        #[doc = $doc]
        ///
        /// # Errors
        /// As [`crate::fft`].
        pub fn $nname(
            x: &NdArray<f64>,
            ty: usize,
            axes: Option<&[isize]>,
            norm: Norm,
        ) -> Result<NdArray<f64>> {
            crate::fft::$nname(x, ty, axes, norm)
        }
    };
}

real_transform!(
    dct,
    dctn,
    "`scipy.fftpack.dct` and `dctn`: the discrete cosine transform."
);
real_transform!(
    dst,
    dstn,
    "`scipy.fftpack.dst` and `dstn`: the discrete sine transform."
);
/// The type whose unnormalised transform inverts the given one up to the factor of the length (2 and 3 swap).
fn inverse_type(ty: usize) -> usize {
    match ty {
        2 => 3,
        3 => 2,
        t => t,
    }
}

macro_rules! inverse_transform {
    ($name:ident, $nname:ident, $forward:ident, $forward_n:ident, $doc:literal) => {
        #[doc = $doc]
        ///
        /// Unlike `scipy.fft`, the transform without `norm` is not scaled: it is the forward transform of the inverse type, so that
        /// the inverse of a transform of length `n` gives back `2 n` times the input (`2 (n - 1)` for type 1, `2 (n + 1)` for the sine
        /// transform of type 1). With `Norm::Ortho` it is the orthonormal inverse.
        ///
        /// # Errors
        /// As [`crate::fft`].
        pub fn $name(x: &NdArray<f64>, ty: usize, axis: isize, norm: Norm) -> Result<NdArray<f64>> {
            match norm {
                Norm::Ortho => crate::fft::$name(x, ty, axis, norm),
                _ => crate::fft::$forward(x, inverse_type(ty), axis, norm),
            }
        }

        #[doc = $doc]
        ///
        /// As the one-dimensional transform, not scaled without `norm`.
        ///
        /// # Errors
        /// As [`crate::fft`].
        pub fn $nname(
            x: &NdArray<f64>,
            ty: usize,
            axes: Option<&[isize]>,
            norm: Norm,
        ) -> Result<NdArray<f64>> {
            match norm {
                Norm::Ortho => crate::fft::$nname(x, ty, axes, norm),
                _ => crate::fft::$forward_n(x, inverse_type(ty), axes, norm),
            }
        }
    };
}

inverse_transform!(
    idct,
    idctn,
    dct,
    dctn,
    "`scipy.fftpack.idct` and `idctn`: the inverse discrete cosine transform."
);
inverse_transform!(
    idst,
    idstn,
    dst,
    dstn,
    "`scipy.fftpack.idst` and `idstn`: the inverse discrete sine transform."
);

/// `scipy.fftpack.next_fast_len(target)`: the smallest length not below `target` that real transforms handle quickly.
#[must_use]
pub fn next_fast_len(target: usize) -> usize {
    crate::fft::next_fast_len(target, true)
}
pub use crate::fft::{fft, fft2, fftfreq, fftn, fftshift, ifft, ifft2, ifftn, ifftshift};

/// `scipy.fftpack.rfftfreq(n, d)`: the sample frequencies of the packed output of [`rfft`], `[0, 1, 1, 2, 2, ...] / (d n)`, `n` of them
/// (not those of `numpy.fft.rfftfreq`, which are `n / 2 + 1`, each once).
///
/// # Errors
/// None for a valid shape (kept as `Result` as the other frequency helpers).
pub fn rfftfreq(n: usize, d: f64) -> Result<NdArray<f64>> {
    let scale = n as f64 * d;
    NdArray::from_vec((1..=n).map(|i| (i / 2) as f64 / scale).collect(), &[n])
}

/// `scipy.fftpack.rfft(x)`: `[y0, Re y1, Im y1, ..., Re y(n/2)]` (the last real part only for an even length).
///
/// # Errors
/// Those of the transform (an empty input).
pub fn rfft(x: &[f64]) -> Result<Vec<f64>> {
    let n = x.len();
    let y = crate::fft::take(nfft::rfft(
        &NdArray::from_values(x.to_vec()),
        None,
        -1,
        Norm::Backward,
    )?);
    let mut out = Vec::with_capacity(n);
    out.push(y[0].re);
    for (k, z) in y.iter().enumerate().skip(1) {
        out.push(z.re);
        if 2 * k < n {
            out.push(z.im);
        }
    }
    Ok(out)
}

/// `scipy.fftpack.irfft(x)`: the inverse of [`rfft`].
///
/// # Errors
/// Those of the transform.
pub fn irfft(x: &[f64]) -> Result<Vec<f64>> {
    let n = x.len();
    let mut spec = vec![Complex { re: x[0], im: 0.0 }];
    let mut i = 1;
    while i < n {
        if i + 1 < n {
            spec.push(Complex {
                re: x[i],
                im: x[i + 1],
            });
            i += 2;
        } else {
            spec.push(Complex { re: x[i], im: 0.0 });
            i += 1;
        }
    }
    Ok(crate::fft::take(nfft::irfft(
        &NdArray::from_values(spec),
        Some(n),
        -1,
        Norm::Backward,
    )?))
}

/// Multiplies the `j`-th Fourier coefficient of `x` by `symbol(j)` and transforms back.
fn apply(x: &[f64], symbol: impl Fn(f64, usize) -> Complex<f64>) -> Result<Vec<f64>> {
    let n = x.len();
    let mut y = crate::fft::take(nfft::rfft(
        &NdArray::from_values(x.to_vec()),
        None,
        -1,
        Norm::Backward,
    )?);
    for (j, z) in y.iter_mut().enumerate() {
        #[allow(clippy::assign_op_pattern)]
        {
            *z = *z * symbol(j as f64, n);
        }
    }
    Ok(crate::fft::take(nfft::irfft(
        &NdArray::from_values(y),
        Some(n),
        -1,
        Norm::Backward,
    )?))
}

fn c(re: f64, im: f64) -> Complex<f64> {
    Complex { re, im }
}

/// `scipy.fftpack.diff(x, order, period)`: the `order`-th derivative (or integral, for a negative order) of a periodic sequence.
///
/// # Errors
/// Those of the transform.
pub fn diff(x: &[f64], order: i32, period: f64) -> Result<Vec<f64>> {
    let scale = 2.0 * PI / period;
    apply(x, |j, n| {
        if n % 2 == 0 && 2.0 * j == n as f64 && order != 0 {
            // FFTPACK drops the Nyquist coefficient of a derivative or an integral
            return c(0.0, 0.0);
        }
        if j == 0.0 {
            return if order == 0 { c(1.0, 0.0) } else { c(0.0, 0.0) };
        }
        let mag = (j * scale).powi(order);
        match order.rem_euclid(4) {
            0 => c(mag, 0.0),
            1 => c(0.0, mag),
            2 => c(-mag, 0.0),
            _ => c(0.0, -mag),
        }
    })
}

/// `scipy.fftpack.tilbert(x, h, period)`.
///
/// # Errors
/// Those of the transform.
pub fn tilbert(x: &[f64], h: f64, period: f64) -> Result<Vec<f64>> {
    let s = 2.0 * PI / period;
    apply(x, |j, _| {
        if j == 0.0 {
            c(0.0, 0.0)
        } else {
            c(0.0, 1.0 / (j * h * s).tanh())
        }
    })
}

/// `scipy.fftpack.itilbert(x, h, period)`.
///
/// # Errors
/// Those of the transform.
pub fn itilbert(x: &[f64], h: f64, period: f64) -> Result<Vec<f64>> {
    let s = 2.0 * PI / period;
    apply(x, |j, _| {
        if j == 0.0 {
            c(0.0, 0.0)
        } else {
            c(0.0, -(j * h * s).tanh())
        }
    })
}

/// `scipy.fftpack.hilbert(x)`.
///
/// # Errors
/// Those of the transform.
pub fn hilbert(x: &[f64]) -> Result<Vec<f64>> {
    apply(x, |j, _| if j == 0.0 { c(0.0, 0.0) } else { c(0.0, 1.0) })
}

/// `scipy.fftpack.ihilbert(x)`.
///
/// # Errors
/// Those of the transform.
pub fn ihilbert(x: &[f64]) -> Result<Vec<f64>> {
    apply(x, |j, _| if j == 0.0 { c(0.0, 0.0) } else { c(0.0, -1.0) })
}

/// `scipy.fftpack.cs_diff(x, a, b, period)`.
///
/// # Errors
/// Those of the transform.
pub fn cs_diff(x: &[f64], a: f64, b: f64, period: f64) -> Result<Vec<f64>> {
    let s = 2.0 * PI / period;
    apply(x, |j, _| {
        if j == 0.0 {
            c(0.0, 0.0)
        } else {
            c(0.0, -(j * a * s).cosh() / (j * b * s).sinh())
        }
    })
}

/// `scipy.fftpack.sc_diff(x, a, b, period)`.
///
/// # Errors
/// Those of the transform.
pub fn sc_diff(x: &[f64], a: f64, b: f64, period: f64) -> Result<Vec<f64>> {
    let s = 2.0 * PI / period;
    apply(x, |j, _| {
        if j == 0.0 {
            c(0.0, 0.0)
        } else {
            c(0.0, (j * a * s).sinh() / (j * b * s).cosh())
        }
    })
}

/// `scipy.fftpack.ss_diff(x, a, b, period)`.
///
/// # Errors
/// Those of the transform.
pub fn ss_diff(x: &[f64], a: f64, b: f64, period: f64) -> Result<Vec<f64>> {
    let s = 2.0 * PI / period;
    apply(x, |j, _| {
        if j == 0.0 {
            c(a / b, 0.0)
        } else {
            c((j * a * s).sinh() / (j * b * s).sinh(), 0.0)
        }
    })
}

/// `scipy.fftpack.cc_diff(x, a, b, period)`.
///
/// # Errors
/// Those of the transform.
pub fn cc_diff(x: &[f64], a: f64, b: f64, period: f64) -> Result<Vec<f64>> {
    let s = 2.0 * PI / period;
    apply(x, |j, _| c((j * a * s).cosh() / (j * b * s).cosh(), 0.0))
}

/// `scipy.fftpack.shift(x, a, period)`: the periodic sequence moved by `a` (`y(u) = x(u + a)`).
///
/// # Errors
/// Those of the transform.
pub fn shift(x: &[f64], a: f64, period: f64) -> Result<Vec<f64>> {
    let s = 2.0 * PI / period;
    apply(x, |j, n| {
        let ang = j * a * s;
        if n % 2 == 0 && 2.0 * j == n as f64 {
            // the Nyquist coefficient is real: FFTPACK multiplies it by cos + sin
            c(ang.cos() + ang.sin(), 0.0)
        } else {
            c(ang.cos(), ang.sin())
        }
    })
}
