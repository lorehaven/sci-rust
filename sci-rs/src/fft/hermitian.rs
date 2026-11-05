//! The multi-dimensional transforms of Hermitian-symmetric signals: `hfft2`, `hfftn`, `ihfft2` and `ihfftn`.
//!
//! `hfftn(x)` is the real-output transform of a signal that is Hermitian along its last transformed axis; it is `irfftn` of the
//! conjugate with the forward and backward scalings exchanged, and `ihfftn` is its inverse.

use num_core::Complex;
use num_rs::fft::{Norm, irfftn, rfftn};
use num_rs::ndarray::NdArray;

use crate::Result;

fn flipped(norm: Norm) -> Norm {
    match norm {
        Norm::Backward => Norm::Forward,
        Norm::Forward => Norm::Backward,
        Norm::Ortho => Norm::Ortho,
    }
}

/// `scipy.fft.hfftn(x, s, axes, norm)`.
///
/// # Errors
/// `ValueError` for a bad `s` or `n < 1`; `AxisError`.
pub fn hfftn(
    x: &NdArray<Complex<f64>>,
    s: Option<&[usize]>,
    axes: Option<&[isize]>,
    norm: Norm,
) -> Result<NdArray<f64>> {
    irfftn(
        &x.map(|z| Complex {
            re: z.re,
            im: -z.im,
        }),
        s,
        axes,
        flipped(norm),
    )
}

/// `scipy.fft.hfft2(x, s, axes, norm)`: `hfftn` over the last two axes by default.
///
/// # Errors
/// As [`hfftn`].
pub fn hfft2(
    x: &NdArray<Complex<f64>>,
    s: Option<&[usize]>,
    axes: Option<&[isize]>,
    norm: Norm,
) -> Result<NdArray<f64>> {
    hfftn(x, s, Some(axes.unwrap_or(&[-2, -1])), norm)
}

/// `scipy.fft.ihfftn(x, s, axes, norm)`.
///
/// # Errors
/// As [`hfftn`].
pub fn ihfftn(
    x: &NdArray<f64>,
    s: Option<&[usize]>,
    axes: Option<&[isize]>,
    norm: Norm,
) -> Result<NdArray<Complex<f64>>> {
    Ok(rfftn(x, s, axes, flipped(norm))?.map(|z| Complex {
        re: z.re,
        im: -z.im,
    }))
}

/// `scipy.fft.ihfft2(x, s, axes, norm)`.
///
/// # Errors
/// As [`hfftn`].
pub fn ihfft2(
    x: &NdArray<f64>,
    s: Option<&[usize]>,
    axes: Option<&[isize]>,
    norm: Norm,
) -> Result<NdArray<Complex<f64>>> {
    ihfftn(x, s, Some(axes.unwrap_or(&[-2, -1])), norm)
}
