//! Applies a plane rotation to two vectors.
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! `rot` applies a Givens plane rotation, defined by a cosine `c` and a sine
//! `s`, to the pair of n-element vectors `x` and `y`, element by element:
//!
//! ```text
//! [ x_i ]   [  c        s ] [ x_i ]
//! [ y_i ] = [ -conj(s)  c ] [ y_i ]
//! ```
//!
//! For the real routines [`srot`]/[`drot`], `c` and `s` are both real and
//! `conj(s) = s`, so this is the ordinary rotation
//! `x_i, y_i := c*x_i + s*y_i, c*y_i - s*x_i`. For the complex routines
//! [`crot`]/[`zrot`], `c` stays **real** while `s` is complex and the `(2, 1)`
//! entry conjugates it — a genuine mixed real/complex signature, like
//! [`crate::larscl2`]. [`csrot`]/[`zdrot`] are a third combination: `x`/`y`
//! are complex but `c` **and** `s` are both real, so `conj(s) = s` there too
//! and the formula collapses back to the real one, just over complex data.
//!
//! # Arguments
//! - `n`: The number of elements in each vector.
//! - `x`: The vector `x` (mutable), overwritten with the rotated values.
//! - `incx`: The stride between successive elements of `x`. May be negative.
//! - `y`: The vector `y` (mutable), overwritten with the rotated values.
//! - `incy`: The stride between successive elements of `y`. May be negative.
//! - `c`: The cosine of the rotation (always real).
//! - `s`: The sine of the rotation (complex for [`crot`]/[`zrot`]; real for
//!   every other form, including [`csrot`]/[`zdrot`]).
//!
//! # Note
//! This function is part of the BLAS/LAPACK library. The real forms are BLAS
//! Level 1 (`SROT`/`DROT`); the complex forms are LAPACK auxiliaries
//! (`CROT`/`ZROT`); [`csrot`]/[`zdrot`] are the BLAS Level 1 extensions
//! (`CSROT`/`ZDROT`).

use crate::helpers::cells::Vec1;
use fortran_array::prelude::*;

use super::start_index;

/// Real Single Precision implementation of rot
pub fn srot(
    n: i32,
    x: &mut impl AsMatMut<f32>,
    incx: i32,
    y: &mut impl AsMatMut<f32>,
    incy: i32,
    c: f32,
    s: f32,
) {
    rot(n, x, incx, y, incy, c, s);
}

/// Real Double Precision implementation of rot
pub fn drot(
    n: i32,
    x: &mut impl AsMatMut<f64>,
    incx: i32,
    y: &mut impl AsMatMut<f64>,
    incy: i32,
    c: f64,
    s: f64,
) {
    rot(n, x, incx, y, incy, c, s);
}

/// Complex Single Precision implementation of rot
///
/// `c` is real; `s` is complex and is conjugated in the `y` update.
pub fn crot(
    n: i32,
    x: &mut impl AsMatMut<num_core::complex::Complex<f32>>,
    incx: i32,
    y: &mut impl AsMatMut<num_core::complex::Complex<f32>>,
    incy: i32,
    c: f32,
    s: num_core::complex::Complex<f32>,
) {
    rot(n, x, incx, y, incy, c, s);
}

/// Complex Double Precision implementation of rot
///
/// See [`crot`].
pub fn zrot(
    n: i32,
    x: &mut impl AsMatMut<num_core::complex::Complex<f64>>,
    incx: i32,
    y: &mut impl AsMatMut<num_core::complex::Complex<f64>>,
    incy: i32,
    c: f64,
    s: num_core::complex::Complex<f64>,
) {
    rot(n, x, incx, y, incy, c, s);
}

/// BLAS extension `CSROT`: applies a plane rotation with real `c` and `s`
/// to complex vectors `x`/`y`.
///
/// Mathematically a special case of [`crot`] with a zero-imaginary-part
/// `s`: since `conj(s) = s` whenever `s` is real, `CSROT(n, x, incx, y,
/// incy, c, s)` computes exactly what `crot` computes for
/// `s' = Complex::new(s, 0.0)`, reused here rather than duplicated.
pub fn csrot(
    n: i32,
    x: &mut impl AsMatMut<num_core::complex::Complex<f32>>,
    incx: i32,
    y: &mut impl AsMatMut<num_core::complex::Complex<f32>>,
    incy: i32,
    c: f32,
    s: f32,
) {
    let x = &mut x.as_mat_mut();
    let y = &mut y.as_mat_mut();
    rot(
        n,
        x,
        incx,
        y,
        incy,
        c,
        num_core::complex::Complex::new(s, 0.0),
    );
}

/// BLAS extension `ZDROT`: applies a plane rotation with real `c` and `s`
/// to complex vectors `x`/`y`.
///
/// See [`csrot`].
pub fn zdrot(
    n: i32,
    x: &mut impl AsMatMut<num_core::complex::Complex<f64>>,
    incx: i32,
    y: &mut impl AsMatMut<num_core::complex::Complex<f64>>,
    incy: i32,
    c: f64,
    s: f64,
) {
    let x = &mut x.as_mat_mut();
    let y = &mut y.as_mat_mut();
    rot(
        n,
        x,
        incx,
        y,
        incy,
        c,
        num_core::complex::Complex::new(s, 0.0),
    );
}

/// [`rot`] on in-place views (`helpers::cells`), for callers that would otherwise
/// copy two strided sub-vectors out of one array.
pub(crate) fn rot_v<N, X, Y>(n: i32, x: &mut X, incx: i32, y: &mut Y, incy: i32, c: N::Real, s: N)
where
    N: Number + Scalar,
    X: Vec1<N>,
    Y: Vec1<N>,
{
    if n <= 0 {
        return;
    }
    let cc = N::from_real(c);
    let sconj = s.conjugate();
    let mut ix = start_index(n, incx);
    let mut iy = start_index(n, incy);
    for _ in 1..=n {
        let xi = x.at(ix);
        let yi = y.at(iy);
        let temp = cc * xi + s * yi;
        y.put(iy, cc * yi - sconj * xi);
        x.put(ix, temp);
        ix += incx;
        iy += incy;
    }
}

pub(crate) fn rot<N: Number + Scalar>(
    n: i32,
    x: &mut impl AsMatMut<N>,
    incx: i32,
    y: &mut impl AsMatMut<N>,
    incy: i32,
    c: N::Real,
    s: N,
) {
    let x = &mut x.as_mat_mut();
    let y = &mut y.as_mat_mut();
    if n <= 0 {
        return;
    }

    // `c` enters the arithmetic as a complex scalar with zero imaginary part.
    // Going through `from_real` reproduces gfortran's `REAL * COMPLEX`, which
    // promotes the real operand and does a full complex multiply -- matching it
    // to the last bit (including the `- 0*Im` term) rather than scaling the
    // parts directly.
    let cc = N::from_real(c);

    let sconj = s.conjugate();
    if incx == 1 && incy == 1 {
        // Unit-stride fast path: each pair `(x[i], y[i])` is rotated using only
        // its own entry values, so slice iteration (which the optimiser
        // vectorises) applies the identical operations in the identical order.
        let nu = n.unsigned_abs() as usize;
        let xs = &mut x.get_data_mut()[..nu];
        let ys = &mut y.get_data_mut()[..nu];
        for (xi, yi) in xs.iter_mut().zip(ys.iter_mut()) {
            let (x0, y0) = (*xi, *yi);
            let temp = cc * x0 + s * y0;
            *yi = cc * y0 - sconj * x0;
            *xi = temp;
        }
        return;
    }

    // General strided loop.
    let mut ix = start_index(n, incx);
    let mut iy = start_index(n, incy);
    for _ in 1..=n {
        // Read both originals first: the reference computes `stemp` and the new
        // `y` from the entry values before `x` is overwritten.
        let xi = x[ix];
        let yi = y[iy];
        let temp = cc * xi + s * yi;
        y[iy] = cc * yi - sconj * xi;
        x[ix] = temp;
        ix += incx;
        iy += incy;
    }
}

/// [`rot_v`] for two strided vectors that live in one array of cells.
pub(crate) fn rot_cells<N: Number + Scalar + Default>(
    n: i32,
    a: &[std::cell::Cell<N>],
    (xo, incx): (i32, i32),
    (yo, incy): (i32, i32),
    c: N::Real,
    s: N,
) {
    use crate::helpers::cells::{CellView, inside};
    // Both vectors inside the array (the usual case): plain strided access. Otherwise the cell
    // view supplies defaults for reads past the ends and drops writes there, as the window copies did.
    if inside(a.len(), xo, incx, n) && inside(a.len(), yo, incy, n) {
        let cc = N::from_real(c);
        let sconj = s.conjugate();
        if n > 0 && incx == 1 && incy == 1 {
            let count = n.unsigned_abs() as usize;
            let (xo, yo) = (xo.unsigned_abs() as usize, yo.unsigned_abs() as usize);
            for (xc, yc) in a[xo..xo + count].iter().zip(&a[yo..yo + count]) {
                let (xi, yi) = (xc.get(), yc.get());
                let temp = cc * xi + s * yi;
                yc.set(cc * yi - sconj * xi);
                xc.set(temp);
            }
            return;
        }
        if n > 0 && incx > 0 && incy > 0 {
            let count = n.max(0).unsigned_abs() as usize;
            let xs = a[xo.unsigned_abs() as usize..]
                .iter()
                .step_by(incx.unsigned_abs() as usize);
            let ys = a[yo.unsigned_abs() as usize..]
                .iter()
                .step_by(incy.unsigned_abs() as usize);
            for (xc, yc) in xs.zip(ys).take(count) {
                let (xi, yi) = (xc.get(), yc.get());
                let temp = cc * xi + s * yi;
                yc.set(cc * yi - sconj * xi);
                xc.set(temp);
            }
            return;
        }
        let (mut ix, mut iy) = (xo as isize, yo as isize);
        for _ in 0..n.max(0) {
            let (xi, yi) = (a[ix.unsigned_abs()].get(), a[iy.unsigned_abs()].get());
            let temp = cc * xi + s * yi;
            a[iy.unsigned_abs()].set(cc * yi - sconj * xi);
            a[ix.unsigned_abs()].set(temp);
            ix += incx as isize;
            iy += incy as isize;
        }
        return;
    }
    rot_v(
        n,
        &mut CellView::new(a, xo),
        incx,
        &mut CellView::new(a, yo),
        incy,
        c,
        s,
    );
}
