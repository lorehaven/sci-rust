//! Forms the dot product of two vectors.
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! `dot` returns
//!
//! ```text
//! sum( x(i) * y(i) )
//! ```
//!
//! The complex variants come in two forms: `cdotc`/`zdotc` conjugate `x`
//! before multiplying (the Hermitian inner product), while `cdotu`/`zdotu` do
//! not.
//!
//! Two further variants accumulate in higher precision than their inputs:
//! `dsdot` takes single precision vectors and accumulates in double, and
//! `sdsdot` does the same but adds an initial value and rounds the result back
//! to single.
//!
//! # Arguments
//! - `n`: The number of elements in the vectors.
//! - `sx`: The vector `x`.
//! - `incx`: The stride between successive elements of `sx`. May be negative.
//! - `sy`: The vector `y`.
//! - `incy`: The stride between successive elements of `sy`. May be negative.
//!
//! # Note
//! This function is part of the BLAS library.

use fortran_array::prelude::*;

use super::start_index;

/// Real Single Precision implementation of dot
#[must_use]
pub fn sdot(n: i32, sx: &impl AsMat<f32>, incx: i32, sy: &impl AsMat<f32>, incy: i32) -> f32 {
    dot(n, sx, incx, sy, incy, false)
}

/// Real Double Precision implementation of dot
#[must_use]
pub fn ddot(n: i32, sx: &impl AsMat<f64>, incx: i32, sy: &impl AsMat<f64>, incy: i32) -> f64 {
    dot(n, sx, incx, sy, incy, false)
}

/// Complex Single Precision dot product, conjugating `cx`
#[must_use]
pub fn cdotc(
    n: i32,
    cx: &impl AsMat<num_core::complex::Complex<f32>>,
    incx: i32,
    cy: &impl AsMat<num_core::complex::Complex<f32>>,
    incy: i32,
) -> num_core::complex::Complex<f32> {
    dot(n, cx, incx, cy, incy, true)
}

/// Complex Single Precision dot product, without conjugation
#[must_use]
pub fn cdotu(
    n: i32,
    cx: &impl AsMat<num_core::complex::Complex<f32>>,
    incx: i32,
    cy: &impl AsMat<num_core::complex::Complex<f32>>,
    incy: i32,
) -> num_core::complex::Complex<f32> {
    dot(n, cx, incx, cy, incy, false)
}

/// Complex Double Precision dot product, conjugating `cx`
#[must_use]
pub fn zdotc(
    n: i32,
    cx: &impl AsMat<num_core::complex::Complex<f64>>,
    incx: i32,
    cy: &impl AsMat<num_core::complex::Complex<f64>>,
    incy: i32,
) -> num_core::complex::Complex<f64> {
    dot(n, cx, incx, cy, incy, true)
}

/// Complex Double Precision dot product, without conjugation
#[must_use]
pub fn zdotu(
    n: i32,
    cx: &impl AsMat<num_core::complex::Complex<f64>>,
    incx: i32,
    cy: &impl AsMat<num_core::complex::Complex<f64>>,
    incy: i32,
) -> num_core::complex::Complex<f64> {
    dot(n, cx, incx, cy, incy, false)
}

pub(crate) fn dot<N: Number + Scalar>(
    n: i32,
    sx: &impl AsMat<N>,
    incx: i32,
    sy: &impl AsMat<N>,
    incy: i32,
    conj: bool,
) -> N {
    let sx = &sx.as_mat();
    let sy = &sy.as_mat();
    let mut temp = N::zero();
    if n <= 0 {
        return temp;
    }

    // As in `asum`, the reference's unrolling extends a single left-to-right
    // accumulate expression, so summing one term at a time gives the identical
    // order and hence identical rounding.
    let term = |v: N| if conj { v.conjugate() } else { v };

    if incx == 1 && incy == 1 {
        // Slice iteration keeps the reference's left-to-right accumulation order
        // (so the dot product is bit-identical) while shedding the indexing.
        let nu = n.unsigned_abs() as usize;
        for (&xi, &yi) in sx.get_data()[..nu].iter().zip(&sy.get_data()[..nu]) {
            temp += term(xi) * yi;
        }
    } else {
        let mut ix = start_index(n, incx);
        let mut iy = start_index(n, incy);
        for _ in 1..=n {
            temp += term(sx[ix]) * sy[iy];
            ix += incx;
            iy += incy;
        }
    }
    temp
}

/// Dot product of two Single Precision vectors, accumulated in Double
///
/// The inputs are `f32` but every product and every partial sum is formed in
/// `f64`, so the result is far more accurate than [`sdot`] on the same data.
#[must_use]
pub fn dsdot(n: i32, sx: &impl AsMat<f32>, incx: i32, sy: &impl AsMat<f32>, incy: i32) -> f64 {
    widened_dot(0.0, n, sx, incx, sy, incy)
}

/// [`dsdot`] with an initial value, rounded back to Single Precision
///
/// `sb` is added to the double precision accumulator *before* the products, so
/// it participates at full precision; only the final result is narrowed.
#[must_use]
#[allow(clippy::cast_possible_truncation)]
pub fn sdsdot(
    n: i32,
    sb: f32,
    sx: &impl AsMat<f32>,
    incx: i32,
    sy: &impl AsMat<f32>,
    incy: i32,
) -> f32 {
    widened_dot(f64::from(sb), n, sx, incx, sy, incy) as f32
}

/// Shared kernel for the two mixed precision variants.
// The separate multiply and add are the reference's: a fused multiply-add
// would round differently.
#[allow(clippy::suboptimal_flops)]
fn widened_dot(
    init: f64,
    n: i32,
    sx: &impl AsMat<f32>,
    incx: i32,
    sy: &impl AsMat<f32>,
    incy: i32,
) -> f64 {
    let sx = &sx.as_mat();
    let sy = &sy.as_mat();
    let mut acc = init;
    if n <= 0 {
        return acc;
    }

    // Note the fast path condition: these two routines test `incx == incy &&
    // incx > 0`, not `incx == 1 && incy == 1` as the other dot variants do.
    // Both branches visit the same elements in the same order, so this only
    // affects which loop runs -- but it is reproduced faithfully.
    if incx == incy && incx > 0 {
        let mut i = 1;
        while i <= n * incx {
            acc += f64::from(sx[i]) * f64::from(sy[i]);
            i += incx;
        }
    } else {
        let mut kx = start_index(n, incx);
        let mut ky = start_index(n, incy);
        for _ in 1..=n {
            acc += f64::from(sx[kx]) * f64::from(sy[ky]);
            kx += incx;
            ky += incy;
        }
    }
    acc
}
