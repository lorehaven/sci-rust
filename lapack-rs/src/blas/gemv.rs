//! Performs a matrix-vector operation with a general matrix.
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! `gemv` performs one of the matrix-vector operations
//!
//! ```text
//! y := alpha * A   * x + beta * y,   or
//! y := alpha * Aᵀ  * x + beta * y,   or
//! y := alpha * Aᴴ  * x + beta * y,
//! ```
//!
//! where `alpha` and `beta` are scalars, `x` and `y` are vectors and `A` is an
//! `m` by `n` matrix.
//!
//! # Arguments
//! - `trans`: Which form of `A` to use.
//!   - [`Trans::NoTranspose`]: `y := alpha*A*x + beta*y`.
//!   - [`Trans::Transpose`]: `y := alpha*Aᵀ*x + beta*y`.
//!   - [`Trans::ConjugateTranspose`]: `y := alpha*Aᴴ*x + beta*y` (for real
//!     element types this coincides with [`Trans::Transpose`]).
//! - `m`: The number of rows of `A`. Must be `>= 0`.
//! - `n`: The number of columns of `A`. Must be `>= 0`.
//! - `alpha`: The scalar `alpha`.
//! - `a`: The leading `m` by `n` part of the array holds the coefficients.
//! - `lda`: Leading dimension of `a`. Must be at least `max(1, m)`.
//! - `x`: The vector `x`, of length `1 + (lenx - 1) * abs(incx)`, where `lenx`
//!   is `n` when `trans` is [`Trans::NoTranspose`] and `m` otherwise.
//! - `incx`: Increment between elements of `x`. Must not be zero.
//! - `beta`: The scalar `beta`. When zero, `y` need not be set on input.
//! - `y`: The vector `y` (mutable), of length `1 + (leny - 1) * abs(incy)`,
//!   where `leny` is `m` when `trans` is [`Trans::NoTranspose`] and `n`
//!   otherwise. On exit, overwritten with the updated vector.
//! - `incy`: Increment between elements of `y`. Must not be zero.
//!
//! # Notes
//! This is a Level 2 BLAS routine. The vector and matrix arguments are not
//! referenced when `m = 0` or `n = 0`.

use fortran_array::prelude::*;

use super::start_index;
use crate::error::{LapackError, Result};
use crate::options::Trans;

/// Real Single Precision implementation of gemv
///
/// # Errors
///
/// This function validates its arguments.
pub fn sgemv(
    trans: Trans,
    m: i32,
    n: i32,
    alpha: f32,
    a: &FortranArray<f32>,
    lda: i32,
    x: &FortranArray<f32>,
    incx: i32,
    beta: f32,
    y: &mut FortranArray<f32>,
    incy: i32,
) -> Result<()> {
    gemv(trans, m, n, alpha, a, lda, x, incx, beta, y, incy)
}

/// Real Double Precision implementation of gemv
///
/// # Errors
///
/// This function validates its arguments.
pub fn dgemv(
    trans: Trans,
    m: i32,
    n: i32,
    alpha: f64,
    a: &FortranArray<f64>,
    lda: i32,
    x: &FortranArray<f64>,
    incx: i32,
    beta: f64,
    y: &mut FortranArray<f64>,
    incy: i32,
) -> Result<()> {
    gemv(trans, m, n, alpha, a, lda, x, incx, beta, y, incy)
}

/// Complex Single Precision implementation of gemv
///
/// # Errors
///
/// This function validates its arguments.
pub fn cgemv(
    trans: Trans,
    m: i32,
    n: i32,
    alpha: num_core::complex::Complex<f32>,
    a: &FortranArray<num_core::complex::Complex<f32>>,
    lda: i32,
    x: &FortranArray<num_core::complex::Complex<f32>>,
    incx: i32,
    beta: num_core::complex::Complex<f32>,
    y: &mut FortranArray<num_core::complex::Complex<f32>>,
    incy: i32,
) -> Result<()> {
    gemv(trans, m, n, alpha, a, lda, x, incx, beta, y, incy)
}

/// Complex Double Precision implementation of gemv
///
/// # Errors
///
/// This function validates its arguments.
pub fn zgemv(
    trans: Trans,
    m: i32,
    n: i32,
    alpha: num_core::complex::Complex<f64>,
    a: &FortranArray<num_core::complex::Complex<f64>>,
    lda: i32,
    x: &FortranArray<num_core::complex::Complex<f64>>,
    incx: i32,
    beta: num_core::complex::Complex<f64>,
    y: &mut FortranArray<num_core::complex::Complex<f64>>,
    incy: i32,
) -> Result<()> {
    gemv(trans, m, n, alpha, a, lda, x, incx, beta, y, incy)
}

pub(crate) fn gemv<N: Number + Scalar>(
    trans: Trans,
    m: i32,
    n: i32,
    alpha: N,
    a: &FortranArray<N>,
    lda: i32,
    x: &FortranArray<N>,
    incx: i32,
    beta: N,
    y: &mut FortranArray<N>,
    incy: i32,
) -> Result<()> {
    gemv_s(
        trans,
        m,
        n,
        alpha,
        a.get_data(),
        0,
        lda,
        x.get_data(),
        0,
        incx,
        beta,
        y.get_data_mut(),
        0,
        incy,
    )
}

/// [`gemv`] on slices: `a` starts at `ao` (leading dimension `lda`), `x` at `xo`, `y` at `yo`.
#[allow(clippy::too_many_arguments)]
#[allow(
    clippy::cast_sign_loss,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap
)]
pub(crate) fn gemv_s<N: Number + Scalar>(
    trans: Trans,
    m: i32,
    n: i32,
    alpha: N,
    ad: &[N],
    ao: usize,
    lda: i32,
    xd: &[N],
    xo: usize,
    incx: i32,
    beta: N,
    yd: &mut [N],
    yo: usize,
    incy: i32,
) -> Result<()> {
    // Argument validation. The reference also checks TRANS (argument 1); that
    // check is absent because the `Trans` enum makes an invalid option
    // impossible to construct. Positions of the remaining checks still match
    // the reference, so `info()` lines up.
    if m < 0 {
        return Err(LapackError::invalid_argument(2, "M must be non-negative"));
    }
    if n < 0 {
        return Err(LapackError::invalid_argument(3, "N must be non-negative"));
    }
    if lda < 1.max(m) {
        return Err(LapackError::invalid_argument(
            6,
            "LDA must be at least max(1, M)",
        ));
    }
    if incx == 0 {
        return Err(LapackError::invalid_argument(8, "INCX must not be zero"));
    }
    if incy == 0 {
        return Err(LapackError::invalid_argument(11, "INCY must not be zero"));
    }

    // Quick return if possible.
    if m == 0 || n == 0 || (alpha == N::zero() && beta == N::one()) {
        return Ok(());
    }

    // TRANS = 'T' transposes; TRANS = 'C' conjugate-transposes. For real
    // element types conjugation is the identity, so the two coincide.
    let noconj = trans == Trans::Transpose;

    // LENX and LENY are the lengths of the vectors x and y.
    let (lenx, leny) = if trans == Trans::NoTranspose {
        (n, m)
    } else {
        (m, n)
    };
    let kx = start_index(lenx, incx);
    let ky = start_index(leny, incy);

    // First form y := beta*y. Each element is scaled independently, so the
    // strided traversal is bit-for-bit identical to the reference's unit-stride
    // fast path.
    if beta != N::one() {
        let mut iy = ky;
        for _ in 1..=leny {
            yd[yo + (iy - 1) as usize] = if beta == N::zero() {
                N::zero()
            } else {
                beta * yd[yo + (iy - 1) as usize]
            };
            iy += incy;
        }
    }
    if alpha == N::zero() {
        return Ok(());
    }

    if trans == Trans::NoTranspose {
        // Form y := alpha*A*x + y.
        if incy == 1 {
            // Unit-stride fast path. The inner update is an element-wise AXPY
            // over a contiguous column of A (`y[i] += temp * A(i,j)`), with no
            // cross-element accumulation, so the optimiser can vectorise it.
            // Every operation happens in the same order as the strided path
            // below, so the result is bit-for-bit identical -- the parity
            // sweep exercises both paths.
            let (mu, ldau) = (m.unsigned_abs() as usize, lda.unsigned_abs() as usize);
            let a_data = &ad[ao..];
            let y_slice = &mut yd[yo..yo + mu];
            let mut jx = kx;
            for j in 0..n.unsigned_abs() as usize {
                let temp = alpha * xd[xo + (jx - 1) as usize];
                let a_col = &a_data[j * ldau..][..mu];
                // Manual 8-wide unroll (each y[i] independent -> bit-exact).
                let (y_chunks, y_rem) = y_slice.as_chunks_mut::<8>();
                let (a_chunks, a_rem) = a_col.as_chunks::<8>();
                for (y8, a8) in y_chunks.iter_mut().zip(a_chunks) {
                    for lane in 0..8 {
                        y8[lane] += temp * a8[lane];
                    }
                }
                for (yi, &aij) in y_rem.iter_mut().zip(a_rem) {
                    *yi += temp * aij;
                }
                jx += incx;
            }
        } else {
            let mut jx = kx;
            for j in 1..=n {
                let temp = alpha * xd[xo + (jx - 1) as usize];
                let mut iy = ky;
                for i in 1..=m {
                    yd[yo + (iy - 1) as usize] += temp
                        * ad[ao
                            + (i - 1) as usize
                            + (j - 1) as usize * lda.unsigned_abs() as usize];
                    iy += incy;
                }
                jx += incx;
            }
        }
    } else {
        // Form y := alpha*Aᵀ*x + y  or  y := alpha*Aᴴ*x + y.
        let (mu, ldau) = (m.unsigned_abs() as usize, lda.unsigned_abs() as usize);
        let mut jy = ky;
        if incx == 1 {
            // Unit-stride x: each dot product runs over two contiguous slices,
            // accumulated left to right exactly as in the strided path below.
            let xs = &xd[xo..xo + mu];
            for j in 0..n.unsigned_abs() as usize {
                let a_col = &ad[ao + j * ldau..][..mu];
                let mut temp = N::zero();
                if noconj {
                    for (&aij, &xi) in a_col.iter().zip(xs) {
                        temp += aij * xi;
                    }
                } else {
                    for (&aij, &xi) in a_col.iter().zip(xs) {
                        temp += aij.conjugate() * xi;
                    }
                }
                yd[yo + (jy - 1) as usize] += alpha * temp;
                jy += incy;
            }
        } else {
            for j in 1..=n {
                let mut temp = N::zero();
                let mut ix = kx;
                for i in 1..=m {
                    let aij = if noconj {
                        ad[ao + (i - 1) as usize + (j - 1) as usize * ldau]
                    } else {
                        ad[ao + (i - 1) as usize + (j - 1) as usize * ldau].conjugate()
                    };
                    temp += aij * xd[xo + (ix - 1) as usize];
                    ix += incx;
                }
                yd[yo + (jy - 1) as usize] += alpha * temp;
                jy += incy;
            }
        }
    }

    Ok(())
}
