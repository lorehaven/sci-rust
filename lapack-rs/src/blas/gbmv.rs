//! Performs a matrix-vector operation with a general band matrix.
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! `gbmv` performs one of the matrix-vector operations
//!
//! ```text
//! y := alpha*A*x + beta*y,   or   y := alpha*Aᵀ*x + beta*y,   or
//! y := alpha*Aᴴ*x + beta*y,
//! ```
//!
//! where `alpha` and `beta` are scalars, `x` and `y` are vectors and `A` is an
//! `m` by `n` band matrix with `kl` sub-diagonals and `ku` super-diagonals.
//!
//! # Arguments
//! - `trans`: Which form of `A` to use.
//! - `m`: The number of rows of `A`. Must be `>= 0`.
//! - `n`: The number of columns of `A`. Must be `>= 0`.
//! - `kl`: The number of sub-diagonals. Must be `>= 0`.
//! - `ku`: The number of super-diagonals. Must be `>= 0`.
//! - `alpha`: The scalar `alpha`.
//! - `a`: The band matrix, column-major: `A(i, j)` is stored at row
//!   `ku + 1 + i - j` of column `j`.
//! - `lda`: Leading dimension of `a`. Must be at least `kl + ku + 1`.
//! - `x`: The vector `x`, length `1 + (lenx - 1)*abs(incx)`, with `lenx = n`
//!   for [`Trans::NoTranspose`] and `m` otherwise.
//! - `incx`: Increment for `x`. Must not be zero.
//! - `beta`: The scalar `beta`. When zero, `y` need not be set on input.
//! - `y`: The vector `y` (mutable), length `1 + (leny - 1)*abs(incy)`, with
//!   `leny = m` for [`Trans::NoTranspose`] and `n` otherwise.
//! - `incy`: Increment for `y`. Must not be zero.
//!
//! # Notes
//! This is a Level 2 BLAS routine.

use fortran_array::prelude::*;

use super::start_index;
use crate::error::{LapackError, Result};
use crate::options::Trans;

/// Real Single Precision implementation of gbmv
///
/// # Errors
///
/// This function validates its arguments.
pub fn sgbmv(
    trans: Trans,
    m: i32,
    n: i32,
    kl: i32,
    ku: i32,
    alpha: f32,
    a: &FortranArray<f32>,
    lda: i32,
    x: &FortranArray<f32>,
    incx: i32,
    beta: f32,
    y: &mut FortranArray<f32>,
    incy: i32,
) -> Result<()> {
    gbmv(trans, m, n, kl, ku, alpha, a, lda, x, incx, beta, y, incy)
}

/// Real Double Precision implementation of gbmv
///
/// # Errors
///
/// This function validates its arguments.
pub fn dgbmv(
    trans: Trans,
    m: i32,
    n: i32,
    kl: i32,
    ku: i32,
    alpha: f64,
    a: &FortranArray<f64>,
    lda: i32,
    x: &FortranArray<f64>,
    incx: i32,
    beta: f64,
    y: &mut FortranArray<f64>,
    incy: i32,
) -> Result<()> {
    gbmv(trans, m, n, kl, ku, alpha, a, lda, x, incx, beta, y, incy)
}

/// Complex Single Precision implementation of gbmv
///
/// # Errors
///
/// This function validates its arguments.
pub fn cgbmv(
    trans: Trans,
    m: i32,
    n: i32,
    kl: i32,
    ku: i32,
    alpha: num_core::complex::Complex<f32>,
    a: &FortranArray<num_core::complex::Complex<f32>>,
    lda: i32,
    x: &FortranArray<num_core::complex::Complex<f32>>,
    incx: i32,
    beta: num_core::complex::Complex<f32>,
    y: &mut FortranArray<num_core::complex::Complex<f32>>,
    incy: i32,
) -> Result<()> {
    gbmv(trans, m, n, kl, ku, alpha, a, lda, x, incx, beta, y, incy)
}

/// Complex Double Precision implementation of gbmv
///
/// # Errors
///
/// This function validates its arguments.
pub fn zgbmv(
    trans: Trans,
    m: i32,
    n: i32,
    kl: i32,
    ku: i32,
    alpha: num_core::complex::Complex<f64>,
    a: &FortranArray<num_core::complex::Complex<f64>>,
    lda: i32,
    x: &FortranArray<num_core::complex::Complex<f64>>,
    incx: i32,
    beta: num_core::complex::Complex<f64>,
    y: &mut FortranArray<num_core::complex::Complex<f64>>,
    incy: i32,
) -> Result<()> {
    gbmv(trans, m, n, kl, ku, alpha, a, lda, x, incx, beta, y, incy)
}

/// Columns ahead of the current one whose band is asked for early.
const AHEAD: usize = 8;

/// Asks for the cache line of `a[at]` before it is needed. In a band matrix with a large leading dimension every
/// column is in cache lines of its own, which the hardware does not fetch ahead by itself. The safe build can only
/// load the element (and throw it away); with the `unsafe` feature it is a prefetch instruction, which does not hold
/// up the instructions after it.
#[inline]
fn prefetch<N: Copy>(a: &[N], at: usize) {
    let Some(v) = a.get(at) else {
        return;
    };
    #[cfg(all(feature = "unsafe", target_arch = "x86_64"))]
    {
        use std::arch::x86_64::{_MM_HINT_T0, _mm_prefetch};
        // SAFETY: SSE is part of x86-64, and a prefetch is only a hint: it reads nothing into the program. The
        // address is that of an element of `a`.
        unsafe { _mm_prefetch::<_MM_HINT_T0>(std::ptr::from_ref(v).cast()) };
    }
    #[cfg(not(all(feature = "unsafe", target_arch = "x86_64")))]
    {
        // Only for four-byte elements: with wider ones the extra load costs more than it saves (measured: `sgbmv`
        // at `lda = 1000` runs more than twice as fast with it, `dgbmv` half as fast).
        if core::mem::size_of::<N>() == 4 {
            std::hint::black_box(*v);
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn gbmv<N: Number + Scalar>(
    trans: Trans,
    m: i32,
    n: i32,
    kl: i32,
    ku: i32,
    alpha: N,
    a: &FortranArray<N>,
    lda: i32,
    x: &FortranArray<N>,
    incx: i32,
    beta: N,
    y: &mut FortranArray<N>,
    incy: i32,
) -> Result<()> {
    // TRANS (argument 1) is unconstructible via the enum.
    if m < 0 {
        return Err(LapackError::invalid_argument(2, "M must be non-negative"));
    }
    if n < 0 {
        return Err(LapackError::invalid_argument(3, "N must be non-negative"));
    }
    if kl < 0 {
        return Err(LapackError::invalid_argument(4, "KL must be non-negative"));
    }
    if ku < 0 {
        return Err(LapackError::invalid_argument(5, "KU must be non-negative"));
    }
    if lda < kl + ku + 1 {
        return Err(LapackError::invalid_argument(
            8,
            "LDA must be at least KL+KU+1",
        ));
    }
    if incx == 0 {
        return Err(LapackError::invalid_argument(10, "INCX must not be zero"));
    }
    if incy == 0 {
        return Err(LapackError::invalid_argument(13, "INCY must not be zero"));
    }

    // Quick return if possible.
    if m == 0 || n == 0 || (alpha == N::zero() && beta == N::one()) {
        return Ok(());
    }

    let (lenx, leny) = if trans == Trans::NoTranspose {
        (n, m)
    } else {
        (m, n)
    };
    let kx = start_index(lenx, incx);
    let ky = start_index(leny, incy);

    // First form y := beta*y (elementwise, so the strided form is bit-identical
    // to the reference's unit-stride fast path).
    if beta != N::one() {
        let mut iy = ky;
        for _ in 1..=leny {
            y[iy] = if beta == N::zero() {
                N::zero()
            } else {
                beta * y[iy]
            };
            iy += incy;
        }
    }
    if alpha == N::zero() {
        return Ok(());
    }

    let kup1 = ku + 1;
    if trans == Trans::NoTranspose {
        // Form y := alpha*A*x + y.
        if incx == 1 && incy == 1 {
            // Unit-stride fast path: the referenced band of column j occupies
            // contiguous rows k+istart ..= k+iend of A and rows istart..=iend of
            // y, so the inner update is an element-wise AXPY (bit-exact).
            let ldau = lda.unsigned_abs() as usize;
            let a_data = a.get_data();
            let x_data = x.get_data();
            let y_data = y.get_data_mut();
            for j in 1..=n {
                let jj = (j - 1).unsigned_abs() as usize;
                let temp = alpha * x_data[jj];
                let k = kup1 - j;
                let istart = 1.max(j - ku);
                let iend = m.min(j + kl);
                if istart > iend {
                    continue;
                }
                let cnt = (iend - istart + 1).unsigned_abs() as usize;
                let a_off = jj * ldau + (k + istart - 1).unsigned_abs() as usize;
                let y_off = (istart - 1).unsigned_abs() as usize;
                prefetch(a_data, a_off + AHEAD * ldau);
                // A plain loop rather than `axpy_add`: on a band this narrow, with each column in its own cache lines,
                // the compiler's vectorisation of it is the faster one.
                for (yi, &ai) in y_data[y_off..y_off + cnt]
                    .iter_mut()
                    .zip(&a_data[a_off..a_off + cnt])
                {
                    *yi += temp * ai;
                }
            }
            return Ok(());
        }
        let mut jx = kx;
        let mut ky_col = ky;
        for j in 1..=n {
            let temp = alpha * x[jx];
            let mut iy = ky_col;
            let k = kup1 - j;
            for i in 1.max(j - ku)..=m.min(j + kl) {
                y[iy] += temp * a[(k + i, j)];
                iy += incy;
            }
            jx += incx;
            if j > ku {
                ky_col += incy;
            }
        }
    } else {
        // Form y := alpha*Aᵀ*x + y  or  y := alpha*Aᴴ*x + y.
        let noconj = trans == Trans::Transpose;
        let ca = |v: N| if noconj { v } else { v.conjugate() };
        if incx == 1 {
            // Unit-stride x: the band of column j and the matching part of x are contiguous.
            let ldau = lda.unsigned_abs() as usize;
            let a_data = a.get_data();
            let x_data = x.get_data();
            let mut jy = ky;
            for j in 1..=n {
                let k = kup1 - j;
                let istart = 1.max(j - ku);
                let iend = m.min(j + kl);
                let mut temp = N::zero();
                if istart <= iend {
                    let cnt = (iend - istart + 1).unsigned_abs() as usize;
                    let a_off = (j - 1).unsigned_abs() as usize * ldau
                        + (k + istart - 1).unsigned_abs() as usize;
                    let x_off = (istart - 1).unsigned_abs() as usize;
                    for (&ai, &xi) in a_data[a_off..a_off + cnt]
                        .iter()
                        .zip(&x_data[x_off..x_off + cnt])
                    {
                        temp += ca(ai) * xi;
                    }
                }
                y[jy] += alpha * temp;
                jy += incy;
            }
            return Ok(());
        }
        let mut jy = ky;
        let mut kx_col = kx;
        for j in 1..=n {
            let mut temp = N::zero();
            let mut ix = kx_col;
            let k = kup1 - j;
            for i in 1.max(j - ku)..=m.min(j + kl) {
                temp += ca(a[(k + i, j)]) * x[ix];
                ix += incx;
            }
            y[jy] += alpha * temp;
            jy += incy;
            if j > ku {
                kx_col += incx;
            }
        }
    }

    Ok(())
}
