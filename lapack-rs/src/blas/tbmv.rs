//! Performs a matrix-vector operation with a triangular band matrix.
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! tbmv performs one of the matrix-vector operations:
//! text //! x := A * x, or x := Aᵀ * x, //!
//! where x is an n-element vector and A is an n by n unit or non-unit,
//! upper or lower triangular band matrix with (k + 1) diagonals.
//!
//! # Arguments
//! - uplo: Specifies whether the matrix A is upper or lower triangular.
//! - 'U' or 'u': A is upper triangular.
//! - 'L' or 'l': A is lower triangular.
//!
//! - trans: Specifies the operation to perform.
//! - 'N' or 'n': x := A * x
//! - 'T' or 't': x := Aᵀ * x
//! - 'C' or 'c': x := Aᴴ * x (conjugate transpose; identical to 'T' for real
//!   matrices, but conjugates the entries of A for complex ones)
//!
//! - diag: Specifies whether A is unit triangular.
//! - 'U' or 'u': A is assumed unit triangular (diagonal elements are 1 and not referenced).
//! - 'N' or 'n': A is not unit triangular.
//!
//! - n: The order of the matrix A. Must be >= 0.
//!
//! - k: Number of super-diagonals (if upper triangular) or sub-diagonals (if lower triangular).
//! Must satisfy k >= 0.
//!
//! - a: The (k + 1) by n band matrix A, stored column-wise.
//! - If uplo = 'U', the leading diagonal is stored in row k (0-based index k), super-diagonals above it.
//! - If uplo = 'L', the leading diagonal is stored in row 0, sub-diagonals below it.
//! - When diag = 'U', diagonal elements are not referenced but assumed to be 1.
//!
//! - lda: Leading dimension of a. Must be at least k + 1.
//!
//! - x: On entry, the vector x of length at least 1 + (n - 1) * abs(incx).
//! On exit, overwritten by the transformed vector.
//!
//! - incx: Increment between elements of x. Must not be zero.
//!
//! # Notes
//! This is a Level 2 BLAS routine. Arguments are not referenced if n = 0.

use fortran_array::prelude::*;

use crate::error::{LapackError, Result};
use crate::options::{Diag, Trans, Uplo};

/// Real Single Precision implementation of tbmv
///
/// # Errors
///
/// This function validates its arguments.
pub fn stbmv(
    uplo: Uplo,
    trans: Trans,
    diag: Diag,
    n: i32,
    k: i32,
    a: &FortranArray<f32>,
    lda: i32,
    x: &mut FortranArray<f32>,
    incx: i32,
) -> Result<()> {
    tbmv(uplo, trans, diag, n, k, a, lda, x, incx)
}

/// Real Double Precision implementation of tbmv
///
/// # Errors
///
/// This function validates its arguments.
pub fn dtbmv(
    uplo: Uplo,
    trans: Trans,
    diag: Diag,
    n: i32,
    k: i32,
    a: &FortranArray<f64>,
    lda: i32,
    x: &mut FortranArray<f64>,
    incx: i32,
) -> Result<()> {
    tbmv(uplo, trans, diag, n, k, a, lda, x, incx)
}

/// Complex Single Precision implementation of tbmv
///
/// # Errors
///
/// This function validates its arguments.
pub fn ctbmv(
    uplo: Uplo,
    trans: Trans,
    diag: Diag,
    n: i32,
    k: i32,
    a: &FortranArray<num_core::complex::Complex<f32>>,
    lda: i32,
    x: &mut FortranArray<num_core::complex::Complex<f32>>,
    incx: i32,
) -> Result<()> {
    tbmv(uplo, trans, diag, n, k, a, lda, x, incx)
}

/// Complex Double Precision implementation of tbmv
///
/// # Errors
///
/// This function validates its arguments.
pub fn ztbmv(
    uplo: Uplo,
    trans: Trans,
    diag: Diag,
    n: i32,
    k: i32,
    a: &FortranArray<num_core::complex::Complex<f64>>,
    lda: i32,
    x: &mut FortranArray<num_core::complex::Complex<f64>>,
    incx: i32,
) -> Result<()> {
    tbmv(uplo, trans, diag, n, k, a, lda, x, incx)
}

pub(crate) fn tbmv<N: Number + Scalar>(
    uplo: Uplo,
    trans: Trans,
    diag: Diag,
    n: i32,
    k: i32,
    a: &FortranArray<N>,
    lda: i32,
    x: &mut FortranArray<N>,
    incx: i32,
) -> Result<()> {
    // Argument validation. The reference also checks UPLO, TRANS and DIAG
    // here (arguments 1, 2 and 3); those checks are absent because the enums
    // make an invalid option impossible to construct. Positions of the
    // remaining checks still match the reference, so `info()` lines up.
    if n < 0 {
        return Err(LapackError::invalid_argument(4, "N must be non-negative"));
    }
    if k < 0 {
        return Err(LapackError::invalid_argument(5, "K must be non-negative"));
    }
    if lda < k + 1 {
        return Err(LapackError::invalid_argument(7, "LDA must be at least K+1"));
    }
    if incx == 0 {
        return Err(LapackError::invalid_argument(9, "INCX must not be zero"));
    }

    // Quick return if possible.
    if n == 0 {
        return Ok(());
    }

    let nounit = diag == Diag::NonUnit;
    // Set up the start point in X if the increment is not unity. This
    // will be  ( N - 1 )*INCX   too small for descending loops.
    let mut kx = if incx <= 0 {
        1 - (n - 1) * incx
    } else {
        i32::from(incx != 1)
    };

    if trans == Trans::NoTranspose {
        if uplo == Uplo::Upper {
            let k_plus_1 = k + 1;
            // NOTE: the reference does not guard these loops with a
            // `x[j] != 0` early-out, and neither do we. Skipping the work
            // when x[j] is zero is *not* value-preserving: the reference
            // still evaluates `x[j] * a[..]`, which yields -0.0 for a
            // negative multiplier where the guarded version would leave
            // +0.0 in place.
            if incx == 1 {
                // Unit-stride fast path: the referenced band of column j is
                // contiguous, so the inner update is an element-wise AXPY into
                // the head of x (bit-exact).
                let ldau = lda.unsigned_abs() as usize;
                let ku = k.unsigned_abs() as usize;
                let a_data = a.get_data();
                let x_data = x.get_data_mut();
                for j in 1..=n {
                    let jj = (j - 1).unsigned_abs() as usize;
                    let temp = x_data[jj];
                    let l = k_plus_1 - j;
                    let istart = 1.max(j - k);
                    let cnt = (j - istart).unsigned_abs() as usize;
                    let off_idx = (istart - 1).unsigned_abs() as usize;
                    let a_off = jj * ldau + (l + istart - 1).unsigned_abs() as usize;
                    let (x_head, x_rest) = x_data.split_at_mut(jj);
                    for (xi, &ai) in x_head[off_idx..off_idx + cnt]
                        .iter_mut()
                        .zip(&a_data[a_off..a_off + cnt])
                    {
                        *xi += temp * ai;
                    }
                    if nounit {
                        x_rest[0] *= a_data[jj * ldau + ku];
                    }
                }
            } else {
                let mut jx = kx;
                for j in 1..=n {
                    let temp = x[jx];
                    let mut ix = kx;
                    let l = k_plus_1 - j;
                    for i in 1.max(j - k)..j {
                        x[ix] += temp * a[(l + i, j)];
                        ix += incx;
                    }
                    if nounit {
                        x[jx] *= a[(k_plus_1, j)];
                    }
                    jx += incx;
                    if j > k {
                        kx += incx;
                    }
                }
            }
        } else {
            if incx == 1 {
                // Lower band: AXPY into the tail of x. Diagonal hoisted before
                // the split (uses the pre-read `temp`, does not touch the tail).
                let ldau = lda.unsigned_abs() as usize;
                let a_data = a.get_data();
                let x_data = x.get_data_mut();
                for j in (1..=n).rev() {
                    let jj = (j - 1).unsigned_abs() as usize;
                    let temp = x_data[jj];
                    if nounit {
                        x_data[jj] *= a_data[jj * ldau];
                    }
                    let iend = n.min(j + k);
                    let cnt = (iend - j).unsigned_abs() as usize;
                    let a_off = jj * ldau + 1;
                    let (_, x_tail) = x_data.split_at_mut(jj + 1);
                    crate::blas::dots::axpy_add(
                        &mut x_tail[..cnt],
                        temp,
                        &a_data[a_off..a_off + cnt],
                    );
                }
            } else {
                kx += (n - 1) * incx;
                let mut jx = kx;
                for j in (1..=n).rev() {
                    let temp = x[jx];
                    let mut ix = kx;
                    let l = 1 - j;
                    for i in (j + 1..=n.min(j + k)).rev() {
                        x[ix] += temp * a[(l + i, j)];
                        ix -= incx;
                    }
                    if nounit {
                        x[jx] *= a[(1, j)];
                    }
                    jx -= incx;
                    if (n - j) >= k {
                        kx -= incx;
                    }
                }
            }
        }
    } else {
        // TRANS = 'T' transposes; TRANS = 'C' conjugate-transposes. For real
        // element types conjugation is the identity, so the two coincide.
        let noconj = trans == Trans::Transpose;
        let ca = |v: N| if noconj { v } else { v.conjugate() };

        if uplo == Uplo::Upper {
            let k_plus_1 = k + 1;
            if incx == 1 {
                for j in (1..=n).rev() {
                    let mut temp = x[j];
                    let l = k_plus_1 - j;
                    if nounit {
                        temp *= ca(a[(k_plus_1, j)]);
                    }
                    for i in (1.max(j - k)..j).rev() {
                        temp += ca(a[(l + i, j)]) * x[i];
                    }
                    x[j] = temp;
                }
            } else {
                kx += (n - 1) * incx;
                let mut jx = kx;
                for j in (1..=n).rev() {
                    let mut temp = x[jx];
                    kx -= incx;
                    let mut ix = kx;
                    let l = k_plus_1 - j;
                    if nounit {
                        temp *= ca(a[(k_plus_1, j)]);
                    }
                    for i in (1.max(j - k)..j).rev() {
                        temp += ca(a[(l + i, j)]) * x[ix];
                        ix -= incx;
                    }
                    x[jx] = temp;
                    jx -= incx;
                }
            }
        } else {
            if incx == 1 {
                for j in 1..=n {
                    let mut temp = x[j];
                    let l = 1 - j;
                    if nounit {
                        temp *= ca(a[(1, j)]);
                    }
                    for i in j + 1..=n.min(j + k) {
                        temp += ca(a[(l + i, j)]) * x[i];
                    }
                    x[j] = temp;
                }
            } else {
                let mut jx = kx;
                for j in 1..=n {
                    let mut temp = x[jx];
                    kx += incx;
                    let mut ix = kx;
                    let l = 1 - j;
                    if nounit {
                        temp *= ca(a[(1, j)]);
                    }
                    for i in j + 1..=n.min(j + k) {
                        temp += ca(a[(l + i, j)]) * x[ix];
                        ix += incx;
                    }
                    x[jx] = temp;
                    jx += incx;
                }
            }
        }
    }

    Ok(())
}
