//! Applies an elementary row/column permutation to a symmetric matrix.
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! `syswapr` interchanges rows `i1`/`i2` and columns `i1`/`i2` of the
//! `n`-by-`n` symmetric matrix `A` (stored in the triangle `uplo`
//! selects), keeping the result symmetric and still stored in only that
//! triangle. Used by the rook-pivoting symmetric solvers to apply a
//! pivot interchange in place. See [`crate::heswapr`] for the Hermitian
//! counterpart (which additionally conjugates the swapped off-diagonal
//! entries).
//!
//! # Arguments
//! - `uplo`: Which triangle of `A` is stored - `Uplo::Upper` or
//!   `Uplo::Lower`.
//! - `n`: The order of `A`. `n >= 0`.
//! - `a`: The `n`-by-`n` matrix (mutable), referenced only in the
//!   triangle `uplo` selects. On exit, rows/columns `i1`/`i2` swapped.
//! - `lda`: Leading dimension of `A`; carried by the array's shape and
//!   kept in the signature to mirror the reference (see
//!   [`crate::ilalr`]'s equivalent note).
//! - `i1`, `i2`: The indices to swap. The reference assumes `i1 <= i2`
//!   (it never validates this, and neither does this port).
//!
//! # Note
//! Every swap here is written out directly against `A`'s own storage
//! rather than calling the public [`crate::blas::swap`] family, for the
//! same reason documented on [`crate::getf2`]: the operands are
//! rows/columns of the very array being updated, which the `swap`
//! family's two-distinct-array signature can't express. This function is
//! part of the LAPACK library.

use fortran_array::prelude::*;

use crate::options::Uplo;

/// Real Single Precision implementation of `syswapr`
pub fn ssyswapr(uplo: Uplo, n: i32, a: &mut FortranArray<f32>, lda: i32, i1: i32, i2: i32) {
    syswapr(uplo, n, a, lda, i1, i2);
}

/// Real Double Precision implementation of `syswapr`
pub fn dsyswapr(uplo: Uplo, n: i32, a: &mut FortranArray<f64>, lda: i32, i1: i32, i2: i32) {
    syswapr(uplo, n, a, lda, i1, i2);
}

/// Complex Single Precision implementation of `syswapr`
pub fn csyswapr(
    uplo: Uplo,
    n: i32,
    a: &mut FortranArray<num_core::complex::Complex<f32>>,
    lda: i32,
    i1: i32,
    i2: i32,
) {
    syswapr(uplo, n, a, lda, i1, i2);
}

/// Complex Double Precision implementation of `syswapr`
pub fn zsyswapr(
    uplo: Uplo,
    n: i32,
    a: &mut FortranArray<num_core::complex::Complex<f64>>,
    lda: i32,
    i1: i32,
    i2: i32,
) {
    syswapr(uplo, n, a, lda, i1, i2);
}

fn syswapr<N: Number>(uplo: Uplo, n: i32, a: &mut FortranArray<N>, _lda: i32, i1: i32, i2: i32) {
    let count = i2 - i1 - 1;
    match uplo {
        Uplo::Upper => {
            // Swap column i1 and i2, rows 1..i1-1.
            for k in 1..i1 {
                let tmp = a[(k, i1)];
                a[(k, i1)] = a[(k, i2)];
                a[(k, i2)] = tmp;
            }
            // Swap A(i1,i1) and A(i2,i2).
            let tmp = a[(i1, i1)];
            a[(i1, i1)] = a[(i2, i2)];
            a[(i2, i2)] = tmp;
            // Swap row i1 (columns i1+1..i2-1) with column i2 (rows i1+1..i2-1).
            for k in 0..count {
                let (r, c) = (i1 + 1 + k, i1 + 1 + k);
                let tmp = a[(i1, c)];
                a[(i1, c)] = a[(r, i2)];
                a[(r, i2)] = tmp;
            }
            // Swap row i1 and i2, columns i2+1..n.
            for c in (i2 + 1)..=n {
                let tmp = a[(i1, c)];
                a[(i1, c)] = a[(i2, c)];
                a[(i2, c)] = tmp;
            }
        }
        Uplo::Lower => {
            // Swap row i1 and i2, columns 1..i1-1.
            for k in 1..i1 {
                let tmp = a[(i1, k)];
                a[(i1, k)] = a[(i2, k)];
                a[(i2, k)] = tmp;
            }
            // Swap A(i1,i1) and A(i2,i2).
            let tmp = a[(i1, i1)];
            a[(i1, i1)] = a[(i2, i2)];
            a[(i2, i2)] = tmp;
            // Swap column i1 (rows i1+1..i2-1) with row i2 (columns i1+1..i2-1).
            for k in 0..count {
                let (r, c) = (i1 + 1 + k, i1 + 1 + k);
                let tmp = a[(r, i1)];
                a[(r, i1)] = a[(i2, c)];
                a[(i2, c)] = tmp;
            }
            // Swap column i1 and i2, rows i2+1..n.
            for r in (i2 + 1)..=n {
                let tmp = a[(r, i1)];
                a[(r, i1)] = a[(r, i2)];
                a[(r, i2)] = tmp;
            }
        }
    }
}
