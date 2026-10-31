//! Applies an elementary row/column permutation to a Hermitian matrix.
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! `heswapr` interchanges rows `i1`/`i2` and columns `i1`/`i2` of the
//! `n`-by-`n` Hermitian matrix `A` (stored in the triangle `uplo`
//! selects), keeping the result Hermitian and still stored in only that
//! triangle. Same shape as [`crate::syswapr`], but every swapped
//! off-diagonal entry is conjugated to preserve `A(j,i) = conj(A(i,j))`,
//! including one extra fix-up swap has no partner for (the single stored
//! entry linking `i1` and `i2` themselves).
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
//! same reason documented on [`crate::getf2`]. This function is part of
//! the LAPACK library.

use fortran_array::prelude::*;
use num_core::complex::Complex;

use crate::options::Uplo;

/// Complex Single Precision implementation of `heswapr`
pub fn cheswapr(
    uplo: Uplo,
    n: i32,
    a: &mut FortranArray<Complex<f32>>,
    lda: i32,
    i1: i32,
    i2: i32,
) {
    heswapr(uplo, n, a, lda, i1, i2);
}

/// Complex Double Precision implementation of `heswapr`
pub fn zheswapr(
    uplo: Uplo,
    n: i32,
    a: &mut FortranArray<Complex<f64>>,
    lda: i32,
    i1: i32,
    i2: i32,
) {
    heswapr(uplo, n, a, lda, i1, i2);
}

fn heswapr<R: num_core::traits::Float + Number>(
    uplo: Uplo,
    n: i32,
    a: &mut FortranArray<Complex<R>>,
    _lda: i32,
    i1: i32,
    i2: i32,
) {
    let count = i2 - i1 - 1;
    match uplo {
        Uplo::Upper => {
            for k in 1..i1 {
                let tmp = a[(k, i1)];
                a[(k, i1)] = a[(k, i2)];
                a[(k, i2)] = tmp;
            }
            let tmp = a[(i1, i1)];
            a[(i1, i1)] = a[(i2, i2)];
            a[(i2, i2)] = tmp;

            for k in 1..=count {
                let tmp = a[(i1, i1 + k)];
                a[(i1, i1 + k)] = a[(i1 + k, i2)].conj();
                a[(i1 + k, i2)] = tmp.conj();
            }
            a[(i1, i2)] = a[(i1, i2)].conj();

            for c in (i2 + 1)..=n {
                let tmp = a[(i1, c)];
                a[(i1, c)] = a[(i2, c)];
                a[(i2, c)] = tmp;
            }
        }
        Uplo::Lower => {
            for k in 1..i1 {
                let tmp = a[(i1, k)];
                a[(i1, k)] = a[(i2, k)];
                a[(i2, k)] = tmp;
            }
            let tmp = a[(i1, i1)];
            a[(i1, i1)] = a[(i2, i2)];
            a[(i2, i2)] = tmp;

            for k in 1..=count {
                let tmp = a[(i1 + k, i1)];
                a[(i1 + k, i1)] = a[(i2, i1 + k)].conj();
                a[(i2, i1 + k)] = tmp.conj();
            }
            a[(i2, i1)] = a[(i2, i1)].conj();

            for r in (i2 + 1)..=n {
                let tmp = a[(r, i1)];
                a[(r, i1)] = a[(r, i2)];
                a[(r, i2)] = tmp;
            }
        }
    }
}
