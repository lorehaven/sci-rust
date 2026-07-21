//! Finds the index of the last non-zero column of a matrix.
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! `ilalc` returns the 1-based index of the last column of the `m` by `n`
//! matrix `A` that contains a non-zero entry. It is used throughout LAPACK to
//! trim trailing zero columns before a blocked operation.
//!
//! The reference name encodes the precision: `ILASLC`/`ILADLC` for real,
//! `ILACLC`/`ILAZLC` for complex.
//!
//! # Arguments
//! - `m`: The number of rows of `A`.
//! - `n`: The number of columns of `A`.
//! - `a`: The `m` by `n` matrix `A`.
//! - `lda`: Leading dimension of `A`; carried by the array's shape and kept in
//!   the signature to mirror the reference.
//!
//! # Return value
//! The index of the last non-zero column, `0` if `n == 0` or if every column is
//! entirely zero.
//!
//! # Note
//! The reference fast-paths the common case where the last column is already
//! non-zero (checking only its first and last entries) before scanning; that
//! shortcut changes nothing about the result and is reproduced here. This
//! function is part of the LAPACK library.

use fortran_array::prelude::*;

/// Real Single Precision implementation of ilalc
#[must_use]
pub fn ilaslc(m: i32, n: i32, a: &FortranArray<f32>, lda: i32) -> i32 {
    ilalc(m, n, a, lda)
}

/// Real Double Precision implementation of ilalc
#[must_use]
pub fn iladlc(m: i32, n: i32, a: &FortranArray<f64>, lda: i32) -> i32 {
    ilalc(m, n, a, lda)
}

/// Complex Single Precision implementation of ilalc
#[must_use]
pub fn ilaclc(m: i32, n: i32, a: &FortranArray<num::complex::Complex<f32>>, lda: i32) -> i32 {
    ilalc(m, n, a, lda)
}

/// Complex Double Precision implementation of ilalc
#[must_use]
pub fn ilazlc(m: i32, n: i32, a: &FortranArray<num::complex::Complex<f64>>, lda: i32) -> i32 {
    ilalc(m, n, a, lda)
}

fn ilalc<N: Number>(m: i32, n: i32, a: &FortranArray<N>, _lda: i32) -> i32 {
    let zero = N::zero();
    // An empty matrix has no non-zero column; the reference returns N (0).
    if n == 0 {
        return n;
    }
    // Fast path: if the last column has a non-zero corner it is the answer.
    if a[(1, n)] != zero || a[(m, n)] != zero {
        return n;
    }
    // Otherwise scan columns from the right; the first with any non-zero wins.
    // If none is found the loop falls through to 0, matching the reference's
    // exhausted DO-loop counter.
    for col in (1..=n).rev() {
        for i in 1..=m {
            if a[(i, col)] != zero {
                return col;
            }
        }
    }
    0
}
