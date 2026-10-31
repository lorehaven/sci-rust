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
pub fn ilaclc(m: i32, n: i32, a: &FortranArray<num_core::complex::Complex<f32>>, lda: i32) -> i32 {
    ilalc(m, n, a, lda)
}

/// Complex Double Precision implementation of ilalc
#[must_use]
pub fn ilazlc(m: i32, n: i32, a: &FortranArray<num_core::complex::Complex<f64>>, lda: i32) -> i32 {
    ilalc(m, n, a, lda)
}

#[allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
fn ilalc<N: Number>(m: i32, n: i32, a: &FortranArray<N>, _lda: i32) -> i32 {
    // the array's own leading dimension, as the indexing it replaces used
    let ld = a.get_shape().first().copied().unwrap_or(1);
    ilalc_s(m, n, a.get_data(), 0, ld as i32)
}

/// Slice-level `ilalc`: `A(1,1)` is `ad[ao]`.
#[allow(
    clippy::cast_sign_loss,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap
)]
pub(crate) fn ilalc_s<N: Number>(m: i32, n: i32, ad: &[N], ao: usize, lda: i32) -> i32 {
    let zero = N::zero();
    // An empty matrix has no non-zero column; the reference returns N (0).
    if n == 0 {
        return n;
    }
    let ld = lda.unsigned_abs() as usize;
    let mu = m.unsigned_abs() as usize;
    let col = |j: i32| &ad[ao + (j - 1) as usize * ld..];
    // Fast path: if the last column has a non-zero corner it is the answer.
    let last = col(n);
    if last[0] != zero || last[mu - 1] != zero {
        return n;
    }
    // Otherwise scan columns from the right; the first with any non-zero wins.
    // If none is found the loop falls through to 0, matching the reference's
    // exhausted DO-loop counter.
    for j in (1..=n).rev() {
        if col(j)[..mu].iter().any(|x| *x != zero) {
            return j;
        }
    }
    0
}
