//! Finds the index of the last non-zero row of a matrix.
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! `ilalr` returns the 1-based index of the last row of the `m` by `n` matrix
//! `A` that contains a non-zero entry. It is the row counterpart of
//! [`crate::ilalc`], used to trim trailing zero rows before a blocked
//! operation.
//!
//! The reference name encodes the precision: `ILASLR`/`ILADLR` for real,
//! `ILACLR`/`ILAZLR` for complex.
//!
//! # Arguments
//! - `m`: The number of rows of `A`.
//! - `n`: The number of columns of `A`.
//! - `a`: The `m` by `n` matrix `A`.
//! - `lda`: Leading dimension of `A`; carried by the array's shape and kept in
//!   the signature to mirror the reference.
//!
//! # Return value
//! The index of the last non-zero row, `0` if `m == 0` or if every row is
//! entirely zero.
//!
//! # Note
//! Unlike [`crate::ilalc`], a single column need not reach the bottom row, so
//! the routine walks up each column independently and takes the largest index
//! found across all of them. This function is part of the LAPACK library.

use fortran_array::prelude::*;

/// Real Single Precision implementation of ilalr
#[must_use]
pub fn ilaslr(m: i32, n: i32, a: &FortranArray<f32>, lda: i32) -> i32 {
    ilalr(m, n, a, lda)
}

/// Real Double Precision implementation of ilalr
#[must_use]
pub fn iladlr(m: i32, n: i32, a: &FortranArray<f64>, lda: i32) -> i32 {
    ilalr(m, n, a, lda)
}

/// Complex Single Precision implementation of ilalr
#[must_use]
pub fn ilaclr(m: i32, n: i32, a: &FortranArray<num_core::complex::Complex<f32>>, lda: i32) -> i32 {
    ilalr(m, n, a, lda)
}

/// Complex Double Precision implementation of ilalr
#[must_use]
pub fn ilazlr(m: i32, n: i32, a: &FortranArray<num_core::complex::Complex<f64>>, lda: i32) -> i32 {
    ilalr(m, n, a, lda)
}

#[allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
fn ilalr<N: Number>(m: i32, n: i32, a: &FortranArray<N>, _lda: i32) -> i32 {
    // the array's own leading dimension, as the indexing it replaces used
    let ld = a.get_shape().first().copied().unwrap_or(1);
    ilalr_s(m, n, a.get_data(), 0, ld as i32)
}

/// Slice-level `ilalr`: `A(1,1)` is `ad[ao]`.
#[allow(
    clippy::cast_sign_loss,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap
)]
pub(crate) fn ilalr_s<N: Number>(m: i32, n: i32, ad: &[N], ao: usize, lda: i32) -> i32 {
    let zero = N::zero();
    // An empty matrix has no non-zero row; the reference returns M (0).
    if m == 0 {
        return m;
    }
    let ld = lda.unsigned_abs() as usize;
    let mu = m.unsigned_abs() as usize;
    let at = |i: usize, j: i32| ad[ao + i + (j - 1) as usize * ld];
    // Fast path: if the last row has a non-zero corner it is the answer.
    if at(mu - 1, 1) != zero || at(mu - 1, n) != zero {
        return m;
    }
    // Otherwise walk up each column to its last non-zero row and take the
    // largest such index.
    let mut result = 0;
    for j in 1..=n {
        let col = &ad[ao + (j - 1) as usize * ld..][..mu];
        let i = col.iter().rposition(|x| *x != zero).map_or(0, |p| p + 1);
        result = result.max(i);
    }
    result as i32
}
