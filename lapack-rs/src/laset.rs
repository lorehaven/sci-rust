//! Initialises a matrix to a constant diagonal and a constant off-diagonal.
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! `laset` sets the off-diagonal entries of an `m` by `n` matrix `A` to
//! `alpha` and the diagonal entries to `beta`:
//!
//! ```text
//! A(i, j) = alpha,  i != j
//! A(i, i) = beta
//! ```
//!
//! Which off-diagonal entries are touched depends on `uplo`:
//! - `Some(Uplo::Upper)` — only the strictly upper triangle.
//! - `Some(Uplo::Lower)` — only the strictly lower triangle.
//! - `None` — the whole matrix (the reference's "otherwise" case).
//!
//! The diagonal is always overwritten with `beta` last, regardless of `uplo`.
//!
//! # Arguments
//! - `uplo`: The part of `A` to fill with `alpha`. `None` means the full
//!   matrix, matching what [`Uplo::from_char`](crate::options::Uplo::from_char)
//!   returns for any character other than `'U'` or `'L'`.
//! - `m`: The number of rows of `A`. Must be `>= 0`.
//! - `n`: The number of columns of `A`. Must be `>= 0`.
//! - `alpha`: The value assigned to the off-diagonal entries.
//! - `beta`: The value assigned to the diagonal entries.
//! - `a`: The `m` by `n` matrix `A` (mutable), overwritten on exit.
//! - `lda`: Leading dimension of `A`; carried by the array's shape and kept in
//!   the signature to mirror the reference. The reference does not validate it.
//!
//! # Note
//! This function is part of the LAPACK library.

use fortran_array::prelude::*;

use crate::options::Uplo;

/// Real Single Precision implementation of laset
pub fn slaset(
    uplo: Option<Uplo>,
    m: i32,
    n: i32,
    alpha: f32,
    beta: f32,
    a: &mut impl AsMatMut<f32>,
    lda: i32,
) {
    laset(uplo, m, n, alpha, beta, a, lda);
}

/// Real Double Precision implementation of laset
pub fn dlaset(
    uplo: Option<Uplo>,
    m: i32,
    n: i32,
    alpha: f64,
    beta: f64,
    a: &mut impl AsMatMut<f64>,
    lda: i32,
) {
    laset(uplo, m, n, alpha, beta, a, lda);
}

/// Complex Single Precision implementation of laset
pub fn claset(
    uplo: Option<Uplo>,
    m: i32,
    n: i32,
    alpha: num_core::complex::Complex<f32>,
    beta: num_core::complex::Complex<f32>,
    a: &mut impl AsMatMut<num_core::complex::Complex<f32>>,
    lda: i32,
) {
    laset(uplo, m, n, alpha, beta, a, lda);
}

/// Complex Double Precision implementation of laset
pub fn zlaset(
    uplo: Option<Uplo>,
    m: i32,
    n: i32,
    alpha: num_core::complex::Complex<f64>,
    beta: num_core::complex::Complex<f64>,
    a: &mut impl AsMatMut<num_core::complex::Complex<f64>>,
    lda: i32,
) {
    laset(uplo, m, n, alpha, beta, a, lda);
}

fn laset<N: Number>(
    uplo: Option<Uplo>,
    m: i32,
    n: i32,
    alpha: N,
    beta: N,
    a: &mut impl AsMatMut<N>,
    lda: i32,
) {
    let a = &mut a.as_mat_mut();
    // Each column's referenced entries are contiguous, so `fill` (a vectorised
    // store) replaces the per-element indexing; the values written are unchanged.
    let mu = m.unsigned_abs() as usize;
    let ldu = lda.unsigned_abs() as usize;
    let data = a.get_data_mut();
    match uplo {
        // Strictly upper triangle: column j contributes rows 1..min(j-1, m).
        Some(Uplo::Upper) => {
            for j in 2..=n {
                let rows = (j - 1).min(m).unsigned_abs() as usize;
                let off = (j - 1).unsigned_abs() as usize * ldu;
                data[off..off + rows].fill(alpha);
            }
        }
        // Strictly lower triangle: column j contributes rows j+1..m.
        Some(Uplo::Lower) => {
            for j in 1..=m.min(n) {
                if m > j {
                    let off = (j - 1).unsigned_abs() as usize * ldu + j.unsigned_abs() as usize;
                    let len = (m - j).unsigned_abs() as usize;
                    data[off..off + len].fill(alpha);
                }
            }
        }
        // The full matrix.
        None => {
            for j in 1..=n {
                let off = (j - 1).unsigned_abs() as usize * ldu;
                data[off..off + mu].fill(alpha);
            }
        }
    }

    // The diagonal is set last in every case; entry (i,i) is at (i-1)*(lda+1).
    for i in 1..=m.min(n) {
        data[(i - 1).unsigned_abs() as usize * (ldu + 1)] = beta;
    }
}
