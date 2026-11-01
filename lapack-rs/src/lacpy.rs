//! Copies all or part of one matrix into another.
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! `lacpy` copies the `m` by `n` matrix `A` into `B`. Which entries are copied
//! depends on `uplo`:
//! - `Some(Uplo::Upper)` — the upper triangle and the diagonal.
//! - `Some(Uplo::Lower)` — the lower triangle and the diagonal.
//! - `None` — the whole matrix (the reference's "otherwise" case).
//!
//! Entries of `B` outside the copied region are left untouched.
//!
//! # Arguments
//! - `uplo`: The part of `A` to copy. `None` means the full matrix, matching
//!   what [`Uplo::from_char`](crate::options::Uplo::from_char) returns for any
//!   character other than `'U'` or `'L'`.
//! - `m`: The number of rows. Must be `>= 0`.
//! - `n`: The number of columns. Must be `>= 0`.
//! - `a`: The source `m` by `n` matrix `A`.
//! - `lda`: Leading dimension of `A`; carried by the array's shape and kept in
//!   the signature to mirror the reference. The reference does not validate it.
//! - `b`: The destination `m` by `n` matrix `B` (mutable). On exit its copied
//!   region equals `A`; the rest is unchanged.
//! - `ldb`: Leading dimension of `B`, as for `lda`.
//!
//! # Note
//! This function is part of the LAPACK library.

use fortran_array::prelude::*;

use crate::options::Uplo;

/// Real Single Precision implementation of lacpy
pub fn slacpy(
    uplo: Option<Uplo>,
    m: i32,
    n: i32,
    a: &impl AsMat<f32>,
    lda: i32,
    b: &mut impl AsMatMut<f32>,
    ldb: i32,
) {
    lacpy(uplo, m, n, a, lda, b, ldb);
}

/// Real Double Precision implementation of lacpy
pub fn dlacpy(
    uplo: Option<Uplo>,
    m: i32,
    n: i32,
    a: &impl AsMat<f64>,
    lda: i32,
    b: &mut impl AsMatMut<f64>,
    ldb: i32,
) {
    lacpy(uplo, m, n, a, lda, b, ldb);
}

/// Complex Single Precision implementation of lacpy
pub fn clacpy(
    uplo: Option<Uplo>,
    m: i32,
    n: i32,
    a: &impl AsMat<num_core::complex::Complex<f32>>,
    lda: i32,
    b: &mut impl AsMatMut<num_core::complex::Complex<f32>>,
    ldb: i32,
) {
    lacpy(uplo, m, n, a, lda, b, ldb);
}

/// Complex Double Precision implementation of lacpy
pub fn zlacpy(
    uplo: Option<Uplo>,
    m: i32,
    n: i32,
    a: &impl AsMat<num_core::complex::Complex<f64>>,
    lda: i32,
    b: &mut impl AsMatMut<num_core::complex::Complex<f64>>,
    ldb: i32,
) {
    lacpy(uplo, m, n, a, lda, b, ldb);
}

fn lacpy<N: Number>(
    uplo: Option<Uplo>,
    m: i32,
    n: i32,
    a: &impl AsMat<N>,
    lda: i32,
    b: &mut impl AsMatMut<N>,
    ldb: i32,
) {
    let (a, b) = (&a.as_mat(), &mut b.as_mat_mut());
    // Each column's referenced entries are contiguous in both matrices, so the
    // per-element indexing is replaced by `copy_from_slice` (a `memcpy`).
    // Distinct leading dimensions are handled by separate column offsets, so
    // padding rows outside the copied region stay untouched, as before.
    let mu = m.unsigned_abs() as usize;
    let ldau = lda.unsigned_abs() as usize;
    let ldbu = ldb.unsigned_abs() as usize;
    let a_data = a.get_data();
    let b_data = b.get_data_mut();
    match uplo {
        // Upper triangle including the diagonal: column j contributes rows
        // 1..min(j, m).
        Some(Uplo::Upper) => {
            for j in 1..=n {
                let rows = j.min(m).unsigned_abs() as usize;
                let ao = (j - 1).unsigned_abs() as usize * ldau;
                let bo = (j - 1).unsigned_abs() as usize * ldbu;
                b_data[bo..bo + rows].copy_from_slice(&a_data[ao..ao + rows]);
            }
        }
        // Lower triangle including the diagonal: column j contributes rows j..m.
        Some(Uplo::Lower) => {
            for j in 1..=m.min(n) {
                let start = (j - 1).unsigned_abs() as usize;
                let len = (m - j + 1).unsigned_abs() as usize;
                let ao = start * ldau + start;
                let bo = start * ldbu + start;
                b_data[bo..bo + len].copy_from_slice(&a_data[ao..ao + len]);
            }
        }
        // The full matrix.
        None => {
            for j in 1..=n {
                let ao = (j - 1).unsigned_abs() as usize * ldau;
                let bo = (j - 1).unsigned_abs() as usize * ldbu;
                b_data[bo..bo + mu].copy_from_slice(&a_data[ao..ao + mu]);
            }
        }
    }
}
