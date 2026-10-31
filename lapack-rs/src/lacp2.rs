//! Copies all or part of a real matrix into a complex matrix.
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! `lacp2` copies the `m` by `n` real matrix `A` into the complex matrix
//! `B` (each copied entry becomes `A(i,j) + 0i`). The real-into-complex
//! counterpart of [`crate::lacpy`], which copies within one element type;
//! `uplo` selects which part is copied exactly as it does there.
//!
//! # Arguments
//! - `uplo`: The part of `A` to copy. `None` means the full matrix, matching
//!   what [`Uplo::from_char`](crate::options::Uplo::from_char) returns for any
//!   character other than `'U'` or `'L'`.
//! - `m`: The number of rows. Must be `>= 0`.
//! - `n`: The number of columns. Must be `>= 0`.
//! - `a`: The source `m` by `n` real matrix `A`.
//! - `lda`: Leading dimension of `A`; carried by the array's shape and kept in
//!   the signature to mirror the reference (see [`crate::ilalr`]'s equivalent
//!   note).
//! - `b`: The destination `m` by `n` complex matrix `B` (mutable). On exit its
//!   copied region equals `A` (zero imaginary part); the rest is unchanged.
//! - `ldb`: Leading dimension of `B`, as for `lda`.
//!
//! # Note
//! This function is part of the LAPACK library.

use fortran_array::prelude::*;
use num_core::complex::Complex;

use crate::options::Uplo;

/// Complex Single Precision implementation of `lacp2`
pub fn clacp2(
    uplo: Option<Uplo>,
    m: i32,
    n: i32,
    a: &FortranArray<f32>,
    lda: i32,
    b: &mut FortranArray<Complex<f32>>,
    ldb: i32,
) {
    lacp2(uplo, m, n, a, lda, b, ldb);
}

/// Complex Double Precision implementation of `lacp2`
pub fn zlacp2(
    uplo: Option<Uplo>,
    m: i32,
    n: i32,
    a: &FortranArray<f64>,
    lda: i32,
    b: &mut FortranArray<Complex<f64>>,
    ldb: i32,
) {
    lacp2(uplo, m, n, a, lda, b, ldb);
}

fn lacp2<R: num_core::traits::Float + Number>(
    uplo: Option<Uplo>,
    m: i32,
    n: i32,
    a: &FortranArray<R>,
    _lda: i32,
    b: &mut FortranArray<Complex<R>>,
    _ldb: i32,
) {
    match uplo {
        Some(Uplo::Upper) => {
            for j in 1..=n {
                for i in 1..=j.min(m) {
                    b[(i, j)] = Complex::new(a[(i, j)], R::zero());
                }
            }
        }
        Some(Uplo::Lower) => {
            for j in 1..=n {
                for i in j..=m {
                    b[(i, j)] = Complex::new(a[(i, j)], R::zero());
                }
            }
        }
        None => {
            for j in 1..=n {
                for i in 1..=m {
                    b[(i, j)] = Complex::new(a[(i, j)], R::zero());
                }
            }
        }
    }
}
