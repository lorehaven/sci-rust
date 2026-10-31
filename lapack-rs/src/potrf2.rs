//! Computes the Cholesky factorization of a positive definite matrix using
//! the recursive algorithm.
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! `potrf2` computes the Cholesky factorization of a real symmetric (complex
//! Hermitian) positive definite matrix `A`, `A = Uᴴ*U` or `A = L*Lᴴ`, by
//! splitting `A` into `[A11 A12; A21 A22]` with `n1 = n/2` and recursing on
//! `A11` and the Schur complement `A22 - A12ᴴ*A12`.
//!
//! The real forms are `spotrf2`/`dpotrf2`; the complex ones `cpotrf2`/`zpotrf2`.
//!
//! # Arguments
//! - `uplo`: Which triangle of `A` is stored (and which factor is produced).
//! - `n`: The order of `A`.
//! - `a`: `[in,out]` the matrix; on exit the factor `U` or `L`.
//! - `lda`: Leading dimension of `A`, `>= max(1, n)`.
//!
//! # Errors
//! Validates `n` (2) and `lda` (4).
//!
//! # Returns
//! `Ok(0)` on success; `Ok(k)` with `k > 0` if the leading minor of order `k`
//! is not positive definite.

#![allow(
    clippy::branches_sharing_code,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::explicit_counter_loop,
    clippy::missing_const_for_fn,
    clippy::missing_panics_doc,
    clippy::needless_pass_by_ref_mut,
    clippy::too_long_first_doc_paragraph,
    clippy::too_many_arguments,
    clippy::type_complexity
)]

use fortran_array::prelude::*;
use num_core::Float;

use crate::blas::trsm::trsm;
use crate::error::{LapackError, Result};
use crate::helpers::ops::rk;
use crate::options::{Diag, Side, Trans, Uplo};

macro_rules! potrf2_wrapper {
    ($(#[$doc:meta])* $name:ident, $t:ty, $herm:expr) => {
        $(#[$doc])*
        ///
        /// # Errors
        ///
        /// See the module docs.
        pub fn $name(uplo: Uplo, n: i32, a: &mut FortranArray<$t>, lda: i32) -> Result<i32> {
            potrf2(uplo, n, a, lda, $herm)
        }
    };
}

potrf2_wrapper!(
    /// Real Single Precision implementation of potrf2
    spotrf2,
    f32,
    false
);
potrf2_wrapper!(
    /// Real Double Precision implementation of potrf2
    dpotrf2,
    f64,
    false
);
potrf2_wrapper!(
    /// Complex Single Precision implementation of potrf2
    cpotrf2,
    num_core::complex::Complex<f32>,
    true
);
potrf2_wrapper!(
    /// Complex Double Precision implementation of potrf2
    zpotrf2,
    num_core::complex::Complex<f64>,
    true
);

pub(crate) fn potrf2<T: Scalar + Number>(
    uplo: Uplo,
    n: i32,
    a: &mut FortranArray<T>,
    lda: i32,
    herm: bool,
) -> Result<i32> {
    if n < 0 {
        return Err(LapackError::invalid_argument(2, "N must be non-negative"));
    }
    if lda < 1.max(n) {
        return Err(LapackError::invalid_argument(
            4,
            "LDA must be at least max(1, N)",
        ));
    }
    Ok(potrf2_rec(
        uplo == Uplo::Upper,
        n as usize,
        a.get_data_mut(),
        0,
        lda as usize,
        herm,
    ))
}

/// The recursion, on the sub-matrix of `data` starting at `off`.
#[allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
pub(crate) fn potrf2_rec<T: Scalar + Number>(
    upper: bool,
    n: usize,
    data: &mut [T],
    off: usize,
    ld: usize,
    herm: bool,
) -> i32 {
    if n == 0 {
        return 0;
    }
    if n == 1 {
        let ajj = data[off].real_part();
        if ajj <= <T::Real as num_core::Zero>::zero() || ajj.is_nan() {
            return 1;
        }
        data[off] = T::from_real(ajj.sqrt());
        return 0;
    }
    let n1 = n / 2;
    let n2 = n - n1;
    let iinfo = potrf2_rec(upper, n1, data, off, ld, herm);
    if iinfo != 0 {
        return iinfo;
    }
    let one = T::one();
    let mone_r = -<T::Real as num_core::One>::one();
    let one_r = <T::Real as num_core::One>::one();
    let (n1i, n2i, ldi) = (n1 as i32, n2 as i32, ld as i32);
    // The sub-matrices are views of `data`: the column split hands out the
    // leading block and the trailing columns as two disjoint borrows. Blocks
    // that share columns interleave in memory, so the one that is only read
    // is copied (the smaller one).
    let (left, right) = data[off..].split_at_mut(n1 * ld);
    if upper {
        let a11 = MatRef::new(left, ld, n1, n1);
        let mut a12 = MatMut::new(right, ld, n1, n2);
        trsm(
            Side::Left,
            Uplo::Upper,
            Trans::ConjugateTranspose,
            Diag::NonUnit,
            n1i,
            n2i,
            one,
            &a11,
            ldi,
            &mut a12,
            ldi,
        )
        .expect("valid dimensions");
        let a12_copy = a12.as_ref().to_array();
        let mut a22 = MatMut::new(&mut right[n1..], ld, n2, n2);
        rk(
            herm, false, true, n2i, n1i, mone_r, &a12_copy, n1i, one_r, &mut a22, ldi,
        )
        .expect("valid dimensions");
        let iinfo = potrf2_rec(upper, n2, data, off + n1 * ld + n1, ld, herm);
        if iinfo != 0 {
            return iinfo + n1i;
        }
    } else {
        let a11 = MatRef::new(left, ld, n1, n1).to_array();
        let mut a21 = MatMut::new(&mut left[n1..], ld, n2, n1);
        trsm(
            Side::Right,
            Uplo::Lower,
            Trans::ConjugateTranspose,
            Diag::NonUnit,
            n2i,
            n1i,
            one,
            &a11,
            n1i,
            &mut a21,
            ldi,
        )
        .expect("valid dimensions");
        let mut a22 = MatMut::new(&mut right[n1..], ld, n2, n2);
        rk(
            herm, true, false, n2i, n1i, mone_r, &a21, ldi, one_r, &mut a22, ldi,
        )
        .expect("valid dimensions");
        let iinfo = potrf2_rec(upper, n2, data, off + n1 * ld + n1, ld, herm);
        if iinfo != 0 {
            return iinfo + n1i;
        }
    }
    0
}
