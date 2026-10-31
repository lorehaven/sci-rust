//! Computes the Cholesky factorization of a positive definite matrix
//! (blocked).
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! `potrf` computes the Cholesky factorization of a real symmetric (complex
//! Hermitian) positive definite matrix `A`, `A = Uᴴ*U` or `A = L*Lᴴ`, using
//! the blocked algorithm (panels factored by [`crate::potrf2`]; when the block
//! size from `ilaenv` is not smaller than `n` it is a single `potrf2`).
//!
//! The real forms are `spotrf`/`dpotrf`; the complex ones `cpotrf`/`zpotrf`.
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
//! is not positive definite and the factorization could not be completed.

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

use crate::blas::gemm::gemm;
use crate::blas::trsm::trsm;
use crate::error::{LapackError, Result};
use crate::helpers::blocks::{block, put_block};
use crate::helpers::ops::rk;
use crate::ilaenv::ilaenv;
use crate::options::{Diag, Side, Trans, Uplo};
use crate::potrf2::{potrf2, potrf2_rec};

macro_rules! potrf_wrapper {
    ($(#[$doc:meta])* $name:ident, $t:ty, $herm:expr, $ilaname:literal) => {
        $(#[$doc])*
        ///
        /// # Errors
        ///
        /// See the module docs.
        pub fn $name(uplo: Uplo, n: i32, a: &mut FortranArray<$t>, lda: i32) -> Result<i32> {
            potrf(uplo, n, a, lda, $herm, $ilaname)
        }
    };
}

potrf_wrapper!(
    /// Real Single Precision implementation of potrf
    spotrf,
    f32,
    false,
    "SPOTRF"
);
potrf_wrapper!(
    /// Real Double Precision implementation of potrf
    dpotrf,
    f64,
    false,
    "DPOTRF"
);
potrf_wrapper!(
    /// Complex Single Precision implementation of potrf
    cpotrf,
    num_core::complex::Complex<f32>,
    true,
    "CPOTRF"
);
potrf_wrapper!(
    /// Complex Double Precision implementation of potrf
    zpotrf,
    num_core::complex::Complex<f64>,
    true,
    "ZPOTRF"
);

#[allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
fn potrf<T: Scalar + Number + core::ops::Neg<Output = T>>(
    uplo: Uplo,
    n: i32,
    a: &mut FortranArray<T>,
    lda: i32,
    herm: bool,
    ilaname: &str,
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
    if n == 0 {
        return Ok(0);
    }
    let upper = uplo == Uplo::Upper;
    let nb = ilaenv(1, ilaname, if upper { "U" } else { "L" }, n, -1, -1, -1);
    if nb <= 1 || nb >= n {
        return potrf2(uplo, n, a, lda, herm);
    }
    let ld = lda as usize;
    let data = a.get_data_mut();
    let (one, mone) = (T::one(), -T::one());
    let one_r = <T::Real as num_core::One>::one();
    let mone_r = -one_r;
    let mut j = 1;
    while j <= n {
        let jb = nb.min(n - j + 1);
        let (ju, jbu) = ((j - 1) as usize, jb as usize);
        let rest = (n - j - jb + 1) as usize;
        let jm1 = (j - 1) as usize;
        if upper {
            // A(1:j-1, j:j+jb-1) panel above the diagonal block.
            let offp = ju * ld;
            let panel = block(data, offp, ld, jm1, jbu);
            let offd = ju * ld + ju;
            let mut d = block(data, offd, ld, jbu, jbu);
            rk(
                herm,
                false,
                true,
                jb,
                j - 1,
                mone_r,
                &panel,
                (jm1 as i32).max(1),
                one_r,
                &mut d,
                jb,
            )?;
            put_block(data, offd, ld, jbu, jbu, &d);
            let info = potrf2_rec(true, jbu, data, offd, ld, herm);
            if info != 0 {
                return Ok(info + j - 1);
            }
            if j + jb <= n {
                let offr = (ju + jbu) * ld;
                let right = block(data, offr, ld, jm1, rest);
                let offt = offr + ju;
                let mut top = block(data, offt, ld, jbu, rest);
                gemm(
                    Trans::ConjugateTranspose,
                    Trans::NoTranspose,
                    jb,
                    rest as i32,
                    j - 1,
                    mone,
                    &panel,
                    (jm1 as i32).max(1),
                    &right,
                    (jm1 as i32).max(1),
                    one,
                    &mut top,
                    jb,
                )?;
                let d = block(data, offd, ld, jbu, jbu);
                trsm(
                    Side::Left,
                    Uplo::Upper,
                    Trans::ConjugateTranspose,
                    Diag::NonUnit,
                    jb,
                    rest as i32,
                    one,
                    &d,
                    jb,
                    &mut top,
                    jb,
                )?;
                put_block(data, offt, ld, jbu, rest, &top);
            }
        } else {
            let offp = ju;
            let panel = block(data, offp, ld, jbu, jm1);
            let offd = ju * ld + ju;
            let mut d = block(data, offd, ld, jbu, jbu);
            rk(
                herm,
                true,
                false,
                jb,
                j - 1,
                mone_r,
                &panel,
                jb,
                one_r,
                &mut d,
                jb,
            )?;
            put_block(data, offd, ld, jbu, jbu, &d);
            let info = potrf2_rec(false, jbu, data, offd, ld, herm);
            if info != 0 {
                return Ok(info + j - 1);
            }
            if j + jb <= n {
                let offb = ju + jbu;
                let below = block(data, offb, ld, rest, jm1);
                let offl = ju * ld + ju + jbu;
                let mut low = block(data, offl, ld, rest, jbu);
                gemm(
                    Trans::NoTranspose,
                    Trans::ConjugateTranspose,
                    rest as i32,
                    jb,
                    j - 1,
                    mone,
                    &below,
                    (rest as i32).max(1),
                    &panel,
                    jb,
                    one,
                    &mut low,
                    (rest as i32).max(1),
                )?;
                let d = block(data, offd, ld, jbu, jbu);
                trsm(
                    Side::Right,
                    Uplo::Lower,
                    Trans::ConjugateTranspose,
                    Diag::NonUnit,
                    rest as i32,
                    jb,
                    one,
                    &d,
                    jb,
                    &mut low,
                    (rest as i32).max(1),
                )?;
                put_block(data, offl, ld, rest, jbu, &low);
            }
        }
        j += nb;
    }
    Ok(0)
}
