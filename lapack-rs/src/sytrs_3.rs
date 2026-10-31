//! Solves with the rk Bunch-Kaufman: `sytrs_3`.
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! Solves `A·X = B` with `A = P·U·D·Uᵀ·Pᵀ` or `A = P·L·D·Lᵀ·Pᵀ` (`Uᴴ`, `Lᴴ`
//! for `hetrs_3`) computed by `sytrf_rk` / `hetrf_rk`, whose
//! block-diagonal factor keeps its off-diagonal entries in `e`.
//!
//! # Arguments
//! - `uplo`, `n`, `nrhs`: Which factor and the sizes.
//! - `a`, `lda`, `e`: The factors and the off-diagonal part of `D`.
//! - `ipiv`: The pivot details.
//! - `b`, `ldb`: The right hand sides; overwritten by the solution.
//!
//! # Errors
//! Validates `n` (2), `nrhs` (3), `lda` (5) and `ldb` (9).

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::similar_names,
    clippy::many_single_char_names
)]

use fortran_array::prelude::*;
use num_core::complex::Complex;

use crate::blas::trsm::trsm;
use crate::error::{LapackError, Result};
use crate::helpers::blocks::{blk, put_block};
use crate::options::{Diag, Side, Trans, Uplo};
use crate::pttrf::PtElem;

macro_rules! sytrs_3_wrapper {
    ($(#[$doc:meta])* $name:ident, $t:ty, $herm:expr) => {
        $(#[$doc])*
        ///
        /// # Errors
        ///
        /// See the module docs.
        pub fn $name(
            uplo: Uplo, n: i32, nrhs: i32, a: &FortranArray<$t>, lda: i32, e: &FortranArray<$t>,
            ipiv: &FortranArray<i32>, b: &mut FortranArray<$t>, ldb: i32,
        ) -> Result<()> {
            if n < 0 {
                return Err(LapackError::invalid_argument(2, "N must be non-negative"));
            } else if nrhs < 0 {
                return Err(LapackError::invalid_argument(3, "NRHS must be non-negative"));
            } else if lda < 1.max(n) {
                return Err(LapackError::invalid_argument(5, "LDA must be at least max(1, N)"));
            } else if ldb < 1.max(n) {
                return Err(LapackError::invalid_argument(9, "LDB must be at least max(1, N)"));
            }
            sytrs_3::<$t>(
                $herm, uplo, n as usize, nrhs as usize, a.get_data(), lda as usize, e.get_data(),
                ipiv.get_data(), b.get_data_mut(), ldb as usize,
            )
        }
    };
}

sytrs_3_wrapper!(
    /// Real Single Precision implementation of `sytrs_3`
    ssytrs_3,
    f32,
    false
);
sytrs_3_wrapper!(
    /// Real Double Precision implementation of `sytrs_3`
    dsytrs_3,
    f64,
    false
);
sytrs_3_wrapper!(
    /// Complex Single Precision implementation of `sytrs_3` (symmetric)
    csytrs_3,
    Complex<f32>,
    false
);
sytrs_3_wrapper!(
    /// Complex Double Precision implementation of `sytrs_3` (symmetric)
    zsytrs_3,
    Complex<f64>,
    false
);
sytrs_3_wrapper!(
    /// Complex Single Precision implementation of `hetrs_3` (Hermitian)
    chetrs_3,
    Complex<f32>,
    true
);
sytrs_3_wrapper!(
    /// Complex Double Precision implementation of `hetrs_3` (Hermitian)
    zhetrs_3,
    Complex<f64>,
    true
);

pub(crate) fn sytrs_3<T: PtElem>(
    herm: bool,
    uplo: Uplo,
    n: usize,
    nrhs: usize,
    a: &[T],
    lda: usize,
    e: &[T],
    ipiv: &[i32],
    b: &mut [T],
    ldb: usize,
) -> Result<()> {
    if n == 0 || nrhs == 0 {
        return Ok(());
    }
    let one = T::one();
    let upper = uplo == Uplo::Upper;
    let cj = |z: T| if herm { z.conjugate() } else { z };
    let swap_rows = |b: &mut [T], k: usize| {
        let kp = ipiv[k - 1].unsigned_abs() as usize;
        if kp != k {
            for c in 0..nrhs {
                b.swap((k - 1) + c * ldb, (kp - 1) + c * ldb);
            }
        }
    };
    let solve_unit = |b: &mut [T], trans: Trans| -> Result<()> {
        let (am, ldam) = blk(a, 0, lda, n, n);
        let (mut bm, ldbm) = blk(b, 0, ldb, n, nrhs);
        trsm(
            Side::Left,
            uplo,
            trans,
            Diag::Unit,
            n as i32,
            nrhs as i32,
            one,
            &am,
            ldam,
            &mut bm,
            ldbm,
        )?;
        put_block(b, 0, ldb, n, nrhs, &bm);
        Ok(())
    };
    let scale_row = |b: &mut [T], i: usize| {
        let aii = a[(i - 1) + (i - 1) * lda];
        if herm {
            let s = <T::Real as num_core::One>::one() / aii.real_part();
            for c in 0..nrhs {
                b[(i - 1) + c * ldb] = b[(i - 1) + c * ldb].scale_real(s);
            }
        } else {
            let r = one.fortran_div(aii);
            for c in 0..nrhs {
                b[(i - 1) + c * ldb] = r * b[(i - 1) + c * ldb];
            }
        }
    };
    let ra = |i: usize, j: usize| a[(i - 1) + (j - 1) * lda];
    let back = if herm {
        Trans::ConjugateTranspose
    } else {
        Trans::Transpose
    };
    if upper {
        for k in (1..=n).rev() {
            swap_rows(b, k);
        }
        solve_unit(b, Trans::NoTranspose)?;
        let mut i = n;
        while i >= 1 {
            if ipiv[i - 1] > 0 {
                scale_row(b, i);
            } else if i > 1 {
                let akm1k = e[i - 1];
                let akm1 = ra(i - 1, i - 1).fortran_div(akm1k);
                let ak = ra(i, i).fortran_div(cj(akm1k));
                let denom = akm1 * ak - one;
                for j in 0..nrhs {
                    let (i1, i2) = ((i - 2) + j * ldb, (i - 1) + j * ldb);
                    let bkm1 = b[i1].fortran_div(akm1k);
                    let bk = b[i2].fortran_div(cj(akm1k));
                    b[i1] = (ak * bkm1 - bk).fortran_div(denom);
                    b[i2] = (akm1 * bk - bkm1).fortran_div(denom);
                }
                i -= 1;
            }
            if i <= 1 {
                break;
            }
            i -= 1;
        }
        solve_unit(b, back)?;
        for k in 1..=n {
            swap_rows(b, k);
        }
    } else {
        for k in 1..=n {
            swap_rows(b, k);
        }
        solve_unit(b, Trans::NoTranspose)?;
        let mut i = 1;
        while i <= n {
            if ipiv[i - 1] > 0 {
                scale_row(b, i);
            } else if i < n {
                let akm1k = e[i - 1];
                let akm1 = ra(i, i).fortran_div(cj(akm1k));
                let ak = ra(i + 1, i + 1).fortran_div(akm1k);
                let denom = akm1 * ak - one;
                for j in 0..nrhs {
                    let (i1, i2) = ((i - 1) + j * ldb, i + j * ldb);
                    let bkm1 = b[i1].fortran_div(cj(akm1k));
                    let bk = b[i2].fortran_div(akm1k);
                    b[i1] = (ak * bkm1 - bk).fortran_div(denom);
                    b[i2] = (akm1 * bk - bkm1).fortran_div(denom);
                }
                i += 1;
            }
            i += 1;
        }
        solve_unit(b, back)?;
        for k in (1..=n).rev() {
            swap_rows(b, k);
        }
    }
    Ok(())
}
