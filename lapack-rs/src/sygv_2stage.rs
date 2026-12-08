//! Generalized symmetric-definite eigenvalues, two-stage: `sygv_2stage`.
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! Computes the eigenvalues of `A x = λ B x`, `A B x = λ x` or `B A x = λ x`
//! (`A` symmetric/Hermitian, `B` positive definite) by reducing to a standard
//! problem (`potrf`, `sygst`) and calling [`crate::syev_2stage`]. As in the
//! reference only `jobz = NoVectors` is supported.
//!
//! # Arguments
//! See the reference documentation. `lwork` is `work.len()`;
//! `*_work_size` gives the minimal length.
//!
//! # Errors
//! Validates `itype` (1), `jobz` (2), `n` (4), `lda` (6), `ldb` (8) and
//! `lwork` (11).
//!
//! # Returns
//! `Ok(0)` on success; `Ok(i)`, `0 < i <= n`, if the eigenvalue iteration
//! failed; `Ok(n + i)` if the leading minor of order `i` of `B` is not
//! positive definite.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::too_many_arguments
)]

use fortran_array::prelude::*;
use num_core::complex::Complex;

use crate::error::{LapackError, Result};
use crate::helpers::blocks::vector;
use crate::ilaenv2stage::ilaenv2stage;
use crate::options::{EigJob, Uplo};
use crate::potrf::{cpotrf, dpotrf, spotrf, zpotrf};
use crate::roundup_lwork::sroundup_lwork;
use crate::syev_2stage::{cheev_2stage, dsyev_2stage, ssyev_2stage, zheev_2stage};
use crate::sygst::{chegst, dsygst, ssygst, zhegst};

macro_rules! sygv_2stage_fn {
    ($(#[$doc:meta])* $name:ident, $size:ident, $t:ty, $r:ty, $complex:expr, $nm:literal, $potrf:ident,
     $sygst:ident, $ru:expr, |$j:ident, $u:ident, $nn:ident, $aa:ident, $ll:ident, $ww:ident, $wk:ident, $rw:ident| $call:expr,
     [$($rwp:ident)?]) => {
        $(#[$doc])*
        ///
        /// # Errors
        ///
        /// See the module docs.
        #[allow(unused_variables)] // wrapper macro: some arguments are unused for the real/complex variants
        pub fn $name(
            itype: i32,
            jobz: EigJob,
            uplo: Uplo,
            n: i32,
            a: &mut FortranArray<$t>,
            lda: i32,
            b: &mut FortranArray<$t>,
            ldb: i32,
            w: &mut FortranArray<$r>,
            work: &mut FortranArray<$t>,
            $($rwp: &mut FortranArray<$r>,)?
        ) -> Result<i32> {
            let mut dummy = vector(&[<$r as num_core::Zero>::zero()]);
            let rwork: &mut FortranArray<$r> = &mut dummy;
            $(let rwork: &mut FortranArray<$r> = &mut *$rwp;)?
            let lwork = work.get_data().len() as i32;
            if !(1..=3).contains(&itype) {
                return Err(LapackError::invalid_argument(1, "ITYPE must be 1, 2 or 3"));
            } else if jobz != EigJob::NoVectors {
                return Err(LapackError::invalid_argument(2, "JOBZ must be 'N'"));
            } else if n < 0 {
                return Err(LapackError::invalid_argument(4, "N must be non-negative"));
            } else if lda < 1.max(n) {
                return Err(LapackError::invalid_argument(6, "LDA must be at least max(1, N)"));
            } else if ldb < 1.max(n) {
                return Err(LapackError::invalid_argument(8, "LDB must be at least max(1, N)"));
            }
            let lwmin = $size(n);
            let ru: fn(i32) -> $r = $ru;
            work.get_data_mut()[0] = <$t as Scalar>::from_real(ru(lwmin));
            if lwork < lwmin {
                return Err(LapackError::invalid_argument(11, "LWORK is too small"));
            }
            if n == 0 {
                return Ok(0);
            }
            let info = $potrf(uplo, n, b, ldb)?;
            if info != 0 {
                return Ok(n + info);
            }
            $sygst(itype, uplo, n, a, lda, b, ldb)?;
            let info = {
                let ($j, $u, $nn, $aa, $ll, $ww, $wk, $rw) = (jobz, uplo, n, &mut *a, lda, &mut *w, &mut *work, &mut *rwork);
                $call
            }?;
            work.get_data_mut()[0] = <$t as Scalar>::from_real(ru(lwmin));
            Ok(info)
        }

        /// The minimal workspace length.
        #[must_use]
        pub fn $size(n: i32) -> i32 {
            let j = "N";
            let kd = ilaenv2stage(1, $nm, j, n, -1, -1, -1);
            let ib = ilaenv2stage(2, $nm, j, n, kd, -1, -1);
            let lhtrd = ilaenv2stage(3, $nm, j, n, kd, ib, -1);
            let lwtrd = ilaenv2stage(4, $nm, j, n, kd, ib, -1);
            (if $complex { n } else { 2 * n }) + lhtrd + lwtrd
        }
    };
}

sygv_2stage_fn!(
    /// Real Single Precision implementation of `sygv_2stage`
    ssygv_2stage,
    ssygv_2stage_work_size,
    f32,
    f32,
    false,
    "SSYTRD_2STAGE",
    spotrf,
    ssygst,
    sroundup_lwork,
    |j, u, n, a, lda, w, wk, _rw| ssyev_2stage(j, u, n, a, lda, w, wk),
    []
);
sygv_2stage_fn!(
    /// Real Double Precision implementation of `sygv_2stage`
    dsygv_2stage,
    dsygv_2stage_work_size,
    f64,
    f64,
    false,
    "DSYTRD_2STAGE",
    dpotrf,
    dsygst,
    f64::from,
    |j, u, n, a, lda, w, wk, _rw| dsyev_2stage(j, u, n, a, lda, w, wk),
    []
);
sygv_2stage_fn!(
    /// Complex Single Precision implementation of `hegv_2stage`
    chegv_2stage,
    chegv_2stage_work_size,
    Complex<f32>,
    f32,
    true,
    "CHETRD_2STAGE",
    cpotrf,
    chegst,
    sroundup_lwork,
    |j, u, n, a, lda, w, wk, rw| cheev_2stage(j, u, n, a, lda, w, wk, rw),
    [rwork]
);
sygv_2stage_fn!(
    /// Complex Double Precision implementation of `hegv_2stage`
    zhegv_2stage,
    zhegv_2stage_work_size,
    Complex<f64>,
    f64,
    true,
    "ZHETRD_2STAGE",
    zpotrf,
    zhegst,
    f64::from,
    |j, u, n, a, lda, w, wk, rw| zheev_2stage(j, u, n, a, lda, w, wk, rw),
    [rwork]
);
