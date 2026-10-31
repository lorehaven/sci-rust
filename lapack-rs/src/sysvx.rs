//! Expert driver for symmetric (Hermitian) indefinite systems (`sysvx`,
//! `hesvx`).
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! `sysvx` optionally factors `A` with [`crate::sytrf`], estimates its
//! condition number, solves the system and refines the solution with error
//! bounds.
//!
//! # Arguments
//! - `fact`: [`Fact::NotFactored`] or [`Fact::Factored`] (`af`, `ipiv` hold
//!   the factors).
//! - `uplo`, `n`, `nrhs`, `a`, `lda`, `af`, `ldaf`, `ipiv`: The system.
//! - `b`, `ldb`, `x`, `ldx`: The right hand sides and the solution.
//! - `rcond`, `ferr`, `berr`: `[out]` the condition estimate and the bounds.
//! - `work` (at least `3n` real / `2n` complex), `iwork` (`n`, real) /
//!   `rwork` (`n`, complex).
//!
//! # Errors
//! Validates `fact` (1), `n` (3), `nrhs` (4), `lda` (6), `ldaf` (8), `ldb`
//! (11), `ldx` (13) and the length of `work` (18).
//!
//! # Returns
//! `Ok(info)`: `i` if `D(i,i)` is zero, `n + 1` if `rcond` is below machine
//! epsilon.

#![allow(
    clippy::needless_late_init,
    clippy::range_plus_one,
    clippy::branches_sharing_code,
    clippy::cast_lossless,
    clippy::if_same_then_else,
    clippy::useless_let_if_seq,
    clippy::cast_precision_loss,
    clippy::assign_op_pattern,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::float_cmp,
    clippy::if_not_else,
    clippy::manual_memcpy,
    clippy::needless_range_loop,
    clippy::ptr_arg,
    clippy::suboptimal_flops,
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::type_complexity,
    clippy::unnecessary_cast,
    clippy::similar_names,
    clippy::many_single_char_names
)]

use fortran_array::prelude::*;
use num_core::complex::Complex;

use crate::error::{LapackError, Result};
use crate::ilaenv::ilaenv;
use crate::lacpy::{clacpy, dlacpy, slacpy, zlacpy};
use crate::lamch::{MachineParam, dlamch, slamch};
use crate::lanhe::{clanhe, zlanhe};
use crate::lansy::{clansy, dlansy, slansy, zlansy};
use crate::options::{Fact, Norm, Uplo};
use crate::sycon::{checon, csycon, dsycon, ssycon, zhecon, zsycon};
use crate::syrfs::{cherfs, csyrfs, dsyrfs, ssyrfs, zherfs, zsyrfs};
use crate::sytrf::{chetrf, csytrf, dsytrf, ssytrf, zhetrf, zsytrf};
use crate::sytrs::{chetrs, csytrs, dsytrs, ssytrs, zhetrs, zsytrs};

macro_rules! sysvx_impl {
    ($(#[$doc:meta])* $name:ident, $t:ty, $r:ty, $sname:expr, $lwmin:expr, $trf:ident, $con:ident, $trs:ident,
     $rfs:ident, $lan:ident, $lacpy:ident, $lamch:ident, $work:ident, ($ex:ident : $ext:ty), $rw:ident,
     ($($ca:ident),*)) => {
        $(#[$doc])*
        ///
        /// # Errors
        ///
        /// See the module docs.
        pub fn $name(
            fact: Fact, uplo: Uplo, n: i32, nrhs: i32, a: &FortranArray<$t>, lda: i32, af: &mut FortranArray<$t>,
            ldaf: i32, ipiv: &mut FortranArray<i32>, b: &FortranArray<$t>, ldb: i32, x: &mut FortranArray<$t>,
            ldx: i32, rcond: &mut $r, ferr: &mut FortranArray<$r>, berr: &mut FortranArray<$r>,
            $work: &mut FortranArray<$t>, $ex: &mut FortranArray<$ext>,
        ) -> Result<i32> {
            let nofact = match fact {
                Fact::NotFactored => true,
                Fact::Factored => false,
                Fact::Equilibrate => {
                    return Err(LapackError::invalid_argument(1, "FACT must be Factored or NotFactored"));
                }
            };
            let bad = |pos, reason| Err(LapackError::invalid_argument(pos, reason));
            if n < 0 {
                return bad(3, "N must be non-negative");
            } else if nrhs < 0 {
                return bad(4, "NRHS must be non-negative");
            } else if lda < 1.max(n) {
                return bad(6, "LDA must be at least max(1, N)");
            } else if ldaf < 1.max(n) {
                return bad(8, "LDAF must be at least max(1, N)");
            } else if ldb < 1.max(n) {
                return bad(11, "LDB must be at least max(1, N)");
            } else if ldx < 1.max(n) {
                return bad(13, "LDX must be at least max(1, N)");
            }
            let lwork = $work.get_data().len();
            let lwkmin = 1.max(($lwmin) * n as usize);
            if lwork < lwkmin {
                return bad(18, "LWORK is too small");
            }
            let mut lwkopt = lwkmin;
            if nofact {
                let nb = ilaenv(1, $sname, if uplo == Uplo::Upper { "U" } else { "L" }, n, -1, -1, -1);
                lwkopt = lwkopt.max(n as usize * nb.max(0) as usize);
            }
            $work.get_data_mut()[0] = <$t as Scalar>::from_real(lwkopt as $r);
            let zero = 0.0 as $r;
            if nofact {
                $lacpy(Some(uplo), n, n, a, lda, af, ldaf);
                let info = $trf(uplo, n, af, ldaf, ipiv, $work)?;
                if info > 0 {
                    *rcond = zero;
                    return Ok(info);
                }
            }
            let anorm = $lan(Norm::Inf, uplo, n, a, lda, $rw);
            *rcond = $con(uplo, n, af, ldaf, ipiv, anorm, $work, $($ca),*)?;
            $lacpy(None, n, nrhs, b, ldb, x, ldx);
            $trs(uplo, n, nrhs, af, ldaf, ipiv, x, ldx)?;
            $rfs(uplo, n, nrhs, a, lda, af, ldaf, ipiv, b, ldb, x, ldx, ferr, berr, $work, $ex)?;
            let mut info = 0;
            if *rcond < $lamch(MachineParam::Eps) {
                info = n + 1;
            }
            $work.get_data_mut()[0] = <$t as Scalar>::from_real(lwkopt as $r);
            Ok(info)
        }
    };
}

sysvx_impl!(
    /// Real Single Precision implementation of sysvx
    ssysvx, f32, f32, "SSYTRF", 3, ssytrf, ssycon, ssytrs, ssyrfs, slansy, slacpy, slamch,
    work, (iwork: i32), work, (iwork)
);
sysvx_impl!(
    /// Real Double Precision implementation of sysvx
    dsysvx, f64, f64, "DSYTRF", 3, dsytrf, dsycon, dsytrs, dsyrfs, dlansy, dlacpy, dlamch,
    work, (iwork: i32), work, (iwork)
);
sysvx_impl!(
    /// Complex Single Precision implementation of sysvx (symmetric)
    csysvx, Complex<f32>, f32, "CSYTRF", 2, csytrf, csycon, csytrs, csyrfs, clansy, clacpy, slamch,
    work, (rwork: f32), rwork, ()
);
sysvx_impl!(
    /// Complex Double Precision implementation of sysvx (symmetric)
    zsysvx, Complex<f64>, f64, "ZSYTRF", 2, zsytrf, zsycon, zsytrs, zsyrfs, zlansy, zlacpy, dlamch,
    work, (rwork: f64), rwork, ()
);
sysvx_impl!(
    /// Complex Single Precision implementation of hesvx (Hermitian)
    chesvx, Complex<f32>, f32, "CHETRF", 2, chetrf, checon, chetrs, cherfs, clanhe, clacpy, slamch,
    work, (rwork: f32), rwork, ()
);
sysvx_impl!(
    /// Complex Double Precision implementation of hesvx (Hermitian)
    zhesvx, Complex<f64>, f64, "ZHETRF", 2, zhetrf, zhecon, zhetrs, zherfs, zlanhe, zlacpy, dlamch,
    work, (rwork: f64), rwork, ()
);
