//! Expert driver for a positive definite tridiagonal system (`sptsvx`,
//! `dptsvx`, `cptsvx`, `zptsvx`).
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! `ptsvx` factors `A` with [`crate::pttrf`] (unless `fact` is
//! [`Fact::Factored`]), estimates the condition number, solves, and refines
//! the solution with error bounds.
//!
//! # Arguments
//! - `fact`: [`Fact::NotFactored`] or [`Fact::Factored`] (`df`, `ef` hold
//!   the factors).
//! - `n`, `nrhs`, `d`, `e`, `b`, `ldb`, `x`, `ldx`: The system and the
//!   solution.
//! - `ferr`, `berr`: `[out]` the bounds.
//! - `work`: `2n` (real) / `n` (complex); `rwork` (`n`, complex only).
//!
//! # Errors
//! Validates `fact` (1), `n` (2), `nrhs` (3), `ldb` (9) and `ldx` (11).
//!
//! # Returns
//! `Ok((rcond, info))`: `info = i` if the leading minor of order `i` is not
//! positive definite, `n + 1` if `rcond` is below machine epsilon.

#![allow(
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
use crate::lacpy::{clacpy, dlacpy, slacpy, zlacpy};
use crate::lamch::{MachineParam, dlamch, slamch};
use crate::lanht::{clanht, zlanht};
use crate::lanst::{dlanst, slanst};
use crate::options::{Fact, Norm, Uplo};
use crate::ptcon::{cptcon, dptcon, sptcon, zptcon};
use crate::ptrfs::{cptrfs, dptrfs, sptrfs, zptrfs};
use crate::pttrf::{cpttrf, dpttrf, spttrf, zpttrf};
use crate::pttrs::{cpttrs, dpttrs, spttrs, zpttrs};

fn check(fact: Fact, n: i32, nrhs: i32, ldb: i32, ldx: i32) -> Result<bool> {
    let nofact = match fact {
        Fact::NotFactored => true,
        Fact::Factored => false,
        Fact::Equilibrate => {
            return Err(LapackError::invalid_argument(
                1,
                "FACT must be Factored or NotFactored",
            ));
        }
    };
    if n < 0 {
        return Err(LapackError::invalid_argument(2, "N must be non-negative"));
    } else if nrhs < 0 {
        return Err(LapackError::invalid_argument(
            3,
            "NRHS must be non-negative",
        ));
    } else if ldb < 1.max(n) {
        return Err(LapackError::invalid_argument(
            9,
            "LDB must be at least max(1, N)",
        ));
    } else if ldx < 1.max(n) {
        return Err(LapackError::invalid_argument(
            11,
            "LDX must be at least max(1, N)",
        ));
    }
    Ok(nofact)
}

macro_rules! ptsvx_real {
    ($(#[$doc:meta])* $name:ident, $t:ty, $trf:ident, $con:ident, $trs:ident, $rfs:ident, $lanst:ident,
     $lacpy:ident, $lamch:ident) => {
        $(#[$doc])*
        ///
        /// # Errors
        ///
        /// See the module docs.
        pub fn $name(
            fact: Fact, n: i32, nrhs: i32, d: &FortranArray<$t>, e: &FortranArray<$t>, df: &mut FortranArray<$t>,
            ef: &mut FortranArray<$t>, b: &FortranArray<$t>, ldb: i32, x: &mut FortranArray<$t>, ldx: i32,
            ferr: &mut FortranArray<$t>, berr: &mut FortranArray<$t>, work: &mut FortranArray<$t>,
        ) -> Result<($t, i32)> {
            let nofact = check(fact, n, nrhs, ldb, ldx)?;
            let nu = n as usize;
            if nofact {
                df.get_data_mut()[..nu].copy_from_slice(&d.get_data()[..nu]);
                if nu > 1 {
                    ef.get_data_mut()[..nu - 1].copy_from_slice(&e.get_data()[..nu - 1]);
                }
                let info = $trf(n, df, ef)?;
                if info > 0 {
                    return Ok((0.0, info));
                }
            }
            let anorm = $lanst(Norm::One, n, d, e);
            let rcond = $con(n, df, ef, anorm, work)?;
            $lacpy(None, n, nrhs, b, ldb, x, ldx);
            $trs(n, nrhs, df, ef, x, ldx)?;
            $rfs(n, nrhs, d, e, df, ef, b, ldb, x, ldx, ferr, berr, work)?;
            let info = if rcond < $lamch(MachineParam::Eps) { n + 1 } else { 0 };
            Ok((rcond, info))
        }
    };
}

ptsvx_real!(
    /// Real Single Precision implementation of ptsvx
    sptsvx,
    f32,
    spttrf,
    sptcon,
    spttrs,
    sptrfs,
    slanst,
    slacpy,
    slamch
);
ptsvx_real!(
    /// Real Double Precision implementation of ptsvx
    dptsvx,
    f64,
    dpttrf,
    dptcon,
    dpttrs,
    dptrfs,
    dlanst,
    dlacpy,
    dlamch
);

macro_rules! ptsvx_complex {
    ($(#[$doc:meta])* $name:ident, $r:ty, $trf:ident, $con:ident, $trs:ident, $rfs:ident, $lanht:ident,
     $lacpy:ident, $lamch:ident) => {
        $(#[$doc])*
        ///
        /// # Errors
        ///
        /// See the module docs.
        pub fn $name(
            fact: Fact, n: i32, nrhs: i32, d: &FortranArray<$r>, e: &FortranArray<Complex<$r>>,
            df: &mut FortranArray<$r>, ef: &mut FortranArray<Complex<$r>>, b: &FortranArray<Complex<$r>>, ldb: i32,
            x: &mut FortranArray<Complex<$r>>, ldx: i32, ferr: &mut FortranArray<$r>, berr: &mut FortranArray<$r>,
            work: &mut FortranArray<Complex<$r>>, rwork: &mut FortranArray<$r>,
        ) -> Result<($r, i32)> {
            let nofact = check(fact, n, nrhs, ldb, ldx)?;
            let nu = n as usize;
            if nofact {
                df.get_data_mut()[..nu].copy_from_slice(&d.get_data()[..nu]);
                if nu > 1 {
                    ef.get_data_mut()[..nu - 1].copy_from_slice(&e.get_data()[..nu - 1]);
                }
                let info = $trf(n, df, ef)?;
                if info > 0 {
                    return Ok((0.0, info));
                }
            }
            let anorm = $lanht(Norm::One, n, d, e);
            let rcond = $con(n, df, ef, anorm, rwork)?;
            $lacpy(None, n, nrhs, b, ldb, x, ldx);
            $trs(Uplo::Lower, n, nrhs, df, ef, x, ldx)?;
            $rfs(Uplo::Lower, n, nrhs, d, e, df, ef, b, ldb, x, ldx, ferr, berr, work, rwork)?;
            let info = if rcond < $lamch(MachineParam::Eps) { n + 1 } else { 0 };
            Ok((rcond, info))
        }
    };
}

ptsvx_complex!(
    /// Complex Single Precision implementation of ptsvx
    cptsvx,
    f32,
    cpttrf,
    cptcon,
    cpttrs,
    cptrfs,
    clanht,
    clacpy,
    slamch
);
ptsvx_complex!(
    /// Complex Double Precision implementation of ptsvx
    zptsvx,
    f64,
    zpttrf,
    zptcon,
    zpttrs,
    zptrfs,
    zlanht,
    zlacpy,
    dlamch
);
