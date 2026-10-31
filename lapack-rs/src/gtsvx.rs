//! Expert driver for a general tridiagonal system (`sgtsvx`, `dgtsvx`,
//! `cgtsvx`, `zgtsvx`).
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! `gtsvx` factors `A` with [`crate::gttrf`] (unless `fact` is
//! [`Fact::Factored`]), estimates the condition number with
//! [`crate::gtcon`], solves with [`crate::gttrs`] and refines the solution
//! with [`crate::gtrfs`].
//!
//! # Arguments
//! - `fact`: [`Fact::NotFactored`] or [`Fact::Factored`] (`dlf`, `df`, `duf`,
//!   `du2`, `ipiv` hold the factors).
//! - `trans`, `n`, `nrhs`, `dl`, `d`, `du`, `b`, `ldb`, `x`, `ldx`: The system
//!   and the solution.
//! - `ferr`, `berr`: `[out]` the bounds.
//! - `work` (`3n` real / `2n` complex), `iwork` (`n`, real) / `rwork` (`n`,
//!   complex).
//!
//! # Errors
//! Validates `fact` (1, [`Fact::Equilibrate`] is rejected), `n` (3), `nrhs`
//! (4), `ldb` (14) and `ldx` (16).
//!
//! # Returns
//! `Ok((rcond, info))`: `info = i` if `U(i,i)` is zero, `n + 1` if `rcond`
//! is below machine epsilon.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::too_many_arguments
)]

use fortran_array::prelude::*;
use num_core::complex::Complex;

use crate::error::{LapackError, Result};
use crate::gtcon::{cgtcon, dgtcon, sgtcon, zgtcon};
use crate::gtrfs::{cgtrfs, dgtrfs, sgtrfs, zgtrfs};
use crate::gttrf::{cgttrf, dgttrf, sgttrf, zgttrf};
use crate::gttrs::{cgttrs, dgttrs, sgttrs, zgttrs};
use crate::lacpy::{clacpy, dlacpy, slacpy, zlacpy};
use crate::lamch::{MachineParam, dlamch, slamch};
use crate::langt::{clangt, dlangt, slangt, zlangt};
use crate::options::{Fact, Norm, Trans};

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
        return Err(LapackError::invalid_argument(3, "N must be non-negative"));
    } else if nrhs < 0 {
        return Err(LapackError::invalid_argument(
            4,
            "NRHS must be non-negative",
        ));
    } else if ldb < 1.max(n) {
        return Err(LapackError::invalid_argument(
            14,
            "LDB must be at least max(1, N)",
        ));
    } else if ldx < 1.max(n) {
        return Err(LapackError::invalid_argument(
            16,
            "LDX must be at least max(1, N)",
        ));
    }
    Ok(nofact)
}

macro_rules! gtsvx_impl {
    ($(#[$doc:meta])* $name:ident, $t:ty, $r:ty, $trf:ident, $con:ident, $trs:ident, $rfs:ident, $langt:ident,
     $lacpy:ident, $lamch:ident, $zero:expr, ($($wk:ident : $wkt:ty),*), ($($ca:ident),*)) => {
        $(#[$doc])*
        ///
        /// # Errors
        ///
        /// See the module docs.
        pub fn $name(
            fact: Fact, trans: Trans, n: i32, nrhs: i32, dl: &FortranArray<$t>, d: &FortranArray<$t>,
            du: &FortranArray<$t>, dlf: &mut FortranArray<$t>, df: &mut FortranArray<$t>,
            duf: &mut FortranArray<$t>, du2: &mut FortranArray<$t>, ipiv: &mut FortranArray<i32>,
            b: &FortranArray<$t>, ldb: i32, x: &mut FortranArray<$t>, ldx: i32, ferr: &mut FortranArray<$r>,
            berr: &mut FortranArray<$r>, work: &mut FortranArray<$t>, $($wk: $wkt),*
        ) -> Result<($r, i32)> {
            let nofact = check(fact, n, nrhs, ldb, ldx)?;
            let nu = n as usize;
            if nofact {
                df.get_data_mut()[..nu].copy_from_slice(&d.get_data()[..nu]);
                if nu > 1 {
                    dlf.get_data_mut()[..nu - 1].copy_from_slice(&dl.get_data()[..nu - 1]);
                    duf.get_data_mut()[..nu - 1].copy_from_slice(&du.get_data()[..nu - 1]);
                }
                let info = $trf(n, dlf, df, duf, du2, ipiv)?;
                if info > 0 {
                    return Ok((0.0, info));
                }
            }
            let (norm, tr) = if trans == Trans::NoTranspose { (Norm::One, trans) } else { (Norm::Inf, trans) };
            let anorm = $langt(norm, n, dl, d, du);
            let rcond = $con(norm, n, dlf, df, duf, du2, ipiv, anorm, work, $($ca),*)?;
            $lacpy(None, n, nrhs, b, ldb, x, ldx);
            $trs(tr, n, nrhs, dlf, df, duf, du2, ipiv, x, ldx)?;
            $rfs(tr, n, nrhs, dl, d, du, dlf, df, duf, du2, ipiv, b, ldb, x, ldx, ferr, berr, work, $($wk),*)?;
            let info = if rcond < $lamch(MachineParam::Eps) { n + 1 } else { 0 };
            Ok((rcond, info))
        }
    };
}

gtsvx_impl!(
    /// Real Single Precision implementation of gtsvx
    sgtsvx, f32, f32, sgttrf, sgtcon, sgttrs, sgtrfs, slangt, slacpy, slamch, 0.0, (iwork: &mut FortranArray<i32>), (iwork)
);
gtsvx_impl!(
    /// Real Double Precision implementation of gtsvx
    dgtsvx, f64, f64, dgttrf, dgtcon, dgttrs, dgtrfs, dlangt, dlacpy, dlamch, 0.0, (iwork: &mut FortranArray<i32>), (iwork)
);
gtsvx_impl!(
    /// Complex Single Precision implementation of gtsvx
    cgtsvx, Complex<f32>, f32, cgttrf, cgtcon, cgttrs, cgtrfs, clangt, clacpy, slamch, 0.0, (rwork: &mut FortranArray<f32>), ()
);
gtsvx_impl!(
    /// Complex Double Precision implementation of gtsvx
    zgtsvx, Complex<f64>, f64, zgttrf, zgtcon, zgttrs, zgtrfs, zlangt, zlacpy, dlamch, 0.0, (rwork: &mut FortranArray<f64>), ()
);
