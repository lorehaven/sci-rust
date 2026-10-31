//! Estimates the reciprocal of the condition number of a general matrix from
//! its LU factorization (`sgecon`, `dgecon`, `cgecon`, `zgecon`).
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! `gecon` estimates `1 / (‖A‖ · ‖A⁻¹‖)` in the 1-norm or infinity-norm using
//! the factorization `A = P·L·U` from [`crate::getrf`]; the norm of `A⁻¹` is
//! estimated by [`crate::lacn2`] and the triangular solves done by
//! [`crate::latrs`].
//!
//! # Arguments
//! - `norm`: [`Norm::One`] or [`Norm::Inf`].
//! - `n`, `a`, `lda`: The order and the LU factors.
//! - `anorm`: The norm of the original matrix (same norm type).
//! - `work`: `4n` entries (real) or `2n` (complex); `iwork` (real, `n`) or
//!   `rwork` (complex, `2n`).
//!
//! # Errors
//! Validates `norm` (1), `n` (2), `lda` (4) and `anorm` (5, negative).
//!
//! # Returns
//! `Ok((rcond, info))`: `info = 0` on success, `-5` for a NaN/infinite
//! `anorm` (as in the reference, returned rather than raised), `1` if the
//! estimate is NaN or huge.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    clippy::float_cmp,
    clippy::if_not_else,
    clippy::needless_late_init,
    clippy::too_many_arguments
)]

use fortran_array::prelude::*;
use num_core::complex::Complex;

use crate::blas::iamax::{icamax, idamax, isamax, izamax};
use crate::csrscl::{csrscl, zdrscl};
use crate::error::{LapackError, Result};
use crate::lacn2::{clacn2, dlacn2, slacn2, zlacn2};
use crate::lamch::{MachineParam, dlamch, slamch};
use crate::latrs::{clatrs, dlatrs, slatrs, zlatrs};
use crate::options::{Diag, Norm, Trans, Uplo};
use crate::rscl::{drscl, srscl};

fn check(norm: Norm, n: i32, lda: i32, anorm_neg: bool) -> Result<bool> {
    let one = match norm {
        Norm::One => true,
        Norm::Inf => false,
        _ => return Err(LapackError::invalid_argument(1, "NORM must be One or Inf")),
    };
    if n < 0 {
        return Err(LapackError::invalid_argument(2, "N must be non-negative"));
    }
    if lda < 1.max(n) {
        return Err(LapackError::invalid_argument(
            4,
            "LDA must be at least max(1, N)",
        ));
    }
    if anorm_neg {
        return Err(LapackError::invalid_argument(
            5,
            "ANORM must be non-negative",
        ));
    }
    Ok(one)
}

macro_rules! gecon_real {
    ($(#[$doc:meta])* $name:ident, $r:ty, $lamch:ident, $lacn2:ident, $latrs:ident, $iamax:ident, $rscl:ident) => {
        $(#[$doc])*
        ///
        /// # Errors
        ///
        /// See the module docs.
        pub fn $name(
            norm: Norm, n: i32, a: &FortranArray<$r>, lda: i32, anorm: $r, work: &mut FortranArray<$r>,
            iwork: &mut FortranArray<i32>,
        ) -> Result<($r, i32)> {
            let onenrm = check(norm, n, lda, anorm < 0.0)?;
            let (zero, one) = (0.0 as $r, 1.0 as $r);
            if n == 0 {
                return Ok((one, 0));
            } else if anorm == zero {
                return Ok((zero, 0));
            } else if anorm.is_nan() {
                return Ok((anorm, -5));
            }
            let hugeval = $lamch(MachineParam::OverflowThreshold);
            if anorm > hugeval {
                return Ok((zero, -5));
            }
            let nu = n as usize;
            let smlnum = $lamch(MachineParam::SafeMin);
            let wd = work.get_data();
            let mut xv = FortranArray::new(&wd[..nu], &[nu]);
            let mut vv = FortranArray::new(&wd[nu..2 * nu], &[nu]);
            let mut cl = FortranArray::new(&wd[2 * nu..3 * nu], &[nu]);
            let mut cu = FortranArray::new(&wd[3 * nu..4 * nu], &[nu]);
            let mut ainvnm = zero;
            let mut normin = false;
            let kase1 = if onenrm { 1 } else { 2 };
            let mut kase = 0;
            let mut isave = [0i32; 3];
            let (mut rcond, mut info) = (zero, 0);
            'outer: {
                loop {
                    $lacn2(n, &mut vv, &mut xv, iwork, &mut ainvnm, &mut kase, &mut isave);
                    if kase == 0 {
                        break;
                    }
                    let (sl, su);
                    if kase == kase1 {
                        sl = $latrs(Uplo::Lower, Trans::NoTranspose, Diag::Unit, normin, n, a, lda, &mut xv, &mut cl)?;
                        su = $latrs(Uplo::Upper, Trans::NoTranspose, Diag::NonUnit, normin, n, a, lda, &mut xv, &mut cu)?;
                    } else {
                        su = $latrs(Uplo::Upper, Trans::Transpose, Diag::NonUnit, normin, n, a, lda, &mut xv, &mut cu)?;
                        sl = $latrs(Uplo::Lower, Trans::Transpose, Diag::Unit, normin, n, a, lda, &mut xv, &mut cl)?;
                    }
                    let scale = sl * su;
                    normin = true;
                    if scale != one {
                        let ix = $iamax(n, &xv, 1) as usize;
                        if scale < xv.get_data()[ix - 1].abs() * smlnum || scale == zero {
                            break 'outer;
                        }
                        $rscl(n, scale, &mut xv, 1);
                    }
                }
                if ainvnm != zero {
                    rcond = (one / ainvnm) / anorm;
                } else {
                    info = 1;
                    break 'outer;
                }
                if rcond.is_nan() || rcond > hugeval {
                    info = 1;
                }
            }
            let wm = work.get_data_mut();
            wm[..nu].copy_from_slice(&xv.get_data()[..nu]);
            wm[nu..2 * nu].copy_from_slice(&vv.get_data()[..nu]);
            wm[2 * nu..3 * nu].copy_from_slice(&cl.get_data()[..nu]);
            wm[3 * nu..4 * nu].copy_from_slice(&cu.get_data()[..nu]);
            Ok((rcond, info))
        }
    };
}

gecon_real!(
    /// Real Single Precision implementation of gecon
    sgecon,
    f32,
    slamch,
    slacn2,
    slatrs,
    isamax,
    srscl
);
gecon_real!(
    /// Real Double Precision implementation of gecon
    dgecon,
    f64,
    dlamch,
    dlacn2,
    dlatrs,
    idamax,
    drscl
);

macro_rules! gecon_complex {
    ($(#[$doc:meta])* $name:ident, $r:ty, $lamch:ident, $lacn2:ident, $latrs:ident, $iamax:ident, $rscl:ident) => {
        $(#[$doc])*
        ///
        /// # Errors
        ///
        /// See the module docs.
        pub fn $name(
            norm: Norm, n: i32, a: &FortranArray<Complex<$r>>, lda: i32, anorm: $r,
            work: &mut FortranArray<Complex<$r>>, rwork: &mut FortranArray<$r>,
        ) -> Result<($r, i32)> {
            let onenrm = check(norm, n, lda, anorm < 0.0)?;
            let (zero, one) = (0.0 as $r, 1.0 as $r);
            if n == 0 {
                return Ok((one, 0));
            } else if anorm == zero {
                return Ok((zero, 0));
            } else if anorm.is_nan() {
                return Ok((anorm, -5));
            }
            let hugeval = $lamch(MachineParam::OverflowThreshold);
            if anorm > hugeval {
                return Ok((zero, -5));
            }
            let nu = n as usize;
            let smlnum = $lamch(MachineParam::SafeMin);
            let wd = work.get_data();
            let mut xv = FortranArray::new(&wd[..nu], &[nu]);
            let mut vv = FortranArray::new(&wd[nu..2 * nu], &[nu]);
            let rd = rwork.get_data();
            let mut cl = FortranArray::new(&rd[..nu], &[nu]);
            let mut cu = FortranArray::new(&rd[nu..2 * nu], &[nu]);
            let mut ainvnm = zero;
            let mut normin = false;
            let kase1 = if onenrm { 1 } else { 2 };
            let mut kase = 0;
            let mut isave = [0i32; 3];
            let (mut rcond, mut info) = (zero, 0);
            'outer: {
                loop {
                    $lacn2(n, &mut vv, &mut xv, &mut ainvnm, &mut kase, &mut isave);
                    if kase == 0 {
                        break;
                    }
                    let (sl, su);
                    if kase == kase1 {
                        sl = $latrs(Uplo::Lower, Trans::NoTranspose, Diag::Unit, normin, n, a, lda, &mut xv, &mut cl)?;
                        su = $latrs(Uplo::Upper, Trans::NoTranspose, Diag::NonUnit, normin, n, a, lda, &mut xv, &mut cu)?;
                    } else {
                        su = $latrs(Uplo::Upper, Trans::ConjugateTranspose, Diag::NonUnit, normin, n, a, lda, &mut xv, &mut cu)?;
                        sl = $latrs(Uplo::Lower, Trans::ConjugateTranspose, Diag::Unit, normin, n, a, lda, &mut xv, &mut cl)?;
                    }
                    let scale = sl * su;
                    normin = true;
                    if scale != one {
                        let ix = $iamax(n, &xv, 1) as usize;
                        let z = xv.get_data()[ix - 1];
                        if scale < (z.re.abs() + z.im.abs()) * smlnum || scale == zero {
                            break 'outer;
                        }
                        $rscl(n, scale, &mut xv, 1);
                    }
                }
                if ainvnm != zero {
                    rcond = (one / ainvnm) / anorm;
                } else {
                    info = 1;
                    break 'outer;
                }
                if rcond.is_nan() || rcond > hugeval {
                    info = 1;
                }
            }
            let wm = work.get_data_mut();
            wm[..nu].copy_from_slice(&xv.get_data()[..nu]);
            wm[nu..2 * nu].copy_from_slice(&vv.get_data()[..nu]);
            let rm = rwork.get_data_mut();
            rm[..nu].copy_from_slice(&cl.get_data()[..nu]);
            rm[nu..2 * nu].copy_from_slice(&cu.get_data()[..nu]);
            Ok((rcond, info))
        }
    };
}

gecon_complex!(
    /// Complex Single Precision implementation of gecon
    cgecon,
    f32,
    slamch,
    clacn2,
    clatrs,
    icamax,
    csrscl
);
gecon_complex!(
    /// Complex Double Precision implementation of gecon
    zgecon,
    f64,
    dlamch,
    zlacn2,
    zlatrs,
    izamax,
    zdrscl
);
