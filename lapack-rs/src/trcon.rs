//! Estimates the reciprocal of the condition number of a triangular matrix
//! (`strcon`, `dtrcon`, `ctrcon`, `ztrcon`).
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! `trcon` estimates `1 / (‖A‖ · ‖A⁻¹‖)` for a triangular matrix in the 1-norm
//! or infinity-norm, with `‖A⁻¹‖` estimated by [`crate::lacn2`] and
//! [`crate::latrs`].
//!
//! # Arguments
//! - `norm`: [`Norm::One`] or [`Norm::Inf`]; `uplo`, `diag`, `n`, `a`, `lda`.
//! - `work`: `3n` entries (real) or `2n` (complex); `iwork` (real, `n`) or
//!   `rwork` (complex, `n`).
//!
//! # Errors
//! Validates `norm` (1), `n` (4) and `lda` (6).
//!
//! # Returns
//! `Ok(rcond)`.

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
use crate::lantr::{clantr, dlantr, slantr, zlantr};
use crate::latrs::{clatrs, dlatrs, slatrs, zlatrs};
use crate::options::{Diag, Norm, Trans, Uplo};
use crate::rscl::{drscl, srscl};

fn check(norm: Norm, n: i32, lda: i32) -> Result<bool> {
    let one = match norm {
        Norm::One => true,
        Norm::Inf => false,
        _ => return Err(LapackError::invalid_argument(1, "NORM must be One or Inf")),
    };
    if n < 0 {
        return Err(LapackError::invalid_argument(4, "N must be non-negative"));
    }
    if lda < 1.max(n) {
        return Err(LapackError::invalid_argument(
            6,
            "LDA must be at least max(1, N)",
        ));
    }
    Ok(one)
}

macro_rules! trcon_real {
    ($(#[$doc:meta])* $name:ident, $r:ty, $lamch:ident, $lacn2:ident, $latrs:ident, $iamax:ident, $rscl:ident, $lantr:ident) => {
        $(#[$doc])*
        ///
        /// # Errors
        ///
        /// See the module docs.
        pub fn $name(
            norm: Norm, uplo: Uplo, diag: Diag, n: i32, a: &FortranArray<$r>, lda: i32,
            work: &mut FortranArray<$r>, iwork: &mut FortranArray<i32>,
        ) -> Result<$r> {
            let onenrm = check(norm, n, lda)?;
            let (zero, one) = (0.0 as $r, 1.0 as $r);
            if n == 0 {
                return Ok(one);
            }
            let nu = n as usize;
            let smlnum = $lamch(MachineParam::SafeMin) * (1.max(n) as $r);
            // DLANTR uses WORK(1:N) as scratch for the infinity norm.
            let mut scratch = FortranArray::new(&work.get_data()[..nu], &[nu]);
            let anorm = $lantr(norm, uplo, diag, n, n, a, lda, &mut scratch);
            work.get_data_mut()[..nu].copy_from_slice(&scratch.get_data()[..nu]);
            let mut rcond = zero;
            if anorm > zero {
                let wd = work.get_data();
                let mut xv = FortranArray::new(&wd[..nu], &[nu]);
                let mut vv = FortranArray::new(&wd[nu..2 * nu], &[nu]);
                let mut cn = FortranArray::new(&wd[2 * nu..3 * nu], &[nu]);
                let mut ainvnm = zero;
                let mut normin = false;
                let kase1 = if onenrm { 1 } else { 2 };
                let mut kase = 0;
                let mut isave = [0i32; 3];
                'outer: {
                    loop {
                        $lacn2(n, &mut vv, &mut xv, iwork, &mut ainvnm, &mut kase, &mut isave);
                        if kase == 0 {
                            break;
                        }
                        let t = if kase == kase1 { Trans::NoTranspose } else { Trans::Transpose };
                        let scale = $latrs(uplo, t, diag, normin, n, a, lda, &mut xv, &mut cn)?;
                        normin = true;
                        if scale != one {
                            let ix = $iamax(n, &xv, 1) as usize;
                            let xnorm = xv.get_data()[ix - 1].abs();
                            if scale < xnorm * smlnum || scale == zero {
                                break 'outer;
                            }
                            $rscl(n, scale, &mut xv, 1);
                        }
                    }
                    if ainvnm != zero {
                        rcond = (one / anorm) / ainvnm;
                    }
                }
                let wm = work.get_data_mut();
                wm[..nu].copy_from_slice(&xv.get_data()[..nu]);
                wm[nu..2 * nu].copy_from_slice(&vv.get_data()[..nu]);
                wm[2 * nu..3 * nu].copy_from_slice(&cn.get_data()[..nu]);
            }
            Ok(rcond)
        }
    };
}

trcon_real!(
    /// Real Single Precision implementation of trcon
    strcon,
    f32,
    slamch,
    slacn2,
    slatrs,
    isamax,
    srscl,
    slantr
);
trcon_real!(
    /// Real Double Precision implementation of trcon
    dtrcon,
    f64,
    dlamch,
    dlacn2,
    dlatrs,
    idamax,
    drscl,
    dlantr
);

macro_rules! trcon_complex {
    ($(#[$doc:meta])* $name:ident, $r:ty, $lamch:ident, $lacn2:ident, $latrs:ident, $iamax:ident, $rscl:ident, $lantr:ident) => {
        $(#[$doc])*
        ///
        /// # Errors
        ///
        /// See the module docs.
        pub fn $name(
            norm: Norm, uplo: Uplo, diag: Diag, n: i32, a: &FortranArray<Complex<$r>>, lda: i32,
            work: &mut FortranArray<Complex<$r>>, rwork: &mut FortranArray<$r>,
        ) -> Result<$r> {
            let onenrm = check(norm, n, lda)?;
            let (zero, one) = (0.0 as $r, 1.0 as $r);
            if n == 0 {
                return Ok(one);
            }
            let nu = n as usize;
            let smlnum = $lamch(MachineParam::SafeMin) * (1.max(n) as $r);
            let mut scratch = FortranArray::new(&rwork.get_data()[..nu], &[nu]);
            let anorm = $lantr(norm, uplo, diag, n, n, a, lda, &mut scratch);
            rwork.get_data_mut()[..nu].copy_from_slice(&scratch.get_data()[..nu]);
            let mut rcond = zero;
            if anorm > zero {
                let wd = work.get_data();
                let mut xv = FortranArray::new(&wd[..nu], &[nu]);
                let mut vv = FortranArray::new(&wd[nu..2 * nu], &[nu]);
                let mut cn = FortranArray::new(&rwork.get_data()[..nu], &[nu]);
                let mut ainvnm = zero;
                let mut normin = false;
                let kase1 = if onenrm { 1 } else { 2 };
                let mut kase = 0;
                let mut isave = [0i32; 3];
                'outer: {
                    loop {
                        $lacn2(n, &mut vv, &mut xv, &mut ainvnm, &mut kase, &mut isave);
                        if kase == 0 {
                            break;
                        }
                        let t = if kase == kase1 { Trans::NoTranspose } else { Trans::ConjugateTranspose };
                        let scale = $latrs(uplo, t, diag, normin, n, a, lda, &mut xv, &mut cn)?;
                        normin = true;
                        if scale != one {
                            let ix = $iamax(n, &xv, 1) as usize;
                            let z = xv.get_data()[ix - 1];
                            let xnorm = z.re.abs() + z.im.abs();
                            if scale < xnorm * smlnum || scale == zero {
                                break 'outer;
                            }
                            $rscl(n, scale, &mut xv, 1);
                        }
                    }
                    if ainvnm != zero {
                        rcond = (one / anorm) / ainvnm;
                    }
                }
                let wm = work.get_data_mut();
                wm[..nu].copy_from_slice(&xv.get_data()[..nu]);
                wm[nu..2 * nu].copy_from_slice(&vv.get_data()[..nu]);
                rwork.get_data_mut()[..nu].copy_from_slice(&cn.get_data()[..nu]);
            }
            Ok(rcond)
        }
    };
}

trcon_complex!(
    /// Complex Single Precision implementation of trcon
    ctrcon,
    f32,
    slamch,
    clacn2,
    clatrs,
    icamax,
    csrscl,
    clantr
);
trcon_complex!(
    /// Complex Double Precision implementation of trcon
    ztrcon,
    f64,
    dlamch,
    zlacn2,
    zlatrs,
    izamax,
    zdrscl,
    zlantr
);
