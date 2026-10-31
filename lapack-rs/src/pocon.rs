//! Condition estimate of a positive definite matrix from its Cholesky factor (`pocon`, s/d/c/z).
//!
//! # Purpose
//! `pocon` estimates the 1-norm condition number `1 / (‖A‖₁ · ‖A⁻¹‖₁)` of a
//! positive definite matrix `A` using the Cholesky factorization
//! `A = Uᴴ·U` or `A = L·Lᴴ` computed by `potrf`, with the norm of `A⁻¹`
//! estimated by [`crate::lacn2`] and the triangular solves done by
//! [`crate::latrs`].
//!
//! # Arguments
//! - `uplo`: Whether `a` holds the upper or the lower factor.
//! - `n`, `a`, `lda`: The order and the Cholesky factor.
//! - `anorm`: The 1-norm of the original matrix `A`.
//! - `work`: `3n` real entries (real types) or `2n` complex entries (complex).
//! - `iwork` (real) / `rwork` (complex): `n` integers / `n` reals.
//!
//! # Errors
//! Validates `uplo` (1, by type), `n` (2), `lda` (4) and `anorm` (5).
//!
//! # Returns
//! `Ok(rcond)`: the reciprocal condition number estimate.

#![allow(
    clippy::too_many_arguments,
    clippy::cast_sign_loss,
    clippy::cast_possible_truncation,
    clippy::float_cmp,
    clippy::similar_names
)]

use fortran_array::prelude::*;
use num_core::complex::Complex;

use crate::blas::iamax::{icamax, idamax, isamax, izamax};
use crate::csrscl::{csrscl, zdrscl};
use crate::error::{LapackError, Result};
use crate::lacn2::{clacn2, dlacn2, slacn2, zlacn2};
use crate::lamch::{MachineParam, dlamch, slamch};
use crate::latrs::{clatrs, dlatrs, slatrs, zlatrs};
use crate::options::{Diag, Trans, Uplo};
use crate::rscl::{drscl, srscl};

fn check(uplo: Uplo, n: i32, lda: i32, anorm_neg: bool) -> Result<()> {
    let _ = uplo;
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
    Ok(())
}

macro_rules! pocon_real {
    ($(#[$doc:meta])* $name:ident, $r:ty, $lamch:ident, $lacn2:ident, $latrs:ident, $iamax:ident,
     $rscl:ident) => {
        $(#[$doc])*
        ///
        /// # Errors
        ///
        /// See the module docs.
        pub fn $name(
            uplo: Uplo,
            n: i32,
            a: &FortranArray<$r>,
            lda: i32,
            anorm: $r,
            work: &mut FortranArray<$r>,
            iwork: &mut FortranArray<i32>,
        ) -> Result<$r> {
            check(uplo, n, lda, anorm < 0.0)?;
            let (zero, one) = (0.0 as $r, 1.0 as $r);
            if n == 0 {
                return Ok(one);
            } else if anorm == zero {
                return Ok(zero);
            }
            let nu = n as usize;
            let smlnum = $lamch(MachineParam::SafeMin);
            let mut xv = FortranArray::new(&work.get_data()[..nu], &[nu]);
            let mut vv = FortranArray::new(&work.get_data()[nu..2 * nu], &[nu]);
            let mut cn = FortranArray::new(&work.get_data()[2 * nu..3 * nu], &[nu]);
            let mut rcond = zero;
            let mut ainvnm = zero;
            let mut kase = 0;
            let mut isave = [0i32; 3];
            let mut normin = false;
            loop {
                $lacn2(n, &mut vv, &mut xv, iwork, &mut ainvnm, &mut kase, &mut isave);
                if kase == 0 {
                    if ainvnm != zero {
                        rcond = (one / ainvnm) / anorm;
                    }
                    break;
                }
                let (scalel, scaleu);
                if uplo == Uplo::Upper {
                    scalel = $latrs(Uplo::Upper, Trans::Transpose, Diag::NonUnit, normin, n, a, lda, &mut xv, &mut cn)?;
                    normin = true;
                    scaleu = $latrs(Uplo::Upper, Trans::NoTranspose, Diag::NonUnit, normin, n, a, lda, &mut xv, &mut cn)?;
                } else {
                    scalel = $latrs(Uplo::Lower, Trans::NoTranspose, Diag::NonUnit, normin, n, a, lda, &mut xv, &mut cn)?;
                    normin = true;
                    scaleu = $latrs(Uplo::Lower, Trans::Transpose, Diag::NonUnit, normin, n, a, lda, &mut xv, &mut cn)?;
                }
                let scale = scalel * scaleu;
                if scale != one {
                    let ix = $iamax(n, &xv, 1) as usize;
                    if scale < xv.get_data()[ix - 1].abs() * smlnum || scale == zero {
                        break;
                    }
                    $rscl(n, scale, &mut xv, 1);
                }
            }
            let wd = work.get_data_mut();
            wd[..nu].copy_from_slice(&xv.get_data()[..nu]);
            wd[nu..2 * nu].copy_from_slice(&vv.get_data()[..nu]);
            wd[2 * nu..3 * nu].copy_from_slice(&cn.get_data()[..nu]);
            Ok(rcond)
        }
    };
}

pocon_real!(
    /// Real Single Precision implementation of pocon
    spocon,
    f32,
    slamch,
    slacn2,
    slatrs,
    isamax,
    srscl
);
pocon_real!(
    /// Real Double Precision implementation of pocon
    dpocon,
    f64,
    dlamch,
    dlacn2,
    dlatrs,
    idamax,
    drscl
);

macro_rules! pocon_complex {
    ($(#[$doc:meta])* $name:ident, $r:ty, $lamch:ident, $lacn2:ident, $latrs:ident, $iamax:ident,
     $rscl:ident) => {
        $(#[$doc])*
        ///
        /// # Errors
        ///
        /// See the module docs.
        pub fn $name(
            uplo: Uplo,
            n: i32,
            a: &FortranArray<Complex<$r>>,
            lda: i32,
            anorm: $r,
            work: &mut FortranArray<Complex<$r>>,
            rwork: &mut FortranArray<$r>,
        ) -> Result<$r> {
            check(uplo, n, lda, anorm < 0.0)?;
            let (zero, one) = (0.0 as $r, 1.0 as $r);
            if n == 0 {
                return Ok(one);
            } else if anorm == zero {
                return Ok(zero);
            }
            let nu = n as usize;
            let smlnum = $lamch(MachineParam::SafeMin);
            let mut xv = FortranArray::new(&work.get_data()[..nu], &[nu]);
            let mut vv = FortranArray::new(&work.get_data()[nu..2 * nu], &[nu]);
            let mut rw = FortranArray::new(&rwork.get_data()[..nu], &[nu]);
            let mut rcond = zero;
            let mut ainvnm = zero;
            let mut kase = 0;
            let mut isave = [0i32; 3];
            let mut normin = false;
            loop {
                $lacn2(n, &mut vv, &mut xv, &mut ainvnm, &mut kase, &mut isave);
                if kase == 0 {
                    if ainvnm != zero {
                        rcond = (one / ainvnm) / anorm;
                    }
                    break;
                }
                let (scalel, scaleu);
                if uplo == Uplo::Upper {
                    scalel = $latrs(Uplo::Upper, Trans::ConjugateTranspose, Diag::NonUnit, normin, n, a, lda, &mut xv, &mut rw)?;
                    normin = true;
                    scaleu = $latrs(Uplo::Upper, Trans::NoTranspose, Diag::NonUnit, normin, n, a, lda, &mut xv, &mut rw)?;
                } else {
                    scalel = $latrs(Uplo::Lower, Trans::NoTranspose, Diag::NonUnit, normin, n, a, lda, &mut xv, &mut rw)?;
                    normin = true;
                    scaleu = $latrs(Uplo::Lower, Trans::ConjugateTranspose, Diag::NonUnit, normin, n, a, lda, &mut xv, &mut rw)?;
                }
                let scale = scalel * scaleu;
                if scale != one {
                    let ix = $iamax(n, &xv, 1) as usize;
                    let z = xv.get_data()[ix - 1];
                    if scale < (z.re.abs() + z.im.abs()) * smlnum || scale == zero {
                        break;
                    }
                    $rscl(n, scale, &mut xv, 1);
                }
            }
            let wd = work.get_data_mut();
            wd[..nu].copy_from_slice(&xv.get_data()[..nu]);
            wd[nu..2 * nu].copy_from_slice(&vv.get_data()[..nu]);
            rwork.get_data_mut()[..nu].copy_from_slice(&rw.get_data()[..nu]);
            Ok(rcond)
        }
    };
}

pocon_complex!(
    /// Complex Single Precision implementation of pocon
    cpocon,
    f32,
    slamch,
    clacn2,
    clatrs,
    icamax,
    csrscl
);
pocon_complex!(
    /// Complex Double Precision implementation of pocon
    zpocon,
    f64,
    dlamch,
    zlacn2,
    zlatrs,
    izamax,
    zdrscl
);
