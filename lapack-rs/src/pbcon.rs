//! Condition estimate of a positive definite band matrix from its Cholesky
//! factor (`pbcon`).
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! `pbcon` estimates `1 / (‖A‖₁ · ‖A⁻¹‖₁)` using the factorization from
//! [`crate::pbtrf`]; `‖A⁻¹‖` is estimated by [`crate::lacn2`].
//!
//! # Arguments
//! - `uplo`, `n`, `kd`, `ab`, `ldab`: The Cholesky factor in band storage.
//! - `anorm`: The 1-norm of the original matrix.
//! - `work` (`3n` real / `2n` complex), `iwork` (`n`, real) / `rwork` (`n`,
//!   complex).
//!
//! # Errors
//! Validates `n` (2), `kd` (3), `ldab` (5) and `anorm` (6, negative).
//!
//! # Returns
//! The reciprocal condition number.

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

use crate::csrscl::{csrscl, zdrscl};
use crate::error::{LapackError, Result};
use crate::helpers::jacobi::Ops;
use crate::helpers::jsv::Jsv;
use crate::helpers::rfs::fa;
use crate::lacn2::{clacn2, dlacn2, slacn2, zlacn2};
use crate::ladiv::{cladiv, zladiv};
use crate::latbs::latbs;
use crate::options::{Diag, Trans, Uplo};
use crate::pbtf2::check as check_band;
use crate::rscl::{drscl, srscl};

fn check(n: i32, kd: i32, ldab: i32, anorm_neg: bool) -> Result<()> {
    check_band(n, kd, ldab, 2)?;
    if anorm_neg {
        return Err(LapackError::invalid_argument(
            6,
            "ANORM must be non-negative",
        ));
    }
    Ok(())
}

macro_rules! pbcon_real {
    ($(#[$doc:meta])* $name:ident, $t:ty, $lacn2:ident, $rscl:ident) => {
        $(#[$doc])*
        ///
        /// # Errors
        ///
        /// See the module docs.
        pub fn $name(
            uplo: Uplo, n: i32, kd: i32, ab: &FortranArray<$t>, ldab: i32, anorm: $t,
            work: &mut FortranArray<$t>, iwork: &mut FortranArray<i32>,
        ) -> Result<$t> {
            check(n, kd, ldab, anorm < 0.0)?;
            let nu = n as usize;
            if nu == 0 {
                return Ok(1.0);
            } else if anorm == 0.0 {
                return Ok(0.0);
            }
            let wd = work.get_data();
            let (mut x, mut v, mut cn) = (wd[..nu].to_vec(), wd[nu..2 * nu].to_vec(), wd[2 * nu..3 * nu].to_vec());
            let mut isgn = iwork.get_data()[..nu].to_vec();
            let rcond = pbcon::<$t, _, _>(
                false, uplo, n, kd, ab, ldab, anorm, &mut x, &mut v, &mut cn,
                |v, x, est, kase, isave| {
                    let mut va = fa(v);
                    let mut xa = fa(x);
                    let mut ia = FortranArray::new(&isgn[..], &[nu]);
                    $lacn2(n, &mut va, &mut xa, &mut ia, est, kase, isave);
                    v.copy_from_slice(&va.get_data()[..nu]);
                    x.copy_from_slice(&xa.get_data()[..nu]);
                    isgn.copy_from_slice(&ia.get_data()[..nu]);
                },
                |a, b| a / b,
                $rscl,
            );
            let wm = work.get_data_mut();
            wm[..nu].copy_from_slice(&x);
            wm[nu..2 * nu].copy_from_slice(&v);
            wm[2 * nu..3 * nu].copy_from_slice(&cn);
            iwork.get_data_mut()[..nu].copy_from_slice(&isgn);
            Ok(rcond)
        }
    };
}

pbcon_real!(
    /// Real Single Precision implementation of pbcon
    spbcon,
    f32,
    slacn2,
    srscl
);
pbcon_real!(
    /// Real Double Precision implementation of pbcon
    dpbcon,
    f64,
    dlacn2,
    drscl
);

macro_rules! pbcon_complex {
    ($(#[$doc:meta])* $name:ident, $r:ty, $lacn2:ident, $rscl:ident, $ladiv:ident) => {
        $(#[$doc])*
        ///
        /// # Errors
        ///
        /// See the module docs.
        pub fn $name(
            uplo: Uplo, n: i32, kd: i32, ab: &FortranArray<Complex<$r>>, ldab: i32, anorm: $r,
            work: &mut FortranArray<Complex<$r>>, rwork: &mut FortranArray<$r>,
        ) -> Result<$r> {
            check(n, kd, ldab, anorm < 0.0)?;
            let nu = n as usize;
            if nu == 0 {
                return Ok(1.0);
            } else if anorm == 0.0 {
                return Ok(0.0);
            }
            let wd = work.get_data();
            let (mut x, mut v) = (wd[..nu].to_vec(), wd[nu..2 * nu].to_vec());
            let mut cn = rwork.get_data()[..nu].to_vec();
            let rcond = pbcon::<Complex<$r>, _, _>(
                true, uplo, n, kd, ab, ldab, anorm, &mut x, &mut v, &mut cn,
                |v, x, est, kase, isave| {
                    let mut va = fa(v);
                    let mut xa = fa(x);
                    $lacn2(n, &mut va, &mut xa, est, kase, isave);
                    v.copy_from_slice(&va.get_data()[..nu]);
                    x.copy_from_slice(&xa.get_data()[..nu]);
                },
                $ladiv,
                $rscl,
            );
            let wm = work.get_data_mut();
            wm[..nu].copy_from_slice(&x);
            wm[nu..2 * nu].copy_from_slice(&v);
            rwork.get_data_mut()[..nu].copy_from_slice(&cn);
            Ok(rcond)
        }
    };
}

pbcon_complex!(
    /// Complex Single Precision implementation of pbcon
    cpbcon,
    f32,
    clacn2,
    csrscl,
    cladiv
);
pbcon_complex!(
    /// Complex Double Precision implementation of pbcon
    zpbcon,
    f64,
    zlacn2,
    zdrscl,
    zladiv
);

fn pbcon<T, L, S>(
    cx: bool,
    uplo: Uplo,
    n: i32,
    kd: i32,
    ab: &FortranArray<T>,
    ldab: i32,
    anorm: T::Real,
    x: &mut Vec<T>,
    v: &mut Vec<T>,
    cn: &mut Vec<T::Real>,
    mut lacn2: L,
    ladiv: fn(T, T) -> T,
    rscl: S,
) -> T::Real
where
    T: Scalar + Number + Jsv,
    T::Real: Ops,
    L: FnMut(&mut [T], &mut [T], &mut T::Real, &mut i32, &mut [i32; 3]),
    S: Fn(i32, T::Real, &mut FortranArray<T>, i32),
{
    let (zero, one) = (
        <T::Real as num_core::Zero>::zero(),
        <T::Real as num_core::One>::one(),
    );
    let smlnum = <T::Real as Ops>::safe_min();
    let (nu, kdu, ldabu) = (n as usize, kd as usize, ldab as usize);
    let ct = if cx {
        Trans::ConjugateTranspose
    } else {
        Trans::Transpose
    };
    let mut ainvnm = zero;
    let mut kase = 0;
    let mut isave = [0i32; 3];
    let mut normin = false;
    loop {
        lacn2(v, x, &mut ainvnm, &mut kase, &mut isave);
        if kase == 0 {
            break;
        }
        let (scalel, scaleu);
        if uplo == Uplo::Upper {
            scalel = latbs::<T>(
                cx,
                Uplo::Upper,
                ct,
                Diag::NonUnit,
                normin,
                nu,
                kdu,
                ab,
                ldabu,
                x,
                cn,
                ladiv,
            );
            normin = true;
            scaleu = latbs::<T>(
                cx,
                Uplo::Upper,
                Trans::NoTranspose,
                Diag::NonUnit,
                normin,
                nu,
                kdu,
                ab,
                ldabu,
                x,
                cn,
                ladiv,
            );
        } else {
            scalel = latbs::<T>(
                cx,
                Uplo::Lower,
                Trans::NoTranspose,
                Diag::NonUnit,
                normin,
                nu,
                kdu,
                ab,
                ldabu,
                x,
                cn,
                ladiv,
            );
            normin = true;
            scaleu = latbs::<T>(
                cx,
                Uplo::Lower,
                ct,
                Diag::NonUnit,
                normin,
                nu,
                kdu,
                ab,
                ldabu,
                x,
                cn,
                ladiv,
            );
        }
        let scale = scalel * scaleu;
        if scale != one {
            let ix = T::iamax(x);
            if scale < x[ix - 1].abs1() * smlnum || scale == zero {
                return zero;
            }
            let mut xa = fa(x);
            rscl(n, scale, &mut xa, 1);
            x.copy_from_slice(&xa.get_data()[..nu]);
        }
    }
    if ainvnm != zero {
        (one / ainvnm) / anorm
    } else {
        zero
    }
}
