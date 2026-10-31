//! Condition estimate of a symmetric (Hermitian) indefinite matrix from its
//! Bunch-Kaufman factors (`sycon`, `hecon`).
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! `sycon` estimates `1 / (‖A‖₁ · ‖A⁻¹‖₁)` using the factorization from
//! [`crate::sytrf`]; `‖A⁻¹‖` is estimated by [`crate::lacn2`].
//!
//! # Arguments
//! - `uplo`, `n`, `a`, `lda`, `ipiv`: The factors.
//! - `anorm`: The 1-norm of the original matrix.
//! - `work` (`2n`), `iwork` (`n`, real only).
//!
//! # Errors
//! Validates `n` (2), `lda` (4) and `anorm` (6, negative).
//!
//! # Returns
//! The reciprocal condition number (zero if `D` is singular).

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
use crate::helpers::rfs::fa;
use crate::lacn2::{clacn2, dlacn2, slacn2, zlacn2};
use crate::options::Uplo;
use crate::pttrf::PtElem;
use crate::sytf2::check as check_ld;
use crate::sytrs::sytrs;
use crate::sytrs_3::sytrs_3;
use crate::sytrs_rook::sytrs_rook;

fn check(n: i32, lda: i32, anorm_neg: bool) -> Result<()> {
    check_pos(n, lda, anorm_neg, 6)
}

fn check_pos(n: i32, lda: i32, anorm_neg: bool, pos: i32) -> Result<()> {
    check_ld(n, lda)?;
    if anorm_neg {
        return Err(LapackError::invalid_argument(
            pos,
            "ANORM must be non-negative",
        ));
    }
    Ok(())
}

macro_rules! sycon_real {
    ($(#[$doc:meta])* $name:ident, $t:ty, $lacn2:ident, $rook:expr) => {
        $(#[$doc])*
        ///
        /// # Errors
        ///
        /// See the module docs.
        pub fn $name(
            uplo: Uplo, n: i32, a: &FortranArray<$t>, lda: i32, ipiv: &FortranArray<i32>, anorm: $t,
            work: &mut FortranArray<$t>, iwork: &mut FortranArray<i32>,
        ) -> Result<$t> {
            check(n, lda, anorm < 0.0)?;
            let nu = n as usize;
            if nu == 0 {
                return Ok(1.0);
            } else if anorm <= 0.0 {
                return Ok(0.0);
            }
            let wd = work.get_data();
            let (mut x, mut v) = (wd[..nu].to_vec(), wd[nu..2 * nu].to_vec());
            let mut isgn = iwork.get_data()[..nu].to_vec();
            let rcond = sycon::<$t, _>(
                $rook, None, false, uplo, nu, a.get_data(), lda as usize, ipiv.get_data(), anorm, &mut x, &mut v,
                |v, x, est, kase, isave| {
                    let mut va = fa(v);
                    let mut xa = fa(x);
                    let mut ia = FortranArray::new(&isgn[..], &[nu]);
                    $lacn2(n, &mut va, &mut xa, &mut ia, est, kase, isave);
                    v.copy_from_slice(&va.get_data()[..nu]);
                    x.copy_from_slice(&xa.get_data()[..nu]);
                    isgn.copy_from_slice(&ia.get_data()[..nu]);
                },
            );
            let wm = work.get_data_mut();
            wm[..nu].copy_from_slice(&x);
            wm[nu..2 * nu].copy_from_slice(&v);
            iwork.get_data_mut()[..nu].copy_from_slice(&isgn);
            Ok(rcond)
        }
    };
}

sycon_real!(
    /// Real Single Precision implementation of sycon
    ssycon,
    f32,
    slacn2,
    false
);
sycon_real!(
    /// Real Double Precision implementation of sycon
    dsycon,
    f64,
    dlacn2,
    false
);

macro_rules! sycon_complex {
    ($(#[$doc:meta])* $name:ident, $r:ty, $lacn2:ident, $herm:expr, $rook:expr) => {
        $(#[$doc])*
        ///
        /// # Errors
        ///
        /// See the module docs.
        pub fn $name(
            uplo: Uplo, n: i32, a: &FortranArray<Complex<$r>>, lda: i32, ipiv: &FortranArray<i32>, anorm: $r,
            work: &mut FortranArray<Complex<$r>>,
        ) -> Result<$r> {
            check(n, lda, anorm < 0.0)?;
            let nu = n as usize;
            if nu == 0 {
                return Ok(1.0);
            } else if anorm <= 0.0 {
                return Ok(0.0);
            }
            let wd = work.get_data();
            let (mut x, mut v) = (wd[..nu].to_vec(), wd[nu..2 * nu].to_vec());
            let rcond = sycon::<Complex<$r>, _>(
                $rook, None, $herm, uplo, nu, a.get_data(), lda as usize, ipiv.get_data(), anorm, &mut x, &mut v,
                |v, x, est, kase, isave| {
                    let mut va = fa(v);
                    let mut xa = fa(x);
                    $lacn2(n, &mut va, &mut xa, est, kase, isave);
                    v.copy_from_slice(&va.get_data()[..nu]);
                    x.copy_from_slice(&xa.get_data()[..nu]);
                },
            );
            let wm = work.get_data_mut();
            wm[..nu].copy_from_slice(&x);
            wm[nu..2 * nu].copy_from_slice(&v);
            Ok(rcond)
        }
    };
}

sycon_complex!(
    /// Complex Single Precision implementation of sycon (symmetric)
    csycon,
    f32,
    clacn2,
    false,
    false
);
sycon_complex!(
    /// Complex Double Precision implementation of sycon (symmetric)
    zsycon,
    f64,
    zlacn2,
    false,
    false
);
sycon_complex!(
    /// Complex Single Precision implementation of hecon (Hermitian)
    checon,
    f32,
    clacn2,
    true,
    false
);
sycon_complex!(
    /// Complex Double Precision implementation of hecon (Hermitian)
    zhecon,
    f64,
    zlacn2,
    true,
    false
);

fn sycon<T, L>(
    rook: bool,
    e3: Option<&[T]>,
    herm: bool,
    uplo: Uplo,
    n: usize,
    a: &[T],
    lda: usize,
    ipiv: &[i32],
    anorm: T::Real,
    x: &mut Vec<T>,
    v: &mut Vec<T>,
    mut lacn2: L,
) -> T::Real
where
    T: PtElem,
    L: FnMut(&mut [T], &mut [T], &mut T::Real, &mut i32, &mut [i32; 3]),
{
    let (zero, one) = (
        <T::Real as num_core::Zero>::zero(),
        <T::Real as num_core::One>::one(),
    );
    let tz = T::zero();
    let diag_zero = |i: usize| ipiv[i - 1] > 0 && a[(i - 1) + (i - 1) * lda] == tz;
    if uplo == Uplo::Upper {
        for i in (1..=n).rev() {
            if diag_zero(i) {
                return zero;
            }
        }
    } else {
        for i in 1..=n {
            if diag_zero(i) {
                return zero;
            }
        }
    }
    let mut ainvnm = zero;
    let mut kase = 0;
    let mut isave = [0i32; 3];
    loop {
        lacn2(v, x, &mut ainvnm, &mut kase, &mut isave);
        if kase == 0 {
            break;
        }
        if let Some(e3) = e3 {
            let _ = sytrs_3::<T>(herm, uplo, n, 1, a, lda, e3, ipiv, x, n);
        } else if rook {
            sytrs_rook::<T>(herm, uplo, n, 1, a, lda, ipiv, x, n);
        } else {
            sytrs::<T>(herm, uplo, n, 1, a, lda, ipiv, x, n);
        }
    }
    if ainvnm != zero {
        (one / ainvnm) / anorm
    } else {
        zero
    }
}

sycon_real!(
    /// Real Single Precision implementation of `sycon_rook`
    ssycon_rook,
    f32,
    slacn2,
    true
);
sycon_real!(
    /// Real Double Precision implementation of `sycon_rook`
    dsycon_rook,
    f64,
    dlacn2,
    true
);
sycon_complex!(
    /// Complex Single Precision implementation of `sycon_rook` (symmetric)
    csycon_rook,
    f32,
    clacn2,
    false,
    true
);
sycon_complex!(
    /// Complex Double Precision implementation of `sycon_rook` (symmetric)
    zsycon_rook,
    f64,
    zlacn2,
    false,
    true
);
sycon_complex!(
    /// Complex Single Precision implementation of `hecon_rook` (Hermitian)
    checon_rook,
    f32,
    clacn2,
    true,
    true
);
sycon_complex!(
    /// Complex Double Precision implementation of `hecon_rook` (Hermitian)
    zhecon_rook,
    f64,
    zlacn2,
    true,
    true
);

macro_rules! sycon3_real {
    ($(#[$doc:meta])* $name:ident, $t:ty, $lacn2:ident) => {
        $(#[$doc])*
        ///
        /// # Errors
        ///
        /// See the module docs. `anorm` is argument 7.
        pub fn $name(
            uplo: Uplo, n: i32, a: &FortranArray<$t>, lda: i32, e: &FortranArray<$t>,
            ipiv: &FortranArray<i32>, anorm: $t, work: &mut FortranArray<$t>,
            iwork: &mut FortranArray<i32>,
        ) -> Result<$t> {
            check_pos(n, lda, anorm < 0.0, 7)?;
            let nu = n as usize;
            if nu == 0 {
                return Ok(1.0);
            } else if anorm <= 0.0 {
                return Ok(0.0);
            }
            let wd = work.get_data();
            let (mut x, mut v) = (wd[..nu].to_vec(), wd[nu..2 * nu].to_vec());
            let mut isgn = iwork.get_data()[..nu].to_vec();
            let rcond = sycon::<$t, _>(
                false, Some(e.get_data()), false, uplo, nu, a.get_data(), lda as usize,
                ipiv.get_data(), anorm, &mut x, &mut v,
                |v, x, est, kase, isave| {
                    let mut va = fa(v);
                    let mut xa = fa(x);
                    let mut ia = FortranArray::new(&isgn[..], &[nu]);
                    $lacn2(n, &mut va, &mut xa, &mut ia, est, kase, isave);
                    v.copy_from_slice(&va.get_data()[..nu]);
                    x.copy_from_slice(&xa.get_data()[..nu]);
                    isgn.copy_from_slice(&ia.get_data()[..nu]);
                },
            );
            let wm = work.get_data_mut();
            wm[..nu].copy_from_slice(&x);
            wm[nu..2 * nu].copy_from_slice(&v);
            iwork.get_data_mut()[..nu].copy_from_slice(&isgn);
            Ok(rcond)
        }
    };
}

sycon3_real!(
    /// Real Single Precision implementation of `sycon_3`
    ssycon_3,
    f32,
    slacn2
);
sycon3_real!(
    /// Real Double Precision implementation of `sycon_3`
    dsycon_3,
    f64,
    dlacn2
);

macro_rules! sycon3_complex {
    ($(#[$doc:meta])* $name:ident, $r:ty, $lacn2:ident, $herm:expr) => {
        $(#[$doc])*
        ///
        /// # Errors
        ///
        /// See the module docs. `anorm` is argument 7.
        pub fn $name(
            uplo: Uplo, n: i32, a: &FortranArray<Complex<$r>>, lda: i32,
            e: &FortranArray<Complex<$r>>, ipiv: &FortranArray<i32>, anorm: $r,
            work: &mut FortranArray<Complex<$r>>,
        ) -> Result<$r> {
            check_pos(n, lda, anorm < 0.0, 7)?;
            let nu = n as usize;
            if nu == 0 {
                return Ok(1.0);
            } else if anorm <= 0.0 {
                return Ok(0.0);
            }
            let wd = work.get_data();
            let (mut x, mut v) = (wd[..nu].to_vec(), wd[nu..2 * nu].to_vec());
            let rcond = sycon::<Complex<$r>, _>(
                false, Some(e.get_data()), $herm, uplo, nu, a.get_data(), lda as usize,
                ipiv.get_data(), anorm, &mut x, &mut v,
                |v, x, est, kase, isave| {
                    let mut va = fa(v);
                    let mut xa = fa(x);
                    $lacn2(n, &mut va, &mut xa, est, kase, isave);
                    v.copy_from_slice(&va.get_data()[..nu]);
                    x.copy_from_slice(&xa.get_data()[..nu]);
                },
            );
            let wm = work.get_data_mut();
            wm[..nu].copy_from_slice(&x);
            wm[nu..2 * nu].copy_from_slice(&v);
            Ok(rcond)
        }
    };
}

sycon3_complex!(
    /// Complex Single Precision implementation of `sycon_3` (symmetric)
    csycon_3,
    f32,
    clacn2,
    false
);
sycon3_complex!(
    /// Complex Double Precision implementation of `sycon_3` (symmetric)
    zsycon_3,
    f64,
    zlacn2,
    false
);
sycon3_complex!(
    /// Complex Single Precision implementation of `hecon_3` (Hermitian)
    checon_3,
    f32,
    clacn2,
    true
);
sycon3_complex!(
    /// Complex Double Precision implementation of `hecon_3` (Hermitian)
    zhecon_3,
    f64,
    zlacn2,
    true
);
