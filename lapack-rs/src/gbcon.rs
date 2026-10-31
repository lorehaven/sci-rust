//! Condition estimate of a general band matrix from its LU factors (`gbcon`).
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! `gbcon` estimates `1 / (‖A‖ · ‖A⁻¹‖)` in the 1-norm or infinity-norm using
//! the factorization from [`crate::gbtrf`].
//!
//! # Arguments
//! - `norm`: [`Norm::One`] or [`Norm::Inf`].
//! - `n`, `kl`, `ku`, `ab`, `ldab`, `ipiv`: The order, bandwidths and LU factors.
//! - `anorm`: The norm of the original matrix.
//! - `work`: `3n` (real) / `2n` (complex); `iwork` (`n`, real) / `rwork`
//!   (`n`, complex).
//!
//! # Errors
//! Validates `norm` (1), `n` (2), `kl` (3), `ku` (4), `ldab` (6) and `anorm`
//! (8, negative).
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

use crate::blas::axpy::axpy_loop;
use crate::blas::dot::dot;
use crate::csrscl::{csrscl, zdrscl};
use crate::error::{LapackError, Result};
use crate::helpers::blocks::vget;
use crate::helpers::jacobi::Ops;
use crate::helpers::jsv::Jsv;
use crate::helpers::rfs::fa;
use crate::lacn2::{clacn2, dlacn2, slacn2, zlacn2};
use crate::ladiv::{cladiv, zladiv};
use crate::latbs::latbs;
use crate::options::{Diag, Norm, Trans, Uplo};
use crate::rscl::{drscl, srscl};

const fn check(norm: Norm, n: i32, kl: i32, ku: i32, ldab: i32, anorm_neg: bool) -> Result<bool> {
    let one = match norm {
        Norm::One => true,
        Norm::Inf => false,
        _ => return Err(LapackError::invalid_argument(1, "NORM must be One or Inf")),
    };
    if n < 0 {
        return Err(LapackError::invalid_argument(2, "N must be non-negative"));
    } else if kl < 0 {
        return Err(LapackError::invalid_argument(3, "KL must be non-negative"));
    } else if ku < 0 {
        return Err(LapackError::invalid_argument(4, "KU must be non-negative"));
    } else if ldab < 2 * kl + ku + 1 {
        return Err(LapackError::invalid_argument(
            6,
            "LDAB must be at least 2*KL + KU + 1",
        ));
    } else if anorm_neg {
        return Err(LapackError::invalid_argument(
            8,
            "ANORM must be non-negative",
        ));
    }
    Ok(one)
}

macro_rules! gbcon_real {
    ($(#[$doc:meta])* $name:ident, $t:ty, $lacn2:ident, $rscl:ident) => {
        $(#[$doc])*
        ///
        /// # Errors
        ///
        /// See the module docs.
        pub fn $name(
            norm: Norm, n: i32, kl: i32, ku: i32, ab: &FortranArray<$t>, ldab: i32, ipiv: &FortranArray<i32>,
            anorm: $t, work: &mut FortranArray<$t>, iwork: &mut FortranArray<i32>,
        ) -> Result<$t> {
            let onenrm = check(norm, n, kl, ku, ldab, anorm < 0.0)?;
            let nu = n as usize;
            if nu == 0 {
                return Ok(1.0);
            } else if anorm == 0.0 {
                return Ok(0.0);
            }
            let wd = work.get_data();
            let (mut x, mut v, mut cn) = (wd[..nu].to_vec(), wd[nu..2 * nu].to_vec(), wd[2 * nu..3 * nu].to_vec());
            let mut isgn = iwork.get_data()[..nu].to_vec();
            let rcond = gbcon::<$t, _, _>(
                onenrm, false, n, kl, ku, ab, ldab, ipiv.get_data(), anorm, &mut x, &mut v, &mut cn,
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

gbcon_real!(
    /// Real Single Precision implementation of gbcon
    sgbcon,
    f32,
    slacn2,
    srscl
);
gbcon_real!(
    /// Real Double Precision implementation of gbcon
    dgbcon,
    f64,
    dlacn2,
    drscl
);

macro_rules! gbcon_complex {
    ($(#[$doc:meta])* $name:ident, $r:ty, $lacn2:ident, $rscl:ident, $ladiv:ident) => {
        $(#[$doc])*
        ///
        /// # Errors
        ///
        /// See the module docs.
        pub fn $name(
            norm: Norm, n: i32, kl: i32, ku: i32, ab: &FortranArray<Complex<$r>>, ldab: i32,
            ipiv: &FortranArray<i32>, anorm: $r, work: &mut FortranArray<Complex<$r>>,
            rwork: &mut FortranArray<$r>,
        ) -> Result<$r> {
            let onenrm = check(norm, n, kl, ku, ldab, anorm < 0.0)?;
            let nu = n as usize;
            if nu == 0 {
                return Ok(1.0);
            } else if anorm == 0.0 {
                return Ok(0.0);
            }
            let wd = work.get_data();
            let (mut x, mut v) = (wd[..nu].to_vec(), wd[nu..2 * nu].to_vec());
            let mut cn = rwork.get_data()[..nu].to_vec();
            let rcond = gbcon::<Complex<$r>, _, _>(
                onenrm, true, n, kl, ku, ab, ldab, ipiv.get_data(), anorm, &mut x, &mut v, &mut cn,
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

gbcon_complex!(
    /// Complex Single Precision implementation of gbcon
    cgbcon,
    f32,
    clacn2,
    csrscl,
    cladiv
);
gbcon_complex!(
    /// Complex Double Precision implementation of gbcon
    zgbcon,
    f64,
    zlacn2,
    zdrscl,
    zladiv
);

fn gbcon<T, L, S>(
    onenrm: bool,
    cx: bool,
    n: i32,
    kl: i32,
    ku: i32,
    ab: &FortranArray<T>,
    ldab: i32,
    ipiv: &[i32],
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
    let nu = n as usize;
    let (klu, kuu, ldabu) = (kl as usize, ku as usize, ldab as usize);
    let kd = kuu + klu + 1;
    let lnoti = kl > 0;
    let kase1 = if onenrm { 1 } else { 2 };
    let mut ainvnm = zero;
    let mut normin = false;
    let mut kase = 0;
    let mut isave = [0i32; 3];
    let abd = ab.get_data();
    let neg = |z: T| z.scale_real(-one);
    loop {
        lacn2(v, x, &mut ainvnm, &mut kase, &mut isave);
        if kase == 0 {
            break;
        }
        let scale;
        if kase == kase1 {
            if lnoti {
                for j in 1..nu {
                    let lm = klu.min(nu - j);
                    let jp = ipiv[j - 1] as usize;
                    let t = x[jp - 1];
                    if jp != j {
                        x[jp - 1] = x[j - 1];
                        x[j - 1] = t;
                    }
                    let o = kd + (j - 1) * ldabu;
                    axpy_loop(neg(t), &abd[o..o + lm], &mut x[j..j + lm]);
                }
            }
            scale = latbs::<T>(
                cx,
                Uplo::Upper,
                Trans::NoTranspose,
                Diag::NonUnit,
                normin,
                nu,
                klu + kuu,
                ab,
                ldabu,
                x,
                cn,
                ladiv,
            );
        } else {
            let tr = if cx {
                Trans::ConjugateTranspose
            } else {
                Trans::Transpose
            };
            scale = latbs::<T>(
                cx,
                Uplo::Upper,
                tr,
                Diag::NonUnit,
                normin,
                nu,
                klu + kuu,
                ab,
                ldabu,
                x,
                cn,
                ladiv,
            );
            if lnoti {
                for j in (1..nu).rev() {
                    let lm = klu.min(nu - j);
                    let av = vget(abd, kd + (j - 1) * ldabu, 1, lm);
                    let xv = vget(x, j, 1, lm);
                    x[j - 1] = x[j - 1] - dot(lm as i32, &av, 1, &xv, 1, cx);
                    let jp = ipiv[j - 1] as usize;
                    if jp != j {
                        x.swap(jp - 1, j - 1);
                    }
                }
            }
        }
        normin = true;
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
