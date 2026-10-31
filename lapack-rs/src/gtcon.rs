//! Estimates the reciprocal condition number of a general tridiagonal matrix
//! from its LU factorization (`sgtcon`, `dgtcon`, `cgtcon`, `zgtcon`).
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! `gtcon` estimates `1 / (‖A‖ · ‖A⁻¹‖)` in the 1-norm or infinity-norm using
//! the factorization from [`crate::gttrf`]; `‖A⁻¹‖` is estimated by
//! [`crate::lacn2`].
//!
//! # Arguments
//! - `norm`: [`Norm::One`] or [`Norm::Inf`].
//! - `n`, `dl`, `d`, `du`, `du2`, `ipiv`: The order and the LU factors.
//! - `anorm`: The norm of the original matrix.
//! - `work`: `2n` entries; `iwork` (`n`, real routines only).
//!
//! # Errors
//! Validates `norm` (1), `n` (2) and `anorm` (8, negative).
//!
//! # Returns
//! The reciprocal condition number (`0` if a diagonal entry of `U` is zero).

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::float_cmp,
    clippy::if_not_else,
    clippy::needless_range_loop,
    clippy::too_many_arguments
)]

use fortran_array::prelude::*;
use num_core::complex::Complex;

use crate::error::{LapackError, Result};
use crate::gttrs::gtts2;
use crate::helpers::rfs::fa;
use crate::lacn2::{clacn2, dlacn2, slacn2, zlacn2};
use crate::options::Norm;

const fn check(norm: Norm, n: i32, anorm_neg: bool) -> Result<bool> {
    let one = match norm {
        Norm::One => true,
        Norm::Inf => false,
        _ => return Err(LapackError::invalid_argument(1, "NORM must be One or Inf")),
    };
    if n < 0 {
        return Err(LapackError::invalid_argument(2, "N must be non-negative"));
    }
    if anorm_neg {
        return Err(LapackError::invalid_argument(
            8,
            "ANORM must be non-negative",
        ));
    }
    Ok(one)
}

macro_rules! gtcon_real {
    ($(#[$doc:meta])* $name:ident, $t:ty, $lacn2:ident) => {
        $(#[$doc])*
        ///
        /// # Errors
        ///
        /// See the module docs.
        pub fn $name(
            norm: Norm, n: i32, dl: &FortranArray<$t>, d: &FortranArray<$t>, du: &FortranArray<$t>,
            du2: &FortranArray<$t>, ipiv: &FortranArray<i32>, anorm: $t, work: &mut FortranArray<$t>,
            iwork: &mut FortranArray<i32>,
        ) -> Result<$t> {
            let onenrm = check(norm, n, anorm < 0.0)?;
            let nu = n as usize;
            if nu == 0 {
                return Ok(1.0);
            } else if anorm == 0.0 {
                return Ok(0.0);
            }
            if d.get_data()[..nu].iter().any(|&x| x == 0.0) {
                return Ok(0.0);
            }
            let wd = work.get_data();
            let mut x = wd[..nu].to_vec();
            let mut v = wd[nu..2 * nu].to_vec();
            let mut isgn = iwork.get_data()[..nu].to_vec();
            let rcond = gtcon(
                onenrm, nu, dl.get_data(), d.get_data(), du.get_data(), du2.get_data(), ipiv.get_data(), anorm,
                false, &mut x, &mut v, |v, x, est, kase, isave| {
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

gtcon_real!(
    /// Real Single Precision implementation of gtcon
    sgtcon,
    f32,
    slacn2
);
gtcon_real!(
    /// Real Double Precision implementation of gtcon
    dgtcon,
    f64,
    dlacn2
);

macro_rules! gtcon_complex {
    ($(#[$doc:meta])* $name:ident, $r:ty, $lacn2:ident) => {
        $(#[$doc])*
        ///
        /// # Errors
        ///
        /// See the module docs.
        pub fn $name(
            norm: Norm, n: i32, dl: &FortranArray<Complex<$r>>, d: &FortranArray<Complex<$r>>,
            du: &FortranArray<Complex<$r>>, du2: &FortranArray<Complex<$r>>, ipiv: &FortranArray<i32>,
            anorm: $r, work: &mut FortranArray<Complex<$r>>,
        ) -> Result<$r> {
            let onenrm = check(norm, n, anorm < 0.0)?;
            let nu = n as usize;
            if nu == 0 {
                return Ok(1.0);
            } else if anorm == 0.0 {
                return Ok(0.0);
            }
            let z = Complex::new(0.0, 0.0);
            if d.get_data()[..nu].iter().any(|&x| x == z) {
                return Ok(0.0);
            }
            let wd = work.get_data();
            let mut x = wd[..nu].to_vec();
            let mut v = wd[nu..2 * nu].to_vec();
            let rcond = gtcon(
                onenrm, nu, dl.get_data(), d.get_data(), du.get_data(), du2.get_data(), ipiv.get_data(), anorm,
                true, &mut x, &mut v, |v, x, est, kase, isave| {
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

gtcon_complex!(
    /// Complex Single Precision implementation of gtcon
    cgtcon,
    f32,
    clacn2
);
gtcon_complex!(
    /// Complex Double Precision implementation of gtcon
    zgtcon,
    f64,
    zlacn2
);

/// The estimation loop; `x` and `v` are the reference's `WORK(1..n)` and
/// `WORK(n+1..2n)`.
fn gtcon<T, L>(
    onenrm: bool,
    n: usize,
    dl: &[T],
    d: &[T],
    du: &[T],
    du2: &[T],
    ipiv: &[i32],
    anorm: T::Real,
    complex: bool,
    x: &mut [T],
    v: &mut [T],
    mut lacn2: L,
) -> T::Real
where
    T: Scalar + Number,
    L: FnMut(&mut [T], &mut [T], &mut T::Real, &mut i32, &mut [i32; 3]),
{
    let (zero, one) = (
        <T::Real as num_core::Zero>::zero(),
        <T::Real as num_core::One>::one(),
    );
    let mut ainvnm = zero;
    let kase1 = if onenrm { 1 } else { 2 };
    let (it_n, it_t) = if complex { (0, 2) } else { (0, 1) };
    let mut kase = 0;
    let mut isave = [0i32; 3];
    loop {
        lacn2(v, x, &mut ainvnm, &mut kase, &mut isave);
        if kase == 0 {
            break;
        }
        let it = if kase == kase1 { it_n } else { it_t };
        gtts2(it, n, 1, dl, d, du, du2, ipiv, x, n);
    }
    if ainvnm != zero {
        (one / ainvnm) / anorm
    } else {
        zero
    }
}
