//! Packed Cholesky routines (`pptrf`, `pptrs`, `pptri`, `ppsv`, `ppequ`).
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! The packed-storage counterparts of `potrf`, `potrs`, `potri`, `posv` and
//! `poequ`: `pptrf` computes `A = Uᴴ·U` or `L·Lᴴ`, `pptrs` solves with the
//! factor, `pptri` forms the inverse from it, `ppsv` does both of the first
//! two and `ppequ` computes the diagonal scaling.
//!
//! # Arguments
//! - `uplo`, `n`, `ap`: The packed triangle (by columns).
//! - `nrhs`, `b`, `ldb`: Right hand sides.
//! - `s`, `scond`, `amax` (`ppequ`): The scale factors and their statistics.
//!
//! # Errors
//! `pptrf`/`pptri`: `n` (2). `pptrs`/`ppsv`: `n` (2), `nrhs` (3), `ldb` (6).
//! `ppequ`: `n` (2).
//!
//! # Returns
//! `Ok(0)` on success; `Ok(i)` if the leading minor of order `i` is not
//! positive definite (`pptrf`, `ppsv`) or the inverse could not be formed
//! (`pptri`), or the `i`-th diagonal entry is not positive (`ppequ`).

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::too_many_arguments,
    clippy::many_single_char_names,
    clippy::similar_names,
    clippy::float_cmp,
    clippy::needless_late_init
)]

use crate::helpers::GfMaxMin;
use fortran_array::prelude::*;
use num_core::Float;
use num_core::complex::Complex;

use crate::blas::dot::dot;
use crate::error::{LapackError, Result};
use crate::helpers::blocks::vector;
use crate::helpers::packed::{plen, scal_real, spr_s, tpmv_s, tpsv_s, tpsv_x};
use crate::options::{Diag, Trans, Uplo};
use crate::tptri::tptri_kernel;

const fn ctrans(cx: bool) -> Trans {
    if cx {
        Trans::ConjugateTranspose
    } else {
        Trans::Transpose
    }
}

/// `xDOT(n, x, 1, x, 1)` / `xDOTC` on a slice.
fn dotself<T: Scalar + Number>(cx: bool, buf: &[T], off: usize, n: usize) -> T {
    let x = vector(&buf[off..off + n]);
    dot(n as i32, &x, 1, &x, 1, cx)
}

/// `pptrf` kernel; returns `info`.
pub(crate) fn pptrf_kernel<T: Scalar + Number>(cx: bool, uplo: Uplo, n: usize, ap: &mut [T]) -> i32
where
    T::Real: Float,
{
    let (zr, one) = (
        <T::Real as num_core::Zero>::zero(),
        <T::Real as num_core::One>::one(),
    );
    let ct = ctrans(cx);
    if uplo == Uplo::Upper {
        let mut jj = 0;
        for j in 1..=n {
            let jc = jj + 1;
            jj += j;
            if j > 1 {
                // DTPSV('Upper', ct, 'Non-unit', J-1, AP, AP(JC), 1)
                let mut buf = ap[..plen(j - 1)].to_vec();
                let xo = buf.len();
                buf.extend_from_slice(&ap[jc - 1..jc - 1 + j - 1]);
                tpsv_s(Uplo::Upper, ct, Diag::NonUnit, j - 1, &mut buf, 0, xo);
                ap[jc - 1..jc - 1 + j - 1].copy_from_slice(&buf[xo..xo + j - 1]);
            }
            let d = if j > 1 {
                dotself(cx, ap, jc - 1, j - 1)
            } else {
                T::zero()
            };
            let ajj = ap[jj - 1].real_part() - d.real_part();
            if ajj <= zr {
                ap[jj - 1] = T::from_real(ajj);
                return j as i32;
            }
            ap[jj - 1] = T::from_real(ajj.sqrt());
        }
    } else {
        let mut jj = 1;
        for j in 1..=n {
            let mut ajj = ap[jj - 1].real_part();
            if ajj <= zr {
                ap[jj - 1] = T::from_real(ajj);
                return j as i32;
            }
            ajj = ajj.sqrt();
            ap[jj - 1] = T::from_real(ajj);
            if j < n {
                scal_real(ap, jj, n - j, one / ajj);
                spr_s(
                    cx,
                    Uplo::Lower,
                    n - j,
                    T::from_real(-one),
                    ap,
                    jj,
                    jj + n - j,
                );
                jj += n - j + 1;
            }
        }
    }
    0
}

/// `pptrs` kernel.
pub(crate) fn pptrs_kernel<T: Scalar + Number>(
    cx: bool,
    uplo: Uplo,
    n: usize,
    nrhs: usize,
    ap: &[T],
    b: &mut [T],
    ldb: usize,
) {
    if n == 0 || nrhs == 0 {
        return;
    }
    let ct = ctrans(cx);
    let nn = Trans::NoTranspose;
    for i in 0..nrhs {
        if uplo == Uplo::Upper {
            tpsv_x(Uplo::Upper, ct, Diag::NonUnit, n, ap, 0, b, i * ldb, 1);
            tpsv_x(Uplo::Upper, nn, Diag::NonUnit, n, ap, 0, b, i * ldb, 1);
        } else {
            tpsv_x(Uplo::Lower, nn, Diag::NonUnit, n, ap, 0, b, i * ldb, 1);
            tpsv_x(Uplo::Lower, ct, Diag::NonUnit, n, ap, 0, b, i * ldb, 1);
        }
    }
}

/// `pptri` kernel; returns `info`.
pub(crate) fn pptri_kernel<T: Scalar + Number>(
    cx: bool,
    uplo: Uplo,
    n: usize,
    ap: &mut [T],
) -> i32 {
    if n == 0 {
        return 0;
    }
    let info = tptri_kernel(uplo, Diag::NonUnit, n, ap);
    if info > 0 {
        return info;
    }
    let one = <T::Real as num_core::One>::one();
    let ct = ctrans(cx);
    if uplo == Uplo::Upper {
        let mut jj = 0;
        for j in 1..=n {
            let jc = jj + 1;
            jj += j;
            if j > 1 {
                // DSPR('Upper', J-1, ONE, AP(JC), 1, AP)
                let x = ap[jc - 1..jc - 1 + j - 1].to_vec();
                let mut buf = ap[..plen(j - 1)].to_vec();
                let xo = buf.len();
                buf.extend_from_slice(&x);
                spr_s(cx, Uplo::Upper, j - 1, T::from_real(one), &mut buf, xo, 0);
                ap[..plen(j - 1)].copy_from_slice(&buf[..plen(j - 1)]);
            }
            let ajj = ap[jj - 1].real_part();
            scal_real(ap, jc - 1, j, ajj);
        }
    } else {
        let mut jj = 1;
        for j in 1..=n {
            let jjn = jj + n - j + 1;
            let d = dotself(cx, ap, jj - 1, n - j + 1);
            ap[jj - 1] = T::from_real(d.real_part());
            if j < n {
                let mut buf = ap[jjn - 1..jjn - 1 + plen(n - j)].to_vec();
                let xo = buf.len();
                buf.extend_from_slice(&ap[jj..jj + n - j]);
                tpmv_s(Uplo::Lower, ct, Diag::NonUnit, n - j, &mut buf, 0, xo);
                ap[jj..jj + n - j].copy_from_slice(&buf[xo..xo + n - j]);
            }
            jj = jjn;
        }
    }
    0
}

/// `ppequ` kernel; returns `(info, scond, amax)`.
pub(crate) fn ppequ_kernel<T: Scalar + Number>(
    uplo: Uplo,
    n: usize,
    ap: &[T],
    s: &mut [T::Real],
) -> (i32, T::Real, T::Real)
where
    T::Real: Float,
{
    let (zr, one) = (
        <T::Real as num_core::Zero>::zero(),
        <T::Real as num_core::One>::one(),
    );
    if n == 0 {
        return (0, one, zr);
    }
    s[0] = ap[0].real_part();
    let mut smin = s[0];
    let mut amax = s[0];
    let mut jj = 1;
    for i in 2..=n {
        jj += if uplo == Uplo::Upper { i } else { n - i + 2 };
        s[i - 1] = ap[jj - 1].real_part();
        smin = smin.min(s[i - 1]);
        amax = amax.gmax(s[i - 1]);
    }
    let mut scond = zr;
    if smin <= zr {
        for i in 1..=n {
            if s[i - 1] <= zr {
                return (i as i32, scond, amax);
            }
        }
    } else {
        for v in &mut s[..n] {
            *v = one / v.sqrt();
        }
        scond = smin.sqrt() / amax.sqrt();
    }
    (0, scond, amax)
}

macro_rules! pp_wrappers {
    ($t:ty, $cx:expr, $r:ty, $trf:ident, $trs:ident, $tri:ident, $sv:ident, $equ:ident, $pf:expr) => {
        /// Cholesky factorization of a packed positive definite matrix.
        ///
        /// # Errors
        ///
        /// See the module docs.
        pub fn $trf(uplo: Uplo, n: i32, ap: &mut FortranArray<$t>) -> Result<i32> {
            if n < 0 {
                return Err(LapackError::invalid_argument(2, "N must be non-negative"));
            }
            Ok(pptrf_kernel::<$t>($cx, uplo, n as usize, ap.get_data_mut()))
        }

        /// Solves with the packed Cholesky factor.
        ///
        /// # Errors
        ///
        /// See the module docs.
        pub fn $trs(
            uplo: Uplo,
            n: i32,
            nrhs: i32,
            ap: &FortranArray<$t>,
            b: &mut FortranArray<$t>,
            ldb: i32,
        ) -> Result<()> {
            check_trs(n, nrhs, ldb)?;
            pptrs_kernel::<$t>(
                $cx,
                uplo,
                n as usize,
                nrhs as usize,
                ap.get_data(),
                b.get_data_mut(),
                ldb as usize,
            );
            Ok(())
        }

        /// Inverse of a packed positive definite matrix from its Cholesky factor.
        ///
        /// # Errors
        ///
        /// See the module docs.
        pub fn $tri(uplo: Uplo, n: i32, ap: &mut FortranArray<$t>) -> Result<i32> {
            if n < 0 {
                return Err(LapackError::invalid_argument(2, "N must be non-negative"));
            }
            Ok(pptri_kernel::<$t>($cx, uplo, n as usize, ap.get_data_mut()))
        }

        /// Factors and solves a packed positive definite system.
        ///
        /// # Errors
        ///
        /// See the module docs.
        pub fn $sv(
            uplo: Uplo,
            n: i32,
            nrhs: i32,
            ap: &mut FortranArray<$t>,
            b: &mut FortranArray<$t>,
            ldb: i32,
        ) -> Result<i32> {
            check_trs(n, nrhs, ldb)?;
            let info = pptrf_kernel::<$t>($cx, uplo, n as usize, ap.get_data_mut());
            if info == 0 {
                pptrs_kernel::<$t>(
                    $cx,
                    uplo,
                    n as usize,
                    nrhs as usize,
                    ap.get_data(),
                    b.get_data_mut(),
                    ldb as usize,
                );
            }
            Ok(info)
        }

        /// Row and column scalings that equilibrate a packed positive definite matrix.
        ///
        /// # Errors
        ///
        /// See the module docs.
        pub fn $equ(
            uplo: Uplo,
            n: i32,
            ap: &FortranArray<$t>,
            s: &mut FortranArray<$r>,
            scond: &mut $r,
            amax: &mut $r,
        ) -> Result<i32> {
            if n < 0 {
                return Err(LapackError::invalid_argument(2, "N must be non-negative"));
            }
            let (info, sc, am) =
                ppequ_kernel::<$t>(uplo, n as usize, ap.get_data(), s.get_data_mut());
            *scond = sc;
            *amax = am;
            Ok(info)
        }
    };
}

fn check_trs(n: i32, nrhs: i32, ldb: i32) -> Result<()> {
    if n < 0 {
        return Err(LapackError::invalid_argument(2, "N must be non-negative"));
    } else if nrhs < 0 {
        return Err(LapackError::invalid_argument(
            3,
            "NRHS must be non-negative",
        ));
    } else if ldb < 1.max(n) {
        return Err(LapackError::invalid_argument(
            6,
            "LDB must be at least max(1, N)",
        ));
    }
    Ok(())
}

pp_wrappers!(f32, false, f32, spptrf, spptrs, spptri, sppsv, sppequ, "S");
pp_wrappers!(f64, false, f64, dpptrf, dpptrs, dpptri, dppsv, dppequ, "D");
pp_wrappers!(
    Complex<f32>,
    true,
    f32,
    cpptrf,
    cpptrs,
    cpptri,
    cppsv,
    cppequ,
    "C"
);
pp_wrappers!(
    Complex<f64>,
    true,
    f64,
    zpptrf,
    zpptrs,
    zpptri,
    zppsv,
    zppequ,
    "Z"
);
