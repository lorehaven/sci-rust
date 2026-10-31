//! Blocked rook Bunch-Kaufman: `sytrf_rook`.
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! Computes `A = U·D·Uᵀ` or `A = L·D·Lᵀ` (`Uᴴ`, `Lᴴ` for `hetrf_rook`) with
//! the bounded Bunch-Kaufman pivoting method, in blocks of `nb` columns via
//! [`crate::lasyf_rook`] and finishing with [`crate::sytf2_rook`].
//!
//! # Arguments
//! - `uplo`, `n`, `a`, `lda`: The matrix; overwritten by the factors.
//! - `ipiv`: `[out]` the pivot details.
//! - `work`: Scratch of at least 1 entry; `n * nb` (see the `*_work_size`
//!   functions) allows the preferred block size, a shorter buffer reduces
//!   `nb` as the reference's `LWORK` logic does. On exit `work(1)` holds the
//!   optimal length.
//!
//! # Errors
//! Validates `n` (2), `lda` (4) and that `work` is not empty (7).
//!
//! # Returns
//! `Ok(0)` on success; `Ok(i)` if `D(i,i)` is exactly zero.

#![allow(
    clippy::cast_lossless,
    clippy::needless_late_init,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::type_complexity,
    clippy::similar_names
)]

use fortran_array::prelude::*;
use num::complex::Complex;

use crate::error::{LapackError, Result};
use crate::helpers::jsv::Jsv;
use crate::ilaenv::ilaenv;
use crate::lamch::{MachineParam, dlamch, slamch};
use crate::lasyf_rook::lasyf_rook;
use crate::options::Uplo;
use crate::pttrf::PtElem;
use crate::sytf2::check;
use crate::sytf2_rook::sytf2_rook;

fn uplo_str(uplo: Uplo) -> &'static str {
    if uplo == Uplo::Upper { "U" } else { "L" }
}

macro_rules! sytrf_rook_wrapper {
    ($(#[$doc:meta])* $name:ident, $size:ident, $t:ty, $herm:expr, $sname:expr, $lam:ident) => {
        $(#[$doc])*
        ///
        /// # Errors
        ///
        /// See the module docs.
        pub fn $name(
            uplo: Uplo, n: i32, a: &mut FortranArray<$t>, lda: i32, ipiv: &mut FortranArray<i32>,
            work: &mut FortranArray<$t>,
        ) -> Result<i32> {
            check(n, lda)?;
            if work.get_data().is_empty() {
                return Err(LapackError::invalid_argument(7, "LWORK must be at least 1"));
            }
            let lwork = work.get_data().len();
            Ok(sytrf_rook::<$t>(
                $herm, $sname, uplo, n as usize, a.get_data_mut(), lda as usize,
                ipiv.get_data_mut(), work.get_data_mut(), lwork, $lam(MachineParam::SafeMin),
            ))
        }

        /// The `work` length that lets the blocked code use the preferred
        /// block size (the reference's workspace query).
        #[must_use]
        pub fn $size(uplo: Uplo, n: i32) -> usize {
            let nb = ilaenv(1, $sname, uplo_str(uplo), n, -1, -1, -1);
            1.max(n.max(0) as usize * nb.max(0) as usize)
        }
    };
}

sytrf_rook_wrapper!(
    /// Real Single Precision implementation of `sytrf_rook`
    ssytrf_rook, ssytrf_rook_work_size, f32, false, "SSYTRF_ROOK", slamch
);
sytrf_rook_wrapper!(
    /// Real Double Precision implementation of `sytrf_rook`
    dsytrf_rook, dsytrf_rook_work_size, f64, false, "DSYTRF_ROOK", dlamch
);
sytrf_rook_wrapper!(
    /// Complex Single Precision implementation of `sytrf_rook` (symmetric)
    csytrf_rook, csytrf_rook_work_size, Complex<f32>, false, "CSYTRF_ROOK", slamch
);
sytrf_rook_wrapper!(
    /// Complex Double Precision implementation of `sytrf_rook` (symmetric)
    zsytrf_rook, zsytrf_rook_work_size, Complex<f64>, false, "ZSYTRF_ROOK", dlamch
);
sytrf_rook_wrapper!(
    /// Complex Single Precision implementation of `hetrf_rook` (Hermitian)
    chetrf_rook, chetrf_rook_work_size, Complex<f32>, true, "CHETRF_ROOK", slamch
);
sytrf_rook_wrapper!(
    /// Complex Double Precision implementation of `hetrf_rook` (Hermitian)
    zhetrf_rook, zhetrf_rook_work_size, Complex<f64>, true, "ZHETRF_ROOK", dlamch
);

/// The blocked driver; returns `INFO`.
pub(crate) fn sytrf_rook<T>(
    herm: bool,
    name: &str,
    uplo: Uplo,
    n: usize,
    a: &mut [T],
    lda: usize,
    ipiv: &mut [i32],
    work: &mut [T],
    lwork: usize,
    sfmin: T::Real,
) -> i32
where
    T: PtElem + Jsv,
    T::Real: num::Float,
{
    let upper = uplo == Uplo::Upper;
    let ni = n as i32;
    let mut nb = ilaenv(1, name, uplo_str(uplo), ni, -1, -1, -1);
    let lwkopt = 1.max(n as i64 * nb as i64);
    let mut nbmin = 2;
    let ldwork = n;
    if nb > 1 && nb < ni {
        let iws = ldwork as i64 * nb as i64;
        if (lwork as i64) < iws {
            nb = 1.max((lwork / ldwork) as i32);
            nbmin = 2.max(ilaenv(2, name, uplo_str(uplo), ni, -1, -1, -1));
        }
    }
    if nb < nbmin {
        nb = ni;
    }
    let nbu = nb.max(0) as usize;
    let mut info = 0i32;
    if upper {
        let mut k = n;
        while k >= 1 {
            let (kb, iinfo);
            if k > nbu {
                let r = lasyf_rook::<T>(herm, uplo, k, nbu, a, lda, ipiv, work, ldwork, sfmin);
                kb = r.0 as usize;
                iinfo = r.1;
            } else {
                iinfo = sytf2_rook::<T>(herm, uplo, k, a, lda, ipiv, sfmin);
                kb = k;
            }
            if info == 0 && iinfo > 0 {
                info = iinfo;
            }
            if kb >= k {
                break;
            }
            k -= kb;
        }
    } else {
        let mut k = 1usize;
        while k <= n {
            let (kb, iinfo);
            let off = (k - 1) + (k - 1) * lda;
            if k + nbu <= n {
                let r = lasyf_rook::<T>(
                    herm,
                    uplo,
                    n - k + 1,
                    nbu,
                    &mut a[off..],
                    lda,
                    &mut ipiv[k - 1..],
                    work,
                    ldwork,
                    sfmin,
                );
                kb = r.0 as usize;
                iinfo = r.1;
            } else {
                iinfo = sytf2_rook::<T>(
                    herm,
                    uplo,
                    n - k + 1,
                    &mut a[off..],
                    lda,
                    &mut ipiv[k - 1..],
                    sfmin,
                );
                kb = n - k + 1;
            }
            if info == 0 && iinfo > 0 {
                info = iinfo + k as i32 - 1;
            }
            for j in k..k + kb {
                if ipiv[j - 1] > 0 {
                    ipiv[j - 1] += k as i32 - 1;
                } else {
                    ipiv[j - 1] -= k as i32 - 1;
                }
            }
            k += kb;
        }
    }
    work[0] = T::from_real(<T::Real as num::NumCast>::from(lwkopt).unwrap());
    info
}
