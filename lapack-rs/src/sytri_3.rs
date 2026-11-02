//! Inverse from the rk Bunch-Kaufman: `sytri_3`.
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! Computes the inverse of `A` from the factorization computed by
//! `sytrf_rk` / `hetrf_rk`; `*_3x` is the blocked kernel that `*_3` calls with
//! the block size `nb`.
//!
//! # Arguments
//! - `uplo`, `n`, `a`, `lda`, `e`, `ipiv`: The factors; `a` is overwritten by
//!   the triangle of the inverse.
//! - `work`: `(n + nb + 1) * (nb + 3)` entries (see `*_work_size`).
//! - `nb` (`*_3x` only): The block size.
//!
//! # Errors
//! `*_3` validates `n` (2), `lda` (4) and the length of `work` (8); `*_3x`
//! validates `n` (2) and `lda` (4).
//!
//! # Returns
//! `Ok(0)` on success; `Ok(i)` if `D(i,i)` is exactly zero (singular).

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::similar_names,
    clippy::many_single_char_names,
    clippy::cognitive_complexity,
    clippy::needless_range_loop,
    clippy::float_cmp
)]

use fortran_array::prelude::*;
use num_core::complex::Complex;

use crate::blas::gemm::gemm;
use crate::blas::trmm::trmm;
use crate::error::{LapackError, Result};
use crate::helpers::blocks::blk;
use crate::helpers::win::{mview, mwview};
use crate::heswapr::{cheswapr, zheswapr};
use crate::ilaenv::ilaenv;
use crate::options::{Diag, Side, Trans, Uplo};
use crate::pttrf::PtElem;
use crate::syswapr::{csyswapr, dsyswapr, ssyswapr, zsyswapr};
use crate::trtri::trtri;

pub(crate) type Swapr<T> = fn(Uplo, i32, &mut FortranArray<T>, i32, i32, i32);

macro_rules! sytri_3_wrapper {
    ($(#[$doc:meta])* $name:ident, $namex:ident, $size:ident, $t:ty, $herm:expr, $sname:literal,
     $trname:literal, $swapr:ident) => {
        $(#[$doc])*
        ///
        /// # Errors
        ///
        /// See the module docs.
        pub fn $name(
            uplo: Uplo, n: i32, a: &mut FortranArray<$t>, lda: i32, e: &FortranArray<$t>,
            ipiv: &FortranArray<i32>, work: &mut FortranArray<$t>,
        ) -> Result<i32> {
            let lwork = work.get_data().len() as i32;
            let nb = 1.max(ilaenv(1, $sname, if uplo == Uplo::Upper { "U" } else { "L" }, n, -1, -1, -1));
            let lwkopt = if !$herm && n == 0 { 1 } else { (n + nb + 1) * (nb + 3) };
            if !$herm {
                work.get_data_mut()[0] = <$t as Scalar>::from_real(
                    <<$t as Scalar>::Real as num_core::NumCast>::from(lwkopt).unwrap(),
                );
            }
            if n < 0 {
                return Err(LapackError::invalid_argument(2, "N must be non-negative"));
            } else if lda < 1.max(n) {
                return Err(LapackError::invalid_argument(4, "LDA must be at least max(1, N)"));
            } else if lwork < lwkopt {
                return Err(LapackError::invalid_argument(8, "LWORK is too small"));
            }
            if $herm {
                work.get_data_mut()[0] = <$t as Scalar>::from_real(
                    <<$t as Scalar>::Real as num_core::NumCast>::from(lwkopt).unwrap(),
                );
            }
            if n == 0 {
                return Ok(0);
            }
            let info = sytri_3x::<$t>(
                $herm, uplo, n as usize, a, lda as usize, e.get_data(), ipiv.get_data(),
                work.get_data_mut(), nb as usize, $swapr, $trname, None,
            );
            work.get_data_mut()[0] = <$t as Scalar>::from_real(
                <<$t as Scalar>::Real as num_core::NumCast>::from(lwkopt).unwrap(),
            );
            Ok(info)
        }

        /// The blocked kernel with an explicit block size `nb` and a `work`
        /// of at least `(n + nb + 1) * (nb + 3)` entries.
        ///
        /// # Errors
        ///
        /// See the module docs.
        pub fn $namex(
            uplo: Uplo, n: i32, a: &mut FortranArray<$t>, lda: i32, e: &FortranArray<$t>,
            ipiv: &FortranArray<i32>, work: &mut FortranArray<$t>, nb: i32,
        ) -> Result<i32> {
            if n < 0 {
                return Err(LapackError::invalid_argument(2, "N must be non-negative"));
            } else if lda < 1.max(n) {
                return Err(LapackError::invalid_argument(4, "LDA must be at least max(1, N)"));
            }
            if n == 0 {
                return Ok(0);
            }
            Ok(sytri_3x::<$t>(
                $herm, uplo, n as usize, a, lda as usize, e.get_data(), ipiv.get_data(),
                work.get_data_mut(), nb.max(1) as usize, $swapr, $trname, None,
            ))
        }

        /// The `work` length the routine needs for the preferred block size.
        #[must_use]
        pub fn $size(uplo: Uplo, n: i32) -> usize {
            if !$herm && n == 0 {
                return 1;
            }
            let nb = 1.max(ilaenv(1, $sname, if uplo == Uplo::Upper { "U" } else { "L" }, n, -1, -1, -1));
            ((n + nb + 1) * (nb + 3)).max(0) as usize
        }
    };
}

sytri_3_wrapper!(
    /// Real Single Precision implementation of `sytri_3`
    ssytri_3,
    ssytri_3x,
    ssytri_3_work_size,
    f32,
    false,
    "SSYTRI_3",
    "STRTRI",
    ssyswapr
);
sytri_3_wrapper!(
    /// Real Double Precision implementation of `sytri_3`
    dsytri_3,
    dsytri_3x,
    dsytri_3_work_size,
    f64,
    false,
    "DSYTRI_3",
    "DTRTRI",
    dsyswapr
);
sytri_3_wrapper!(
    /// Complex Single Precision implementation of `sytri_3` (symmetric)
    csytri_3,
    csytri_3x,
    csytri_3_work_size,
    Complex<f32>,
    false,
    "CSYTRI_3",
    "CTRTRI",
    csyswapr
);
sytri_3_wrapper!(
    /// Complex Double Precision implementation of `sytri_3` (symmetric)
    zsytri_3,
    zsytri_3x,
    zsytri_3_work_size,
    Complex<f64>,
    false,
    "ZSYTRI_3",
    "ZTRTRI",
    zsyswapr
);
sytri_3_wrapper!(
    /// Complex Single Precision implementation of `hetri_3` (Hermitian)
    chetri_3,
    chetri_3x,
    chetri_3_work_size,
    Complex<f32>,
    true,
    "CHETRI_3",
    "CTRTRI",
    cheswapr
);
sytri_3_wrapper!(
    /// Complex Double Precision implementation of `hetri_3` (Hermitian)
    zhetri_3,
    zhetri_3x,
    zhetri_3_work_size,
    Complex<f64>,
    true,
    "ZHETRI_3",
    "ZTRTRI",
    zheswapr
);

#[allow(clippy::many_single_char_names)]
pub(crate) fn sytri_3x<T: PtElem>(
    herm: bool,
    uplo: Uplo,
    n: usize,
    a: &mut FortranArray<T>,
    lda: usize,
    e: &[T],
    ipiv: &[i32],
    work: &mut [T],
    nb: usize,
    swapr: Swapr<T>,
    trname: &str,
    v2: Option<bool>,
) -> i32 {
    let (zero, one) = (T::zero(), T::one());
    let rone = <T::Real as num_core::One>::one();
    let upper = uplo == Uplo::Upper;
    let ldw = n + nb + 1;
    let wi = |i: usize, j: usize| (i - 1) + (j - 1) * ldw;
    let ia = |i: usize, j: usize| (i - 1) + (j - 1) * lda;
    let cr = T::from_real;
    let neg = |z: T| z.scale_real(-rone);
    let trans = if herm {
        Trans::ConjugateTranspose
    } else {
        Trans::Transpose
    };
    if v2.is_none() {
        for k in 1..=n {
            work[wi(k, 1)] = e[k - 1];
        }
    }
    let diag_zero =
        |a: &FortranArray<T>, i: usize| ipiv[i - 1] > 0 && a.get_data()[ia(i, i)] == zero;
    if upper {
        for info in (1..=n).rev() {
            if diag_zero(a, info) {
                return info as i32;
            }
        }
    } else {
        for info in 1..=n {
            if diag_zero(a, info) {
                return info as i32;
            }
        }
    }
    let u11 = n;
    let invd = nb + 2;
    let _ = trtri(
        uplo,
        Diag::Unit,
        n as i32,
        a.get_data_mut(),
        lda as i32,
        trname,
    );
    // Inverse of D into WORK(:, INVD:INVD+1).
    let inv_1x1 = |a: &FortranArray<T>, k: usize| -> T {
        let akk = a.get_data()[ia(k, k)];
        if herm {
            cr(rone / akk.real_part())
        } else {
            one.fortran_div(akk)
        }
    };
    // Returns (w(k,invd), w(k+1 or k-1 ...)) pieces for a 2-by-2 block of rows
    // (p, q) with the off-diagonal in WORK(off,1).
    let two_by_two =
        |a: &FortranArray<T>, work: &[T], p: usize, q: usize, off: usize| -> (T, T, T) {
            // returns (inv_pp, inv_qq, inv_pq)
            let wo = work[wi(off, 1)];
            let (app, aqq) = (a.get_data()[ia(p, p)], a.get_data()[ia(q, q)]);
            if herm {
                let t = wo.modulus();
                let ak = app.real_part() / t;
                let akp1 = aqq.real_part() / t;
                let akkp1 = wo.fortran_div(cr(t));
                let d = cr(t * (ak * akp1 - rone));
                (
                    cr(akp1).fortran_div(d),
                    cr(ak).fortran_div(d),
                    neg(akkp1.fortran_div(d)),
                )
            } else {
                let t = wo;
                let ak = app.fortran_div(t);
                let akp1 = aqq.fortran_div(t);
                let akkp1 = wo.fortran_div(t);
                let d = t * (ak * akp1 - one);
                (
                    akp1.fortran_div(d),
                    ak.fortran_div(d),
                    neg(akkp1.fortran_div(d)),
                )
            }
        };
    if upper {
        let mut k = 1;
        while k <= n {
            if ipiv[k - 1] > 0 {
                work[wi(k, invd)] = inv_1x1(a, k);
                work[wi(k, invd + 1)] = zero;
            } else {
                // AK is A(K,K)/T, AKP1 is A(K+1,K+1)/T
                let (kk, k1k1, kk1) = two_by_two(a, work, k, k + 1, k + 1);
                work[wi(k, invd)] = kk;
                work[wi(k + 1, invd + 1)] = k1k1;
                work[wi(k, invd + 1)] = kk1;
                work[wi(k + 1, invd)] = if herm { kk1.conjugate() } else { kk1 };
                k += 1;
            }
            k += 1;
        }
        let mut cut = n;
        while cut > 0 {
            let mut nnb = nb;
            if cut <= nnb {
                nnb = cut;
            } else {
                let icount = (cut + 1 - nnb..=cut).filter(|&i| ipiv[i - 1] < 0).count();
                if icount % 2 == 1 {
                    nnb += 1;
                }
            }
            cut -= nnb;
            for i in 1..=cut {
                for j in 1..=nnb {
                    work[wi(i, j)] = a.get_data()[ia(i, cut + j)];
                }
            }
            for i in 1..=nnb {
                work[wi(u11 + i, i)] = one;
                for j in 1..i {
                    work[wi(u11 + i, j)] = zero;
                }
                for j in i + 1..=nnb {
                    work[wi(u11 + i, j)] = a.get_data()[ia(cut + i, cut + j)];
                }
            }
            let mut i = 1;
            while i <= cut {
                if ipiv[i - 1] > 0 {
                    for j in 1..=nnb {
                        work[wi(i, j)] = work[wi(i, invd)] * work[wi(i, j)];
                    }
                } else {
                    for j in 1..=nnb {
                        let u01_i_j = work[wi(i, j)];
                        let u01_ip1_j = work[wi(i + 1, j)];
                        work[wi(i, j)] =
                            work[wi(i, invd)] * u01_i_j + work[wi(i, invd + 1)] * u01_ip1_j;
                        work[wi(i + 1, j)] =
                            work[wi(i + 1, invd)] * u01_i_j + work[wi(i + 1, invd + 1)] * u01_ip1_j;
                    }
                    i += 1;
                }
                i += 1;
            }
            let mut i = 1;
            while i <= nnb {
                if ipiv[cut + i - 1] > 0 {
                    for j in i..=nnb {
                        work[wi(u11 + i, j)] = work[wi(cut + i, invd)] * work[wi(u11 + i, j)];
                    }
                } else {
                    for j in i..=nnb {
                        let u11_i_j = work[wi(u11 + i, j)];
                        let u11_ip1_j = work[wi(u11 + i + 1, j)];
                        work[wi(u11 + i, j)] = work[wi(cut + i, invd)] * work[wi(u11 + i, j)]
                            + work[wi(cut + i, invd + 1)] * work[wi(u11 + i + 1, j)];
                        work[wi(u11 + i + 1, j)] = work[wi(cut + i + 1, invd)] * u11_i_j
                            + work[wi(cut + i + 1, invd + 1)] * u11_ip1_j;
                    }
                    i += 1;
                }
                i += 1;
            }
            // WORK(U11+1.., 1..nnb) := U11ᵀ·WORK(U11+1.., 1..nnb)
            {
                let (am, lam) = (
                    mview(
                        a.get_data(),
                        (ia(cut + 1, cut + 1)) as i32,
                        lda as i32,
                        nnb as i32,
                    ),
                    lda as i32,
                );
                let (mut bm, lbm) = (
                    mwview(work, (wi(u11 + 1, 1)) as i32, ldw as i32, nnb as i32),
                    ldw as i32,
                );
                let _ = trmm(
                    Side::Left,
                    Uplo::Upper,
                    trans,
                    Diag::Unit,
                    nnb as i32,
                    nnb as i32,
                    one,
                    &am,
                    lam,
                    &mut bm,
                    lbm,
                );
            }
            for i in 1..=nnb {
                for j in i..=nnb {
                    a.get_data_mut()[ia(cut + i, cut + j)] = work[wi(u11 + i, j)];
                }
            }
            if cut > 0 {
                let (am, lam) = (
                    mview(
                        a.get_data(),
                        (ia(1, cut + 1)) as i32,
                        lda as i32,
                        nnb as i32,
                    ),
                    lda as i32,
                );
                let (wm, lwm) = blk(work, wi(1, 1), ldw, cut, nnb);
                let (mut cm, lcm) = (
                    mwview(work, (wi(u11 + 1, 1)) as i32, ldw as i32, nnb as i32),
                    ldw as i32,
                );
                let _ = gemm(
                    trans,
                    Trans::NoTranspose,
                    nnb as i32,
                    nnb as i32,
                    cut as i32,
                    one,
                    &am,
                    lam,
                    &wm,
                    lwm,
                    zero,
                    &mut cm,
                    lcm,
                );
            } else {
                // DGEMM with K = 0 and BETA = 0 zeroes C.
                for j in 1..=nnb {
                    for i in 1..=nnb {
                        work[wi(u11 + i, j)] = zero;
                    }
                }
            }
            for i in 1..=nnb {
                for j in i..=nnb {
                    let v = a.get_data()[ia(cut + i, cut + j)] + work[wi(u11 + i, j)];
                    a.get_data_mut()[ia(cut + i, cut + j)] = v;
                }
            }
            if cut > 0 {
                let (am, lam) = (mview(a.get_data(), 0, lda as i32, cut as i32), lda as i32);
                let (mut bm, lbm) = (
                    mwview(work, (wi(1, 1)) as i32, ldw as i32, nnb as i32),
                    ldw as i32,
                );
                let _ = trmm(
                    Side::Left,
                    uplo,
                    trans,
                    Diag::Unit,
                    cut as i32,
                    nnb as i32,
                    one,
                    &am,
                    lam,
                    &mut bm,
                    lbm,
                );
                for i in 1..=cut {
                    for j in 1..=nnb {
                        a.get_data_mut()[ia(i, cut + j)] = work[wi(i, j)];
                    }
                }
            }
        }
        if v2.is_some() {
            let mut i = 1;
            while i <= n {
                let ip = ipiv[i - 1].unsigned_abs() as usize;
                let at = if ipiv[i - 1] > 0 {
                    i
                } else {
                    i += 1;
                    i - 1
                };
                if at < ip {
                    swapr(uplo, n as i32, a, lda as i32, at as i32, ip as i32);
                }
                if at > ip {
                    swapr(uplo, n as i32, a, lda as i32, ip as i32, at as i32);
                }
                i += 1;
            }
        } else {
            for i in 1..=n {
                let ip = ipiv[i - 1].unsigned_abs() as usize;
                if ip != i {
                    if i < ip {
                        swapr(uplo, n as i32, a, lda as i32, i as i32, ip as i32);
                    }
                    if i > ip {
                        swapr(uplo, n as i32, a, lda as i32, ip as i32, i as i32);
                    }
                }
            }
        }
    } else {
        let mut k = n;
        while k >= 1 {
            if ipiv[k - 1] > 0 {
                work[wi(k, invd)] = inv_1x1(a, k);
                work[wi(k, invd + 1)] = zero;
            } else {
                // roles: first = K-1, second = K
                let (km1, kk, kk1) = two_by_two(a, work, k - 1, k, k - 1);
                work[wi(k - 1, invd)] = km1;
                work[wi(k, invd)] = kk;
                work[wi(k, invd + 1)] = kk1;
                work[wi(k - 1, invd + 1)] = if herm { kk1.conjugate() } else { kk1 };
                k -= 1;
            }
            k -= 1;
        }
        let mut cut = 0usize;
        while cut < n {
            let mut nnb = nb;
            if cut + nnb > n || (v2 == Some(true) && cut + nnb == n) {
                nnb = n - cut;
            } else {
                let icount = (cut + 1..=cut + nnb).filter(|&i| ipiv[i - 1] < 0).count();
                if icount % 2 == 1 {
                    nnb += 1;
                }
            }
            for i in 1..=n - cut - nnb {
                for j in 1..=nnb {
                    work[wi(i, j)] = a.get_data()[ia(cut + nnb + i, cut + j)];
                }
            }
            for i in 1..=nnb {
                work[wi(u11 + i, i)] = one;
                for j in i + 1..=nnb {
                    work[wi(u11 + i, j)] = zero;
                }
                for j in 1..i {
                    work[wi(u11 + i, j)] = a.get_data()[ia(cut + i, cut + j)];
                }
            }
            let mut i = n - cut - nnb;
            while i >= 1 {
                if ipiv[cut + nnb + i - 1] > 0 {
                    for j in 1..=nnb {
                        work[wi(i, j)] = work[wi(cut + nnb + i, invd)] * work[wi(i, j)];
                    }
                } else {
                    for j in 1..=nnb {
                        let u01_i_j = work[wi(i, j)];
                        let u01_ip1_j = work[wi(i - 1, j)];
                        work[wi(i, j)] = work[wi(cut + nnb + i, invd)] * u01_i_j
                            + work[wi(cut + nnb + i, invd + 1)] * u01_ip1_j;
                        work[wi(i - 1, j)] = work[wi(cut + nnb + i - 1, invd + 1)] * u01_i_j
                            + work[wi(cut + nnb + i - 1, invd)] * u01_ip1_j;
                    }
                    i -= 1;
                }
                if i <= 1 {
                    break;
                }
                i -= 1;
            }
            let mut i = nnb;
            while i >= 1 {
                if ipiv[cut + i - 1] > 0 {
                    for j in 1..=nnb {
                        work[wi(u11 + i, j)] = work[wi(cut + i, invd)] * work[wi(u11 + i, j)];
                    }
                } else {
                    for j in 1..=nnb {
                        let u11_i_j = work[wi(u11 + i, j)];
                        let u11_ip1_j = work[wi(u11 + i - 1, j)];
                        work[wi(u11 + i, j)] = work[wi(cut + i, invd)] * work[wi(u11 + i, j)]
                            + work[wi(cut + i, invd + 1)] * u11_ip1_j;
                        work[wi(u11 + i - 1, j)] = work[wi(cut + i - 1, invd + 1)] * u11_i_j
                            + work[wi(cut + i - 1, invd)] * u11_ip1_j;
                    }
                    i -= 1;
                }
                if i <= 1 {
                    break;
                }
                i -= 1;
            }
            {
                let (am, lam) = (
                    mview(
                        a.get_data(),
                        (ia(cut + 1, cut + 1)) as i32,
                        lda as i32,
                        nnb as i32,
                    ),
                    lda as i32,
                );
                let (mut bm, lbm) = (
                    mwview(work, (wi(u11 + 1, 1)) as i32, ldw as i32, nnb as i32),
                    ldw as i32,
                );
                let _ = trmm(
                    Side::Left,
                    uplo,
                    trans,
                    Diag::Unit,
                    nnb as i32,
                    nnb as i32,
                    one,
                    &am,
                    lam,
                    &mut bm,
                    lbm,
                );
            }
            for i in 1..=nnb {
                for j in 1..=i {
                    a.get_data_mut()[ia(cut + i, cut + j)] = work[wi(u11 + i, j)];
                }
            }
            if cut + nnb < n {
                let rest = n - nnb - cut;
                {
                    let (am, lam) = (
                        mview(
                            a.get_data(),
                            (ia(cut + nnb + 1, cut + 1)) as i32,
                            lda as i32,
                            nnb as i32,
                        ),
                        lda as i32,
                    );
                    let (wm, lwm) = blk(work, wi(1, 1), ldw, rest, nnb);
                    let (mut cm, lcm) = (
                        mwview(work, (wi(u11 + 1, 1)) as i32, ldw as i32, nnb as i32),
                        ldw as i32,
                    );
                    let _ = gemm(
                        trans,
                        Trans::NoTranspose,
                        nnb as i32,
                        nnb as i32,
                        rest as i32,
                        one,
                        &am,
                        lam,
                        &wm,
                        lwm,
                        zero,
                        &mut cm,
                        lcm,
                    );
                }
                for i in 1..=nnb {
                    for j in 1..=i {
                        let v = a.get_data()[ia(cut + i, cut + j)] + work[wi(u11 + i, j)];
                        a.get_data_mut()[ia(cut + i, cut + j)] = v;
                    }
                }
                {
                    let (am, lam) = (
                        mview(
                            a.get_data(),
                            (ia(cut + nnb + 1, cut + nnb + 1)) as i32,
                            lda as i32,
                            rest as i32,
                        ),
                        lda as i32,
                    );
                    let (mut bm, lbm) = (
                        mwview(work, (wi(1, 1)) as i32, ldw as i32, nnb as i32),
                        ldw as i32,
                    );
                    let _ = trmm(
                        Side::Left,
                        uplo,
                        trans,
                        Diag::Unit,
                        rest as i32,
                        nnb as i32,
                        one,
                        &am,
                        lam,
                        &mut bm,
                        lbm,
                    );
                }
                for i in 1..=rest {
                    for j in 1..=nnb {
                        a.get_data_mut()[ia(cut + nnb + i, cut + j)] = work[wi(i, j)];
                    }
                }
            } else {
                for i in 1..=nnb {
                    for j in 1..=i {
                        a.get_data_mut()[ia(cut + i, cut + j)] = work[wi(u11 + i, j)];
                    }
                }
            }
            cut += nnb;
        }
        if v2.is_some() {
            let mut i = n;
            while i >= 1 {
                let ip = ipiv[i - 1].unsigned_abs() as usize;
                if i < ip {
                    swapr(uplo, n as i32, a, lda as i32, i as i32, ip as i32);
                }
                if i > ip {
                    swapr(uplo, n as i32, a, lda as i32, ip as i32, i as i32);
                }
                if ipiv[i - 1] < 0 {
                    i -= 1;
                }
                if i <= 1 {
                    break;
                }
                i -= 1;
            }
        } else {
            for i in (1..=n).rev() {
                let ip = ipiv[i - 1].unsigned_abs() as usize;
                if ip != i {
                    if i < ip {
                        swapr(uplo, n as i32, a, lda as i32, i as i32, ip as i32);
                    }
                    if i > ip {
                        swapr(uplo, n as i32, a, lda as i32, ip as i32, i as i32);
                    }
                }
            }
        }
    }
    0
}
