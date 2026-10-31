//! Blocked Cholesky factorization of a positive definite band matrix
//! (`spbtrf`, `dpbtrf`, `cpbtrf`, `zpbtrf`).
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! `pbtrf` computes `A = Uᴴ·U` or `A = L·Lᴴ` of a symmetric (Hermitian)
//! positive definite band matrix; blocked when the bandwidth exceeds 64.
//!
//! # Arguments
//! - `uplo`, `n`, `kd`, `ab`, `ldab`: The band storage; overwritten by the factor.
//!
//! # Errors
//! Validates `n` (2), `kd` (3) and `ldab` (5).
//!
//! # Returns
//! `Ok(0)` on success; `Ok(i)` if the leading minor of order `i` is not
//! positive definite.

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

use std::ops::MulAssign;

use fortran_array::prelude::*;
use num_core::complex::Complex;

use crate::blas::gemm::gemm;
use crate::blas::herk::herk;
use crate::blas::syrk::syrk;
use crate::error::Result;
use crate::helpers::blocks::{block, put_block};
use crate::helpers::jacobi::Ops;
use crate::helpers::lu::{rk_buf, trsm_buf, trsm_two};
use crate::ilaenv::ilaenv;
use crate::options::{Diag, Side, Trans, Uplo};
use crate::pbtf2::{check, pbtf2};
use crate::potf2::potf2;

macro_rules! pbtrf_wrapper {
    ($(#[$doc:meta])* $name:ident, $t:ty, $r:ty, $sname:expr, $cx:expr) => {
        $(#[$doc])*
        ///
        /// # Errors
        ///
        /// See the module docs.
        pub fn $name(uplo: Uplo, n: i32, kd: i32, ab: &mut FortranArray<$t>, ldab: i32) -> Result<i32> {
            check(n, kd, ldab, 2)?;
            Ok(pbtrf::<$t, $r>($sname, $cx, uplo, n, kd, ab.get_data_mut(), ldab))
        }
    };
}

pbtrf_wrapper!(
    /// Real Single Precision implementation of pbtrf
    spbtrf,
    f32,
    f32,
    "SPBTRF",
    false
);
pbtrf_wrapper!(
    /// Real Double Precision implementation of pbtrf
    dpbtrf,
    f64,
    f64,
    "DPBTRF",
    false
);
pbtrf_wrapper!(
    /// Complex Single Precision implementation of pbtrf
    cpbtrf,
    Complex<f32>,
    f32,
    "CPBTRF",
    true
);
pbtrf_wrapper!(
    /// Complex Double Precision implementation of pbtrf
    zpbtrf,
    Complex<f64>,
    f64,
    "ZPBTRF",
    true
);

const NBMAX: usize = 32;
const LDWORK: usize = NBMAX + 1;

/// `C := C - A·B` on compact blocks (operations as given).
fn gemm_sub<T: Scalar + Number>(
    ta: Trans,
    tb: Trans,
    m: usize,
    n: usize,
    k: usize,
    am: &FortranArray<T>,
    bm: &FortranArray<T>,
    cm: &mut FortranArray<T>,
) {
    let mone = T::one().scale_real(-<T::Real as num_core::One>::one());
    let ar = if ta == Trans::NoTranspose { m } else { k };
    let br = if tb == Trans::NoTranspose { k } else { n };
    let _ = gemm(
        ta,
        tb,
        m as i32,
        n as i32,
        k as i32,
        mone,
        am,
        ar.max(1) as i32,
        bm,
        br.max(1) as i32,
        T::one(),
        cm,
        m.max(1) as i32,
    );
}

/// `C := C - A·Aᴴ` / `C - Aᴴ·A` on compact blocks (the rank-k update).
fn rk_sub<T: Scalar + Number>(
    cx: bool,
    nota: bool,
    upper: bool,
    n: usize,
    k: usize,
    am: &FortranArray<T>,
    cm: &mut FortranArray<T>,
) {
    let one = <T::Real as num_core::One>::one();
    let ar = if nota { n } else { k };
    if cx {
        let _ = herk(
            nota,
            upper,
            n as i32,
            k as i32,
            -one,
            am,
            ar.max(1) as i32,
            one,
            cm,
            n.max(1) as i32,
        );
    } else {
        let _ = syrk(
            nota,
            upper,
            n as i32,
            k as i32,
            T::from_real(-one),
            am,
            ar.max(1) as i32,
            T::one(),
            cm,
            n.max(1) as i32,
        );
    }
}

/// The blocked factorization; returns `INFO`.
pub(crate) fn pbtrf<T, R>(
    name: &str,
    cx: bool,
    uplo: Uplo,
    n: i32,
    kd: i32,
    ab: &mut [T],
    ldab: i32,
) -> i32
where
    T: Scalar<Real = R> + Number + MulAssign<R>,
    R: RealScalar + Ops,
{
    if n == 0 {
        return 0;
    }
    let opt = if uplo == Uplo::Upper { "U" } else { "L" };
    let nb = ilaenv(1, name, opt, n, kd, -1, -1).min(NBMAX as i32);
    if nb <= 1 || nb > kd {
        return pbtf2::<T>(cx, uplo, n as usize, kd as usize, ab, ldab as usize);
    }
    let (n, kd, nb, ldab) = (n as usize, kd as usize, nb as usize, ldab as usize);
    let s = ldab - 1;
    let ix = |i: usize, j: usize| (i - 1) + (j - 1) * ldab;
    let w = |i: usize, j: usize| (i - 1) + (j - 1) * LDWORK;
    let one = T::one();
    let ct = if cx {
        Trans::ConjugateTranspose
    } else {
        Trans::Transpose
    };
    let mut work = vec![T::zero(); LDWORK * NBMAX];
    let upper = uplo == Uplo::Upper;
    let mut i = 1;
    while i <= n {
        let ib = nb.min(n - i + 1);
        let off = if upper { ix(kd + 1, i) } else { ix(1, i) };
        let mut wa = block(ab, off, s, ib, ib);
        let ii = potf2::<T, R>(uplo, ib as i32, &mut wa, ib.max(1) as i32).unwrap_or(0);
        put_block(ab, off, s, ib, ib, &wa);
        if ii != 0 {
            return (i + ii as usize - 1) as i32;
        }
        if i + ib <= n {
            let i2 = (kd as i64 - ib as i64).min(n as i64 - i as i64 - ib as i64 + 1);
            let i3 = (ib as i64).min(n as i64 - i as i64 - kd as i64 + 1);
            if upper {
                if i2 > 0 {
                    let i2 = i2 as usize;
                    trsm_buf(
                        Side::Left,
                        Uplo::Upper,
                        ct,
                        Diag::NonUnit,
                        ib,
                        i2,
                        one,
                        ab,
                        ix(kd + 1, i),
                        s,
                        ix(kd + 1 - ib, i + ib),
                        s,
                    );
                    rk_buf(
                        cx,
                        false,
                        true,
                        i2,
                        ib,
                        one.scale_real(-<R as num_core::One>::one()),
                        ab,
                        ix(kd + 1 - ib, i + ib),
                        s,
                        one,
                        ix(kd + 1, i + ib),
                        s,
                    );
                }
                if i3 > 0 {
                    let i3 = i3 as usize;
                    let i2u = i2.max(0) as usize;
                    for jj in 1..=i3 {
                        for ii in jj..=ib {
                            work[w(ii, jj)] = ab[ix(ii - jj + 1, jj + i + kd - 1)];
                        }
                    }
                    trsm_two(
                        Side::Left,
                        Uplo::Upper,
                        ct,
                        Diag::NonUnit,
                        ib,
                        i3,
                        one,
                        ab,
                        ix(kd + 1, i),
                        s,
                        &mut work,
                        0,
                        LDWORK,
                    );
                    if i2 > 0 {
                        let am = block(ab, ix(kd + 1 - ib, i + ib), s, ib, i2u);
                        let bm = block(&work, 0, LDWORK, ib, i3);
                        let mut cm = block(ab, ix(1 + ib, i + kd), s, i2u, i3);
                        gemm_sub(ct, Trans::NoTranspose, i2u, i3, ib, &am, &bm, &mut cm);
                        put_block(ab, ix(1 + ib, i + kd), s, i2u, i3, &cm);
                    }
                    let am = block(&work, 0, LDWORK, ib, i3);
                    let mut cm = block(ab, ix(kd + 1, i + kd), s, i3, i3);
                    rk_sub(cx, false, true, i3, ib, &am, &mut cm);
                    put_block(ab, ix(kd + 1, i + kd), s, i3, i3, &cm);
                    for jj in 1..=i3 {
                        for ii in jj..=ib {
                            ab[ix(ii - jj + 1, jj + i + kd - 1)] = work[w(ii, jj)];
                        }
                    }
                }
            } else {
                if i2 > 0 {
                    let i2 = i2 as usize;
                    trsm_buf(
                        Side::Right,
                        Uplo::Lower,
                        ct,
                        Diag::NonUnit,
                        i2,
                        ib,
                        one,
                        ab,
                        ix(1, i),
                        s,
                        ix(1 + ib, i),
                        s,
                    );
                    rk_buf(
                        cx,
                        true,
                        false,
                        i2,
                        ib,
                        one.scale_real(-<R as num_core::One>::one()),
                        ab,
                        ix(1 + ib, i),
                        s,
                        one,
                        ix(1, i + ib),
                        s,
                    );
                }
                if i3 > 0 {
                    let i3 = i3 as usize;
                    let i2u = i2.max(0) as usize;
                    for jj in 1..=ib {
                        for ii in 1..=jj.min(i3) {
                            work[w(ii, jj)] = ab[ix(kd + 1 - jj + ii, jj + i - 1)];
                        }
                    }
                    trsm_two(
                        Side::Right,
                        Uplo::Lower,
                        ct,
                        Diag::NonUnit,
                        i3,
                        ib,
                        one,
                        ab,
                        ix(1, i),
                        s,
                        &mut work,
                        0,
                        LDWORK,
                    );
                    if i2 > 0 {
                        let am = block(&work, 0, LDWORK, i3, ib);
                        let bm = block(ab, ix(1 + ib, i), s, i2u, ib);
                        let mut cm = block(ab, ix(1 + kd - ib, i + ib), s, i3, i2u);
                        gemm_sub(Trans::NoTranspose, ct, i3, i2u, ib, &am, &bm, &mut cm);
                        put_block(ab, ix(1 + kd - ib, i + ib), s, i3, i2u, &cm);
                    }
                    let am = block(&work, 0, LDWORK, i3, ib);
                    let mut cm = block(ab, ix(1, i + kd), s, i3, i3);
                    rk_sub(cx, true, false, i3, ib, &am, &mut cm);
                    put_block(ab, ix(1, i + kd), s, i3, i3, &cm);
                    for jj in 1..=ib {
                        for ii in 1..=jj.min(i3) {
                            ab[ix(kd + 1 - jj + ii, jj + i - 1)] = work[w(ii, jj)];
                        }
                    }
                }
            }
        }
        i += nb;
    }
    0
}
