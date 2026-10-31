//! Blocked LU factorization of a general band matrix (`sgbtrf`, `dgbtrf`,
//! `cgbtrf`, `zgbtrf`).
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! `gbtrf` computes `A = P·L·U` of an `m`-by-`n` band matrix, using the
//! blocked algorithm (falling back to [`crate::gbtf2`] for small bandwidths).
//!
//! # Arguments
//! - `m`, `n`, `kl`, `ku`: The shape and bandwidths.
//! - `ab`, `ldab`: `[in,out]` the band matrix (`ldab >= 2·kl + ku + 1`).
//! - `ipiv`: `[out]` the pivot indices.
//!
//! # Errors
//! Validates `m` (1), `n` (2), `kl` (3), `ku` (4) and `ldab` (6).
//!
//! # Returns
//! `Ok(0)` on success; `Ok(i)` if `U(i,i)` is exactly zero.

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

use crate::blas::gemm::gemm;
use crate::error::Result;
use crate::gbtf2::{check, gbtf2, ger_band, swap_strided};
use crate::helpers::blocks::{block, put_block};
use crate::helpers::jacobi::Ops;
use crate::helpers::jsv::Jsv;
use crate::helpers::lu::{laswp, scal_window, trsm_buf, trsm_two};
use crate::ilaenv::ilaenv;
use crate::options::{Diag, Side, Trans, Uplo};

macro_rules! gbtrf_wrapper {
    ($(#[$doc:meta])* $name:ident, $t:ty, $sname:expr) => {
        $(#[$doc])*
        ///
        /// # Errors
        ///
        /// See the module docs.
        pub fn $name(
            m: i32, n: i32, kl: i32, ku: i32, ab: &mut FortranArray<$t>, ldab: i32, ipiv: &mut FortranArray<i32>,
        ) -> Result<i32> {
            check(m, n, kl, ku, ldab)?;
            Ok(gbtrf($sname, m, n, kl, ku, ab.get_data_mut(), ldab, ipiv.get_data_mut()))
        }
    };
}

gbtrf_wrapper!(
    /// Real Single Precision implementation of gbtrf
    sgbtrf,
    f32,
    "SGBTRF"
);
gbtrf_wrapper!(
    /// Real Double Precision implementation of gbtrf
    dgbtrf,
    f64,
    "DGBTRF"
);
gbtrf_wrapper!(
    /// Complex Single Precision implementation of gbtrf
    cgbtrf,
    Complex<f32>,
    "CGBTRF"
);
gbtrf_wrapper!(
    /// Complex Double Precision implementation of gbtrf
    zgbtrf,
    Complex<f64>,
    "ZGBTRF"
);

const NBMAX: usize = 64;
const LDWORK: usize = NBMAX + 1;

/// `C := C - A·B` on compact blocks (`alpha = -1`, `beta = 1`).
fn gemm_sub<T: Scalar + Number>(
    m: usize,
    n: usize,
    k: usize,
    am: &FortranArray<T>,
    bm: &FortranArray<T>,
    cm: &mut FortranArray<T>,
) {
    let mone = T::one().scale_real(-<T::Real as num_core::One>::one());
    let _ = gemm(
        Trans::NoTranspose,
        Trans::NoTranspose,
        m as i32,
        n as i32,
        k as i32,
        mone,
        am,
        m.max(1) as i32,
        bm,
        k.max(1) as i32,
        T::one(),
        cm,
        m.max(1) as i32,
    );
}

/// The blocked factorization; returns `INFO`.
pub(crate) fn gbtrf<T>(
    name: &str,
    m: i32,
    n: i32,
    kl: i32,
    ku: i32,
    ab: &mut [T],
    ldab: i32,
    ipiv: &mut [i32],
) -> i32
where
    T: Scalar + Number + Jsv,
    T::Real: Ops,
{
    if m == 0 || n == 0 {
        return 0;
    }
    let nb = ilaenv(1, name, " ", m, n, kl, ku).min(NBMAX as i32);
    if nb <= 1 || nb > kl {
        return gbtf2(m, n, kl, ku, ab, ldab, ipiv);
    }
    let (m, n, kl, ku, ldab, nb) = (
        m as usize,
        n as usize,
        kl as usize,
        ku as usize,
        ldab as usize,
        nb as usize,
    );
    let kv = ku + kl;
    let zero = T::zero();
    let one = T::one();
    let mut work13 = vec![zero; LDWORK * NBMAX];
    let mut work31 = vec![zero; LDWORK * NBMAX];
    // 1-based indexing helpers
    let ix = |i: usize, j: usize| (i - 1) + (j - 1) * ldab;
    let w = |i: usize, j: usize| (i - 1) + (j - 1) * LDWORK;
    let s = ldab - 1;
    for j in ku + 2..=kv.min(n) {
        for i in (kv + 2 - j).max(1)..=kl {
            ab[ix(i, j)] = zero;
        }
    }
    let mut ju = 1usize;
    let mut info = 0;
    let mn = m.min(n);
    let mut j = 1usize;
    while j <= mn {
        let jb = nb.min(mn - j + 1);
        let i2 = (kl as i64 - jb as i64).min(m as i64 - j as i64 - jb as i64 + 1);
        let i3 = (jb as i64).min(m as i64 - j as i64 - kl as i64 + 1);
        for jj in j..j + jb {
            if jj + kv <= n {
                for i in 1..=kl {
                    ab[ix(i, jj + kv)] = zero;
                }
            }
            let km = kl.min(m - jj);
            let col: Vec<T> = ab[ix(kv + 1, jj)..=ix(kv + 1, jj) + km].to_vec();
            let jp = T::iamax(&col);
            ipiv[jj - 1] = (jp + jj - j) as i32;
            if ab[ix(kv + jp, jj)] != zero {
                ju = ju.max((jj + ku + jp - 1).min(n));
                if jp != 1 {
                    if jp + jj - 1 < j + kl {
                        swap_strided(ab, jb, ix(kv + 1 + jj - j, j), ix(kv + jp + jj - j, j), s);
                    } else {
                        for k in 0..jj - j {
                            std::mem::swap(
                                &mut ab[ix(kv + 1 + jj - j, j) + k * s],
                                &mut work31[w(jp + jj - j - kl, 1) + k * LDWORK],
                            );
                        }
                        swap_strided(ab, j + jb - jj, ix(kv + 1, jj), ix(kv + jp, jj), s);
                    }
                }
                let pivot = ab[ix(kv + 1, jj)];
                if pivot.modulus() >= <T::Real as Ops>::safe_min() {
                    let alpha = one.fortran_div(pivot);
                    scal_window(km, alpha, ab, ix(kv + 2, jj));
                } else {
                    // reciprocal would overflow: divide instead
                    for i in 1..=km {
                        let idx = ix(kv + 1 + i, jj);
                        ab[idx] = ab[idx].fortran_div(pivot);
                    }
                }
                let jm = ju.min(j + jb - 1);
                if jm > jj {
                    ger_band(
                        km,
                        jm - jj,
                        ab,
                        ix(kv + 2, jj),
                        ix(kv, jj + 1),
                        ix(kv + 1, jj + 1),
                        s,
                    );
                }
            } else if info == 0 {
                info = jj as i32;
            }
            let nw = (jj - j + 1) as i64;
            let nw = nw.min(i3);
            if nw > 0 {
                for k in 0..nw as usize {
                    work31[w(1, jj - j + 1) + k] = ab[ix(kv + kl + 1 + j - jj, jj) + k];
                }
            }
        }
        if j + jb <= n {
            let j2s = (ju - j + 1).min(kv) as i64 - jb as i64;
            let j2 = j2s.max(0) as usize;
            let j3 = (ju as i64 - j as i64 - kv as i64 + 1).max(0) as usize;
            laswp(
                j2,
                ab,
                ix(kv + 1 - jb, j + jb),
                s,
                1,
                jb,
                &ipiv[j - 1..],
                true,
            );
            for i in j..j + jb {
                ipiv[i - 1] += j as i32 - 1;
            }
            let k2 = (j as i64 - 1 + jb as i64 + j2s) as usize;
            for i in 1..=j3 {
                let jj = k2 + i;
                for ii in j + i - 1..j + jb {
                    let ip = ipiv[ii - 1] as usize;
                    if ip != ii {
                        ab.swap(ix(kv + 1 + ii - jj, jj), ix(kv + 1 + ip - jj, jj));
                    }
                }
            }
            if j2 > 0 {
                trsm_buf(
                    Side::Left,
                    Uplo::Lower,
                    Trans::NoTranspose,
                    Diag::Unit,
                    jb,
                    j2,
                    one,
                    ab,
                    ix(kv + 1, j),
                    s,
                    ix(kv + 1 - jb, j + jb),
                    s,
                );
                if i2 > 0 {
                    let i2 = i2 as usize;
                    let am = block(ab, ix(kv + 1 + jb, j), s, i2, jb);
                    let bm = block(ab, ix(kv + 1 - jb, j + jb), s, jb, j2);
                    let mut cm = block(ab, ix(kv + 1, j + jb), s, i2, j2);
                    gemm_sub(i2, j2, jb, &am, &bm, &mut cm);
                    put_block(ab, ix(kv + 1, j + jb), s, i2, j2, &cm);
                }
                if i3 > 0 {
                    let i3 = i3 as usize;
                    let am = block(&work31, 0, LDWORK, i3, jb);
                    let bm = block(ab, ix(kv + 1 - jb, j + jb), s, jb, j2);
                    let mut cm = block(ab, ix(kv + kl + 1 - jb, j + jb), s, i3, j2);
                    gemm_sub(i3, j2, jb, &am, &bm, &mut cm);
                    put_block(ab, ix(kv + kl + 1 - jb, j + jb), s, i3, j2, &cm);
                }
            }
            if j3 > 0 {
                for jj in 1..=j3 {
                    for ii in jj..=jb {
                        work13[w(ii, jj)] = ab[ix(ii - jj + 1, jj + j + kv - 1)];
                    }
                }
                trsm_two(
                    Side::Left,
                    Uplo::Lower,
                    Trans::NoTranspose,
                    Diag::Unit,
                    jb,
                    j3,
                    one,
                    ab,
                    ix(kv + 1, j),
                    s,
                    &mut work13,
                    0,
                    LDWORK,
                );
                if i2 > 0 {
                    let i2 = i2 as usize;
                    let am = block(ab, ix(kv + 1 + jb, j), s, i2, jb);
                    let bm = block(&work13, 0, LDWORK, jb, j3);
                    let mut cm = block(ab, ix(1 + jb, j + kv), s, i2, j3);
                    gemm_sub(i2, j3, jb, &am, &bm, &mut cm);
                    put_block(ab, ix(1 + jb, j + kv), s, i2, j3, &cm);
                }
                if i3 > 0 {
                    let i3 = i3 as usize;
                    let am = block(&work31, 0, LDWORK, i3, jb);
                    let bm = block(&work13, 0, LDWORK, jb, j3);
                    let mut cm = block(ab, ix(1 + kl, j + kv), s, i3, j3);
                    gemm_sub(i3, j3, jb, &am, &bm, &mut cm);
                    put_block(ab, ix(1 + kl, j + kv), s, i3, j3, &cm);
                }
                for jj in 1..=j3 {
                    for ii in jj..=jb {
                        ab[ix(ii - jj + 1, jj + j + kv - 1)] = work13[w(ii, jj)];
                    }
                }
            }
        } else {
            for i in j..j + jb {
                ipiv[i - 1] += j as i32 - 1;
            }
        }
        for jj in (j..j + jb).rev() {
            let jp = (ipiv[jj - 1] as usize) + 1 - jj;
            if jp != 1 {
                if jp + jj - 1 < j + kl {
                    swap_strided(
                        ab,
                        jj - j,
                        ix(kv + 1 + jj - j, j),
                        ix(kv + jp + jj - j, j),
                        s,
                    );
                } else {
                    for k in 0..jj - j {
                        std::mem::swap(
                            &mut ab[ix(kv + 1 + jj - j, j) + k * s],
                            &mut work31[w(jp + jj - j - kl, 1) + k * LDWORK],
                        );
                    }
                }
            }
            let nw = (i3).min((jj - j + 1) as i64);
            if nw > 0 {
                for k in 0..nw as usize {
                    ab[ix(kv + kl + 1 + j - jj, jj) + k] = work31[w(1, jj - j + 1) + k];
                }
            }
        }
        j += nb;
    }
    info
}
