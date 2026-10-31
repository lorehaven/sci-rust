//! Truncated QR with column pivoting, unblocked step: `laqp2rk`.
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! Computes a truncated QR factorization with column pivoting of the block
//! `A(ioffset+1:m, 1:n)` of an `m` by `n+nrhs` matrix, stopping at `kmax`
//! columns or when the largest remaining column norm drops below `abstol`
//! or `reltol` times the largest initial norm; the `nrhs` extra columns are
//! updated along. This is the unblocked building block of `geqp3rk`.
//!
//! # Arguments
//! - `m`, `n`, `nrhs`, `ioffset`, `kmax`: The shape and the limits.
//! - `abstol`, `reltol`: The absolute and relative stopping tolerances.
//! - `kp1`: The pivot column used when `ioffset = 0` (the first step).
//! - `maxc2nrm`: The largest column norm of the original block.
//! - `a`, `lda`: The matrix; overwritten by the factorization.
//! - `k`, `maxc2nrmk`, `relmaxc2nrmk`: `[out]` the number of columns
//!   factorized, the largest remaining column norm and its ratio to
//!   `maxc2nrm` (each is left untouched on the paths where the reference
//!   leaves it unassigned).
//! - `jpiv`, `tau`, `vn1`, `vn2`: The pivot indices, reflector scalars and
//!   the partial and exact column norms.
//! - `work`: Scratch of length `n + nrhs - 1`.
//!
//! # Returns
//! `info`: `0`, a NaN position or an overflow position as in the reference.

#![allow(
    clippy::assign_op_pattern,
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::many_single_char_names,
    clippy::float_cmp,
    clippy::similar_names,
    clippy::suboptimal_flops,
    clippy::cognitive_complexity
)]

use fortran_array::prelude::*;
use num_core::complex::Complex;

use crate::blas::iamax::{idamax, isamax};
use crate::blas::nrm2::{dnrm2, dznrm2, scnrm2, snrm2};
use crate::helpers::blocks::{block, put_block, vget, vput};
use crate::lamch::{MachineParam, dlamch, slamch};
use crate::larf1f::{clarf1f, dlarf1f, slarf1f, zlarf1f};
use crate::larfg::{clarfg, dlarfg, slarfg, zlarfg};
use crate::options::Side;

macro_rules! laqp2rk_wrapper {
    ($(#[$doc:meta])* $name:ident, $t:ty, $r:ty, $lamch:ident, $larfg:ident, $larf1f:ident,
     $nrm2:ident, $iamax:ident, $conj:expr) => {
        $(#[$doc])*
        pub fn $name(
            m: i32, n: i32, nrhs: i32, ioffset: i32, kmax: i32, abstol: $r, reltol: $r, kp1: i32,
            maxc2nrm: $r, a: &mut FortranArray<$t>, lda: i32, k: &mut i32, maxc2nrmk: &mut $r,
            relmaxc2nrmk: &mut $r, jpiv: &mut FortranArray<i32>, tau: &mut FortranArray<$t>,
            vn1: &mut FortranArray<$r>, vn2: &mut FortranArray<$r>, work: &mut FortranArray<$t>,
        ) -> i32 {
            let (zero, one): ($r, $r) = (0.0, 1.0);
            let czero = <$t as Scalar>::from_real(zero);
            let mut info = 0i32;
            let minmnfact = (m - ioffset).min(n);
            let minmnupdt = (m - ioffset).min(n + nrhs);
            let kbound = kmax.min(minmnfact);
            let tol3z = $lamch(MachineParam::Eps).sqrt();
            let hugeval = $lamch(MachineParam::OverflowThreshold);
            let ld = lda as usize;
            let ia = |i: i32, j: i32| (i - 1) as usize + (j - 1) as usize * ld;
            let (ad, taud, v1, v2, jp) = (
                a.get_data_mut(),
                tau.get_data_mut(),
                vn1.get_data_mut(),
                vn2.get_data_mut(),
                jpiv.get_data_mut(),
            );
            for kk in 1..=kbound {
                let i = ioffset + kk;
                let kp;
                if i == 1 {
                    kp = kp1;
                } else {
                    let sub = vget(v1, (kk - 1) as usize, 1, (n - kk + 1) as usize);
                    kp = (kk - 1) + $iamax(n - kk + 1, &sub, 1);
                    *maxc2nrmk = v1[(kp - 1) as usize];
                    if maxc2nrmk.is_nan() {
                        *k = kk - 1;
                        info = *k + kp;
                        *relmaxc2nrmk = *maxc2nrmk;
                        return info;
                    }
                    if *maxc2nrmk == zero {
                        *k = kk - 1;
                        *relmaxc2nrmk = zero;
                        for j in kk..=minmnfact {
                            taud[(j - 1) as usize] = czero;
                        }
                        return info;
                    }
                    if info == 0 && *maxc2nrmk > hugeval {
                        info = n + kk - 1 + kp;
                    }
                    *relmaxc2nrmk = *maxc2nrmk / maxc2nrm;
                    if *maxc2nrmk <= abstol || *relmaxc2nrmk <= reltol {
                        *k = kk - 1;
                        for j in kk..=minmnfact {
                            taud[(j - 1) as usize] = czero;
                        }
                        return info;
                    }
                }
                if kp != kk {
                    for r in 0..m as usize {
                        ad.swap(ia(1, kp) + r, ia(1, kk) + r);
                    }
                    v1[(kp - 1) as usize] = v1[(kk - 1) as usize];
                    v2[(kp - 1) as usize] = v2[(kk - 1) as usize];
                    jp.swap((kp - 1) as usize, (kk - 1) as usize);
                }
                if i < m {
                    let mut alpha = ad[ia(i, kk)];
                    let mut x = vget(ad, ia(i + 1, kk), 1, (m - i) as usize);
                    let mut t = czero;
                    $larfg(m - i + 1, &mut alpha, &mut x, 1, &mut t);
                    ad[ia(i, kk)] = alpha;
                    vput(ad, ia(i + 1, kk), 1, (m - i) as usize, &x);
                    taud[(kk - 1) as usize] = t;
                } else {
                    taud[(kk - 1) as usize] = czero;
                }
                let tk = taud[(kk - 1) as usize];
                let taunan = if tk.real_part().is_nan() {
                    tk.real_part()
                } else if tk.imag_part().is_nan() {
                    tk.imag_part()
                } else {
                    zero
                };
                if taunan.is_nan() {
                    *k = kk - 1;
                    info = kk;
                    *maxc2nrmk = taunan;
                    *relmaxc2nrmk = taunan;
                    return info;
                }
                if kk < minmnupdt {
                    let cols = (n + nrhs - kk) as usize;
                    let rows = (m - i + 1) as usize;
                    let v = vget(ad, ia(i, kk), 1, rows);
                    let mut c = block(ad, ia(i, kk + 1), ld, rows, cols);
                    let t = if $conj { tk.conjugate() } else { tk };
                    let _ = $larf1f(Side::Left, rows as i32, cols as i32, &v, 1, t, &mut c, rows as i32, work);
                    put_block(ad, ia(i, kk + 1), ld, rows, cols, &c);
                }
                if kk < minmnfact {
                    for j in kk + 1..=n {
                        let jj = (j - 1) as usize;
                        if v1[jj] != zero {
                            let q = ad[ia(i, j)].modulus() / v1[jj];
                            let mut temp = one - q * q;
                            // MAX(TEMP, ZERO): the second argument wins only if strictly larger
                            temp = if zero > temp { zero } else { temp };
                            let ratio = v1[jj] / v2[jj];
                            let temp2 = temp * (ratio * ratio);
                            if temp2 <= tol3z {
                                let col = vget(ad, ia(i + 1, j), 1, (m - i) as usize);
                                v1[jj] = $nrm2(m - i, &col, 1);
                                v2[jj] = v1[jj];
                            } else {
                                v1[jj] = v1[jj] * temp.sqrt();
                            }
                        }
                    }
                }
            }
            *k = kbound;
            if *k < minmnfact {
                let sub = vget(v1, *k as usize, 1, (n - *k) as usize);
                let jmaxc2nrm = *k + $iamax(n - *k, &sub, 1);
                *maxc2nrmk = v1[(jmaxc2nrm - 1) as usize];
                *relmaxc2nrmk = if *k == 0 { one } else { *maxc2nrmk / maxc2nrm };
            } else {
                *maxc2nrmk = zero;
                *relmaxc2nrmk = zero;
            }
            for j in *k + 1..=minmnfact {
                taud[(j - 1) as usize] = czero;
            }
            info
        }
    };
}

laqp2rk_wrapper!(
    /// Real Single Precision implementation of `laqp2rk`
    slaqp2rk,
    f32,
    f32,
    slamch,
    slarfg,
    slarf1f,
    snrm2,
    isamax,
    false
);
laqp2rk_wrapper!(
    /// Real Double Precision implementation of `laqp2rk`
    dlaqp2rk,
    f64,
    f64,
    dlamch,
    dlarfg,
    dlarf1f,
    dnrm2,
    idamax,
    false
);
laqp2rk_wrapper!(
    /// Complex Single Precision implementation of `laqp2rk`
    claqp2rk,
    Complex<f32>,
    f32,
    slamch,
    clarfg,
    clarf1f,
    scnrm2,
    isamax,
    true
);
laqp2rk_wrapper!(
    /// Complex Double Precision implementation of `laqp2rk`
    zlaqp2rk,
    Complex<f64>,
    f64,
    dlamch,
    zlarfg,
    zlarf1f,
    dznrm2,
    idamax,
    true
);
