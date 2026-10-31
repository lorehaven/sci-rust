//! Truncated QR with column pivoting, blocked step: `laqp3rk`.
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! Computes a truncated QR factorization with column pivoting of the block
//! `A(ioffset+1:m, 1:n)` of an `m` by `n+nrhs` matrix, `nb` columns at a time
//! with a delayed update (the matrix `F`), stopping early when the largest
//! remaining column norm drops below `abstol` or `reltol` times the largest
//! initial norm. This is the blocked building block of `geqp3rk`.
//!
//! # Arguments
//! - `m`, `n`, `nrhs`, `ioffset`: The shape.
//! - `nb`: `[in,out]` the block size, reduced to `min(nb, m - ioffset, n)`.
//! - `abstol`, `reltol`, `kp1`, `maxc2nrm`: As in [`crate::laqp2rk`].
//! - `a`, `lda`: The matrix; overwritten by the factorization.
//! - `done`, `kb`, `maxc2nrmk`, `relmaxc2nrmk`: `[out]` whether the whole
//!   factorization stopped, the number of columns done in this block, the
//!   largest remaining column norm and its ratio to `maxc2nrm` (left
//!   untouched on the paths where the reference leaves them unassigned).
//! - `jpiv`, `tau`, `vn1`, `vn2`: Pivots, reflector scalars and the partial
//!   and exact column norms.
//! - `auxv`: Scratch of length `nb`.
//! - `f`, `ldf`: The `(n+nrhs) x nb` update matrix.
//! - `iwork`: Integer scratch of length `n - 1`.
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

use crate::blas::gemm::gemm;
use crate::blas::gemv::gemv;
use crate::blas::iamax::{idamax, isamax};
use crate::blas::nrm2::{dnrm2, dznrm2, scnrm2, snrm2};
use crate::helpers::blocks::{block, put_block, vget, vput};
use crate::lamch::{MachineParam, dlamch, slamch};
use crate::larfg::{clarfg, dlarfg, slarfg, zlarfg};
use crate::options::Trans;

macro_rules! laqp3rk_wrapper {
    ($(#[$doc:meta])* $name:ident, $t:ty, $r:ty, $lamch:ident, $larfg:ident, $nrm2:ident,
     $iamax:ident, $conj:expr) => {
        $(#[$doc])*
        pub fn $name(
            m: i32, n: i32, nrhs: i32, ioffset: i32, nb: &mut i32, abstol: $r, reltol: $r,
            kp1: i32, maxc2nrm: $r, a: &mut FortranArray<$t>, lda: i32, done: &mut bool,
            kb: &mut i32, maxc2nrmk: &mut $r, relmaxc2nrmk: &mut $r,
            jpiv: &mut FortranArray<i32>, tau: &mut FortranArray<$t>,
            vn1: &mut FortranArray<$r>, vn2: &mut FortranArray<$r>,
            auxv: &mut FortranArray<$t>, f: &mut FortranArray<$t>, ldf: i32,
            iwork: &mut FortranArray<i32>,
        ) -> i32 {
            let (zero, one): ($r, $r) = (0.0, 1.0);
            let (czero, cone) = (<$t as Scalar>::from_real(zero), <$t as Scalar>::from_real(one));
            let cneg1 = cone.scale_real(-one);
            let ct = if $conj { Trans::ConjugateTranspose } else { Trans::Transpose };
            let mut info = 0i32;
            let minmnfact = (m - ioffset).min(n);
            let minmnupdt = (m - ioffset).min(n + nrhs);
            *nb = (*nb).min(minmnfact);
            let tol3z = $lamch(MachineParam::Eps).sqrt();
            let hugeval = $lamch(MachineParam::OverflowThreshold);
            let (ld, ldfu) = (lda as usize, ldf as usize);
            let ia = |i: i32, j: i32| (i - 1) as usize + (j - 1) as usize * ld;
            let jf = |i: i32, j: i32| (i - 1) as usize + (j - 1) as usize * ldfu;
            let (ad, fd, taud, v1, v2, jp, iw, au) = (
                a.get_data_mut(),
                f.get_data_mut(),
                tau.get_data_mut(),
                vn1.get_data_mut(),
                vn2.get_data_mut(),
                jpiv.get_data_mut(),
                iwork.get_data_mut(),
                auxv.get_data_mut(),
            );
            // A(if+1:m, ccol:n+nrhs) -= A(if+1:m, 1:kbv) * F(frow:, 1:kbv)**T
            let upd = |ad: &mut [$t], fd: &[$t], if_: i32, cols: i32, kbv: i32, frow: i32, ccol: i32| {
                let rows = (m - if_) as usize;
                let am = block(ad, ia(if_ + 1, 1), ld, rows, kbv as usize);
                let fm = block(fd, jf(frow, 1), ldfu, cols as usize, kbv as usize);
                let mut cm = block(ad, ia(if_ + 1, ccol), ld, rows, cols as usize);
                let _ = gemm(
                    Trans::NoTranspose,
                    ct,
                    rows as i32,
                    cols,
                    kbv,
                    cneg1,
                    &am,
                    rows.max(1) as i32,
                    &fm,
                    cols.max(1) as i32,
                    cone,
                    &mut cm,
                    rows.max(1) as i32,
                );
                put_block(ad, ia(if_ + 1, ccol), ld, rows, cols as usize, &cm);
            };
            let mut k = 0i32;
            let mut lsticc = 0i32;
            *done = false;
            let mut i = ioffset;
            while k < *nb && lsticc == 0 {
                k += 1;
                i = ioffset + k;
                let kp;
                if i == 1 {
                    kp = kp1;
                } else {
                    let sub = vget(v1, (k - 1) as usize, 1, (n - k + 1) as usize);
                    kp = (k - 1) + $iamax(n - k + 1, &sub, 1);
                    *maxc2nrmk = v1[(kp - 1) as usize];
                    if maxc2nrmk.is_nan() {
                        *done = true;
                        *kb = k - 1;
                        let if_ = i - 1;
                        info = *kb + kp;
                        *relmaxc2nrmk = *maxc2nrmk;
                        if nrhs > 0 && *kb < m - ioffset {
                            upd(ad, fd, if_, nrhs, *kb, n + 1, n + 1);
                        }
                        return info;
                    }
                    if *maxc2nrmk == zero {
                        *done = true;
                        *kb = k - 1;
                        let if_ = i - 1;
                        *relmaxc2nrmk = zero;
                        if nrhs > 0 && *kb < m - ioffset {
                            upd(ad, fd, if_, nrhs, *kb, n + 1, n + 1);
                        }
                        for j in k..=minmnfact {
                            taud[(j - 1) as usize] = czero;
                        }
                        return info;
                    }
                    if info == 0 && *maxc2nrmk > hugeval {
                        info = n + k - 1 + kp;
                    }
                    *relmaxc2nrmk = *maxc2nrmk / maxc2nrm;
                    if *maxc2nrmk <= abstol || *relmaxc2nrmk <= reltol {
                        *done = true;
                        *kb = k - 1;
                        let if_ = i - 1;
                        if *kb < minmnupdt {
                            upd(ad, fd, if_, n + nrhs - *kb, *kb, *kb + 1, *kb + 1);
                        }
                        for j in k..=minmnfact {
                            taud[(j - 1) as usize] = czero;
                        }
                        return info;
                    }
                }
                if kp != k {
                    for r in 0..m as usize {
                        ad.swap(ia(1, kp) + r, ia(1, k) + r);
                    }
                    for c in 0..(k - 1) as usize {
                        fd.swap(jf(kp, 1) + c * ldfu, jf(k, 1) + c * ldfu);
                    }
                    v1[(kp - 1) as usize] = v1[(k - 1) as usize];
                    v2[(kp - 1) as usize] = v2[(k - 1) as usize];
                    jp.swap((kp - 1) as usize, (k - 1) as usize);
                }
                if k > 1 {
                    let rows = (m - i + 1) as usize;
                    let kk = (k - 1) as usize;
                    if $conj {
                        for c in 0..kk {
                            fd[jf(k, 1) + c * ldfu] = fd[jf(k, 1) + c * ldfu].conjugate();
                        }
                    }
                    let am = block(ad, ia(i, 1), ld, rows, kk);
                    let x = vget(fd, jf(k, 1), ldfu, kk);
                    let mut y = vget(ad, ia(i, k), 1, rows);
                    let _ = gemv(Trans::NoTranspose, rows as i32, kk as i32, cneg1, &am, rows.max(1) as i32, &x, 1, cone, &mut y, 1);
                    vput(ad, ia(i, k), 1, rows, &y);
                    if $conj {
                        for c in 0..kk {
                            fd[jf(k, 1) + c * ldfu] = fd[jf(k, 1) + c * ldfu].conjugate();
                        }
                    }
                }
                if i < m {
                    let mut alpha = ad[ia(i, k)];
                    let mut x = vget(ad, ia(i + 1, k), 1, (m - i) as usize);
                    let mut t = czero;
                    $larfg(m - i + 1, &mut alpha, &mut x, 1, &mut t);
                    ad[ia(i, k)] = alpha;
                    vput(ad, ia(i + 1, k), 1, (m - i) as usize, &x);
                    taud[(k - 1) as usize] = t;
                } else {
                    taud[(k - 1) as usize] = czero;
                }
                let tk = taud[(k - 1) as usize];
                let taunan = if tk.real_part().is_nan() {
                    tk.real_part()
                } else if tk.imag_part().is_nan() {
                    tk.imag_part()
                } else {
                    zero
                };
                if taunan.is_nan() {
                    *done = true;
                    *kb = k - 1;
                    let if_ = i - 1;
                    info = k;
                    *maxc2nrmk = taunan;
                    *relmaxc2nrmk = taunan;
                    if nrhs > 0 && *kb < m - ioffset {
                        upd(ad, fd, if_, nrhs, *kb, n + 1, n + 1);
                    }
                    return info;
                }
                let aik = ad[ia(i, k)];
                ad[ia(i, k)] = cone;
                let rows = (m - i + 1) as usize;
                if k < n + nrhs {
                    let cols = (n + nrhs - k) as usize;
                    let am = block(ad, ia(i, k + 1), ld, rows, cols);
                    let x = vget(ad, ia(i, k), 1, rows);
                    let mut y = vget(fd, jf(k + 1, k), 1, cols);
                    let _ = gemv(ct, rows as i32, cols as i32, tk, &am, rows.max(1) as i32, &x, 1, czero, &mut y, 1);
                    vput(fd, jf(k + 1, k), 1, cols, &y);
                }
                for j in 1..=k {
                    fd[jf(j, k)] = czero;
                }
                if k > 1 {
                    let kk = (k - 1) as usize;
                    let am = block(ad, ia(i, 1), ld, rows, kk);
                    let x = vget(ad, ia(i, k), 1, rows);
                    let mut y = vget(au, 0, 1, kk);
                    let mtau = tk.scale_real(-one);
                    let _ = gemv(ct, rows as i32, kk as i32, mtau, &am, rows.max(1) as i32, &x, 1, czero, &mut y, 1);
                    vput(au, 0, 1, kk, &y);
                    let nr = (n + nrhs) as usize;
                    let fm = block(fd, jf(1, 1), ldfu, nr, kk);
                    let x2 = vget(au, 0, 1, kk);
                    let mut y2 = vget(fd, jf(1, k), 1, nr);
                    let _ = gemv(Trans::NoTranspose, nr as i32, kk as i32, cone, &fm, nr.max(1) as i32, &x2, 1, cone, &mut y2, 1);
                    vput(fd, jf(1, k), 1, nr, &y2);
                }
                if k < n + nrhs {
                    let cols = (n + nrhs - k) as usize;
                    let kk = k as usize;
                    if $conj {
                        // ZGEMM('N', 'C', 1, N+NRHS-K, K, -ONE, A(I,1), LDA, F(K+1,1), LDF, ONE, A(I,K+1), LDA)
                        let am = block(ad, ia(i, 1), ld, 1, kk);
                        let fm = block(fd, jf(k + 1, 1), ldfu, cols, kk);
                        let mut cm = block(ad, ia(i, k + 1), ld, 1, cols);
                        let _ = gemm(Trans::NoTranspose, ct, 1, cols as i32, kk as i32, cneg1, &am, 1, &fm, cols.max(1) as i32, cone, &mut cm, 1);
                        put_block(ad, ia(i, k + 1), ld, 1, cols, &cm);
                    } else {
                        let fm = block(fd, jf(k + 1, 1), ldfu, cols, kk);
                        let x = vget(ad, ia(i, 1), ld, kk);
                        let mut y = vget(ad, ia(i, k + 1), ld, cols);
                        let _ = gemv(Trans::NoTranspose, cols as i32, kk as i32, cneg1, &fm, cols.max(1) as i32, &x, 1, cone, &mut y, 1);
                        vput(ad, ia(i, k + 1), ld, cols, &y);
                    }
                }
                ad[ia(i, k)] = aik;
                if k < minmnfact {
                    for j in k + 1..=n {
                        let jj = (j - 1) as usize;
                        if v1[jj] != zero {
                            let mut temp = ad[ia(i, j)].modulus() / v1[jj];
                            temp = (one + temp) * (one - temp);
                            // MAX(ZERO, TEMP): the second argument wins only if strictly larger
                            temp = if temp > zero { temp } else { zero };
                            let ratio = v1[jj] / v2[jj];
                            let temp2 = temp * (ratio * ratio);
                            if temp2 <= tol3z {
                                iw[(j - 2) as usize] = lsticc;
                                lsticc = j;
                            } else {
                                v1[jj] = v1[jj] * temp.sqrt();
                            }
                        }
                    }
                }
            }
            *kb = k;
            let if_ = i;
            if *kb < minmnupdt {
                upd(ad, fd, if_, n + nrhs - *kb, *kb, *kb + 1, *kb + 1);
            }
            while lsticc > 0 {
                let itemp = iw[(lsticc - 2) as usize];
                let col = vget(ad, ia(if_ + 1, lsticc), 1, (m - if_) as usize);
                v1[(lsticc - 1) as usize] = $nrm2(m - if_, &col, 1);
                v2[(lsticc - 1) as usize] = v1[(lsticc - 1) as usize];
                lsticc = itemp;
            }
            info
        }
    };
}

laqp3rk_wrapper!(
    /// Real Single Precision implementation of `laqp3rk`
    slaqp3rk,
    f32,
    f32,
    slamch,
    slarfg,
    snrm2,
    isamax,
    false
);
laqp3rk_wrapper!(
    /// Real Double Precision implementation of `laqp3rk`
    dlaqp3rk,
    f64,
    f64,
    dlamch,
    dlarfg,
    dnrm2,
    idamax,
    false
);
laqp3rk_wrapper!(
    /// Complex Single Precision implementation of `laqp3rk`
    claqp3rk,
    Complex<f32>,
    f32,
    slamch,
    clarfg,
    scnrm2,
    isamax,
    true
);
laqp3rk_wrapper!(
    /// Complex Double Precision implementation of `laqp3rk`
    zlaqp3rk,
    Complex<f64>,
    f64,
    dlamch,
    zlarfg,
    dznrm2,
    idamax,
    true
);
