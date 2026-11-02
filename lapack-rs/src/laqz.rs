//! Aggressive-early-deflation QZ iteration (`laqz0`) and its helpers.
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! `laqz0` computes the generalized Schur form of an upper Hessenberg /
//! upper triangular pair `(A, B)` with the multishift QZ iteration and
//! aggressive early deflation; below the crossover size `nmin` (and in
//! recursive calls beyond depth two) it simply calls [`crate::hgeqz`].
//! The real driver is built from `laqz1` (shift polynomial), `laqz2` (bulge
//! chase step), `laqz3` (deflation window) and `laqz4` (multishift sweep).
//!
//! # Arguments
//! - `wants`, `wantq`, `wantz`: As for `hgeqz`.
//! - `n`, `ilo`, `ihi`, `a`, `lda`, `b`, `ldb`: The pair.
//! - `alphar`, `alphai`, `beta`: The eigenvalues.
//! - `q`, `ldq`, `z`, `ldz`: The accumulated transformations.
//! - `work`: Workspace; its length is `LWORK`. `?laqz0_work_size` gives the
//!   size the reference's workspace query returns.
//! - `rec`: The recursion depth (callers pass `0`).
//!
//! # Returns
//! `info`: `0` on success, otherwise as for `hgeqz` (or `istop + 1` when the
//! iteration limit was reached before the final `hgeqz` clean-up).

#![allow(
    clippy::cast_lossless,
    clippy::cast_precision_loss,
    clippy::type_complexity,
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
    clippy::unnecessary_cast,
    clippy::similar_names,
    clippy::many_single_char_names,
    clippy::cognitive_complexity,
    clippy::collapsible_if,
    clippy::redundant_clone,
    clippy::items_after_statements,
    clippy::shadow_unrelated,
    clippy::int_plus_one,
    clippy::range_minus_one,
    clippy::fn_params_excessive_bools,
    clippy::manual_range_contains,
    clippy::nonminimal_bool,
    clippy::neg_cmp_op_on_partial_ord,
    clippy::branches_sharing_code,
    clippy::useless_let_if_seq,
    clippy::needless_late_init,
    clippy::missing_const_for_fn,
    clippy::single_match_else
)]

use crate::helpers::GfMaxMin;
use fortran_array::prelude::*;

use crate::blas::rot::rot;
use crate::error::{LapackError, Result};
use crate::gghd3::rotate;
use crate::helpers::blocks::block;
use crate::helpers::jsv::laset;
use crate::hgeqz::{dhgeqz, shgeqz};
use crate::ilaenv::ilaenv;
use crate::lag2::{dlag2, slag2};
use crate::lamch::{MachineParam, dlamch, slamch};
use crate::lanhs::{dlanhs, slanhs};
use crate::larfb_gett::gemm_w;
use crate::lartg::lartg;
use crate::options::{Compz, Norm, SchurJob, Trans};
use crate::orm22::lacpy_w;
use crate::tgexc::{dtgexc, stgexc};

macro_rules! laqz_real {
    ($m:ident, $t:ty, $pfx:expr, $hgeqz:ident, $tgexc:ident, $lag2:ident, $lanhs:ident, $lam:ident,
     $laqz0:ident, $ws:ident, $laqz1:ident, $laqz2:ident, $laqz3:ident, $laqz3_ws:ident,
     $laqz4:ident, $laqz4_ws:ident) => {
        mod $m {
            use super::*;

            type T = $t;

            fn rt(d: &mut [T], len: i32, x: usize, incx: usize, y: usize, incy: usize, c: T, s: T) {
                rotate::<T, T>(d, rot::<T>, len, x, incx, y, incy, c, s);
            }

            /// `LAQZ1`: first column of the shift polynomial.
            pub(super) fn laqz1(
                a: &[T],
                ao: usize,
                lda: usize,
                b: &[T],
                bo: usize,
                ldb: usize,
                sr1: T,
                sr2: T,
                si: T,
                beta1: T,
                beta2: T,
                v: &mut [T; 3],
            ) {
                let safmin = $lam(MachineParam::SafeMin);
                let safmax = 1.0 / safmin;
                let ga = |i: usize, j: usize| a[ao + (i - 1) + (j - 1) * lda];
                let gb = |i: usize, j: usize| b[bo + (i - 1) + (j - 1) * ldb];
                let mut w1 = beta1 * ga(1, 1) - sr1 * gb(1, 1);
                let mut w2 = beta1 * ga(2, 1) - sr1 * gb(2, 1);
                let scale1 = w1.abs().sqrt() * w2.abs().sqrt();
                if scale1 >= safmin && scale1 <= safmax {
                    w1 = w1 / scale1;
                    w2 = w2 / scale1;
                }
                w2 = w2 / gb(2, 2);
                w1 = (w1 - gb(1, 2) * w2) / gb(1, 1);
                let scale2 = w1.abs().sqrt() * w2.abs().sqrt();
                if scale2 >= safmin && scale2 <= safmax {
                    w1 = w1 / scale2;
                    w2 = w2 / scale2;
                }
                v[0] =
                    beta2 * (ga(1, 1) * w1 + ga(1, 2) * w2) - sr2 * (gb(1, 1) * w1 + gb(1, 2) * w2);
                v[1] =
                    beta2 * (ga(2, 1) * w1 + ga(2, 2) * w2) - sr2 * (gb(2, 1) * w1 + gb(2, 2) * w2);
                v[2] =
                    beta2 * (ga(3, 1) * w1 + ga(3, 2) * w2) - sr2 * (gb(3, 1) * w1 + gb(3, 2) * w2);
                v[0] = v[0] + si * si * gb(1, 1) / scale1 / scale2;
                if v[0].abs() > safmax
                    || v[1].abs() > safmax
                    || v[2].abs() > safmax
                    || v[0].is_nan()
                    || v[1].is_nan()
                    || v[2].is_nan()
                {
                    v[0] = 0.0;
                    v[1] = 0.0;
                    v[2] = 0.0;
                }
            }

            /// `LAQZ2`: chases a 3x3 bulge one step.
            pub(super) fn laqz2(
                ilq: bool,
                ilz: bool,
                k: i32,
                istartm: i32,
                istopm: i32,
                ihi: i32,
                a: &mut [T],
                lda: usize,
                b: &mut [T],
                ldb: usize,
                nq: i32,
                qstart: i32,
                q: &mut [T],
                ldq: usize,
                nz: i32,
                zstart: i32,
                z: &mut [T],
                ldz: usize,
            ) {
                let ia = |i: i32, j: i32| (i - 1) as usize + (j - 1) as usize * lda;
                let ib = |i: i32, j: i32| (i - 1) as usize + (j - 1) as usize * ldb;
                let iq = |i: i32, j: i32| (i - 1) as usize + (j - 1) as usize * ldq;
                let iz = |i: i32, j: i32| (i - 1) as usize + (j - 1) as usize * ldz;
                let (mut c1, mut s1, mut c2, mut s2, mut temp) =
                    (0.0 as T, 0.0 as T, 0.0 as T, 0.0 as T, 0.0 as T);
                let mut h = [0.0 as T; 6]; // H(2,3), column major
                if k + 2 == ihi {
                    for j in 0..3 {
                        for i in 0..2 {
                            h[i + 2 * j] = b[ib(ihi - 1 + i as i32, ihi - 2 + j as i32)];
                        }
                    }
                } else {
                    for j in 0..3 {
                        for i in 0..2 {
                            h[i + 2 * j] = b[ib(k + 1 + i as i32, k + j as i32)];
                        }
                    }
                }
                lartg(h[0], h[1], &mut c1, &mut s1, &mut temp);
                h[1] = 0.0;
                h[0] = temp;
                rt(&mut h, 2, 2, 2, 3, 2, c1, s1);
                lartg(h[5], h[3], &mut c1, &mut s1, &mut temp);
                rt(&mut h, 1, 4, 1, 2, 1, c1, s1);
                lartg(h[2], h[0], &mut c2, &mut s2, &mut temp);
                if k + 2 == ihi {
                    rt(
                        b,
                        ihi - istartm + 1,
                        ib(istartm, ihi),
                        1,
                        ib(istartm, ihi - 1),
                        1,
                        c1,
                        s1,
                    );
                    rt(
                        b,
                        ihi - istartm + 1,
                        ib(istartm, ihi - 1),
                        1,
                        ib(istartm, ihi - 2),
                        1,
                        c2,
                        s2,
                    );
                    b[ib(ihi - 1, ihi - 2)] = 0.0;
                    b[ib(ihi, ihi - 2)] = 0.0;
                    rt(
                        a,
                        ihi - istartm + 1,
                        ia(istartm, ihi),
                        1,
                        ia(istartm, ihi - 1),
                        1,
                        c1,
                        s1,
                    );
                    rt(
                        a,
                        ihi - istartm + 1,
                        ia(istartm, ihi - 1),
                        1,
                        ia(istartm, ihi - 2),
                        1,
                        c2,
                        s2,
                    );
                    if ilz {
                        rt(
                            z,
                            nz,
                            iz(1, ihi - zstart + 1),
                            1,
                            iz(1, ihi - 1 - zstart + 1),
                            1,
                            c1,
                            s1,
                        );
                        rt(
                            z,
                            nz,
                            iz(1, ihi - 1 - zstart + 1),
                            1,
                            iz(1, ihi - 2 - zstart + 1),
                            1,
                            c2,
                            s2,
                        );
                    }
                    lartg(
                        a[ia(ihi - 1, ihi - 2)],
                        a[ia(ihi, ihi - 2)],
                        &mut c1,
                        &mut s1,
                        &mut temp,
                    );
                    a[ia(ihi - 1, ihi - 2)] = temp;
                    a[ia(ihi, ihi - 2)] = 0.0;
                    rt(
                        a,
                        istopm - ihi + 2,
                        ia(ihi - 1, ihi - 1),
                        lda,
                        ia(ihi, ihi - 1),
                        lda,
                        c1,
                        s1,
                    );
                    rt(
                        b,
                        istopm - ihi + 2,
                        ib(ihi - 1, ihi - 1),
                        ldb,
                        ib(ihi, ihi - 1),
                        ldb,
                        c1,
                        s1,
                    );
                    if ilq {
                        rt(
                            q,
                            nq,
                            iq(1, ihi - 1 - qstart + 1),
                            1,
                            iq(1, ihi - qstart + 1),
                            1,
                            c1,
                            s1,
                        );
                    }
                    lartg(
                        b[ib(ihi, ihi)],
                        b[ib(ihi, ihi - 1)],
                        &mut c1,
                        &mut s1,
                        &mut temp,
                    );
                    b[ib(ihi, ihi)] = temp;
                    b[ib(ihi, ihi - 1)] = 0.0;
                    rt(
                        b,
                        ihi - istartm,
                        ib(istartm, ihi),
                        1,
                        ib(istartm, ihi - 1),
                        1,
                        c1,
                        s1,
                    );
                    rt(
                        a,
                        ihi - istartm + 1,
                        ia(istartm, ihi),
                        1,
                        ia(istartm, ihi - 1),
                        1,
                        c1,
                        s1,
                    );
                    if ilz {
                        rt(
                            z,
                            nz,
                            iz(1, ihi - zstart + 1),
                            1,
                            iz(1, ihi - 1 - zstart + 1),
                            1,
                            c1,
                            s1,
                        );
                    }
                } else {
                    rt(
                        a,
                        k + 3 - istartm + 1,
                        ia(istartm, k + 2),
                        1,
                        ia(istartm, k + 1),
                        1,
                        c1,
                        s1,
                    );
                    rt(
                        a,
                        k + 3 - istartm + 1,
                        ia(istartm, k + 1),
                        1,
                        ia(istartm, k),
                        1,
                        c2,
                        s2,
                    );
                    rt(
                        b,
                        k + 2 - istartm + 1,
                        ib(istartm, k + 2),
                        1,
                        ib(istartm, k + 1),
                        1,
                        c1,
                        s1,
                    );
                    rt(
                        b,
                        k + 2 - istartm + 1,
                        ib(istartm, k + 1),
                        1,
                        ib(istartm, k),
                        1,
                        c2,
                        s2,
                    );
                    if ilz {
                        rt(
                            z,
                            nz,
                            iz(1, k + 2 - zstart + 1),
                            1,
                            iz(1, k + 1 - zstart + 1),
                            1,
                            c1,
                            s1,
                        );
                        rt(
                            z,
                            nz,
                            iz(1, k + 1 - zstart + 1),
                            1,
                            iz(1, k - zstart + 1),
                            1,
                            c2,
                            s2,
                        );
                    }
                    b[ib(k + 1, k)] = 0.0;
                    b[ib(k + 2, k)] = 0.0;
                    lartg(
                        a[ia(k + 2, k)],
                        a[ia(k + 3, k)],
                        &mut c1,
                        &mut s1,
                        &mut temp,
                    );
                    a[ia(k + 2, k)] = temp;
                    a[ia(k + 3, k)] = 0.0;
                    lartg(
                        a[ia(k + 1, k)],
                        a[ia(k + 2, k)],
                        &mut c2,
                        &mut s2,
                        &mut temp,
                    );
                    a[ia(k + 1, k)] = temp;
                    a[ia(k + 2, k)] = 0.0;
                    rt(
                        a,
                        istopm - k,
                        ia(k + 2, k + 1),
                        lda,
                        ia(k + 3, k + 1),
                        lda,
                        c1,
                        s1,
                    );
                    rt(
                        a,
                        istopm - k,
                        ia(k + 1, k + 1),
                        lda,
                        ia(k + 2, k + 1),
                        lda,
                        c2,
                        s2,
                    );
                    rt(
                        b,
                        istopm - k,
                        ib(k + 2, k + 1),
                        ldb,
                        ib(k + 3, k + 1),
                        ldb,
                        c1,
                        s1,
                    );
                    rt(
                        b,
                        istopm - k,
                        ib(k + 1, k + 1),
                        ldb,
                        ib(k + 2, k + 1),
                        ldb,
                        c2,
                        s2,
                    );
                    if ilq {
                        rt(
                            q,
                            nq,
                            iq(1, k + 2 - qstart + 1),
                            1,
                            iq(1, k + 3 - qstart + 1),
                            1,
                            c1,
                            s1,
                        );
                        rt(
                            q,
                            nq,
                            iq(1, k + 1 - qstart + 1),
                            1,
                            iq(1, k + 2 - qstart + 1),
                            1,
                            c2,
                            s2,
                        );
                    }
                }
            }

            /// `Y := op(X) * op(Y)` through the compact `work` window (`Y` is the right operand).
            fn mul_l(
                ta: Trans,
                tb: Trans,
                m: usize,
                n: usize,
                k: usize,
                x: &[T],
                xo: usize,
                ldx: usize,
                y: &mut [T],
                yo: usize,
                ldy: usize,
                work: &mut [T],
                ldw: usize,
            ) {
                gemm_w(
                    ta, tb, m, n, k, 1.0, x, xo, ldx, y, yo, ldy, 0.0, work, 0, ldw,
                );
                lacpy_w(m, n, work, 0, ldw, y, yo, ldy);
            }

            /// `Y := op(Y) * op(X)` through the compact `work` window (`Y` is the left operand).
            fn mul_r(
                ta: Trans,
                tb: Trans,
                m: usize,
                n: usize,
                k: usize,
                x: &[T],
                xo: usize,
                ldx: usize,
                y: &mut [T],
                yo: usize,
                ldy: usize,
                work: &mut [T],
                ldw: usize,
            ) {
                gemm_w(
                    ta, tb, m, n, k, 1.0, y, yo, ldy, x, xo, ldx, 0.0, work, 0, ldw,
                );
                lacpy_w(m, n, work, 0, ldw, y, yo, ldy);
            }

            /// `LAQZ4`: one multishift QZ sweep.
            pub(super) fn laqz4(
                ilschur: bool,
                ilq: bool,
                ilz: bool,
                n: i32,
                ilo: i32,
                ihi: i32,
                nshifts: i32,
                nblock_desired: i32,
                sr: &mut [T],
                si: &mut [T],
                ss: &mut [T],
                a: &mut [T],
                lda: usize,
                b: &mut [T],
                ldb: usize,
                q: &mut [T],
                ldq: usize,
                z: &mut [T],
                ldz: usize,
                qc: &mut [T],
                ldqc: usize,
                zc: &mut [T],
                ldzc: usize,
                work: &mut [T],
            ) {
                if nshifts < 2 || ilo >= ihi {
                    return;
                }
                let ia = |i: i32, j: i32| (i - 1) as usize + (j - 1) as usize * lda;
                let ib = |i: i32, j: i32| (i - 1) as usize + (j - 1) as usize * ldb;
                let iq = |i: i32, j: i32| (i - 1) as usize + (j - 1) as usize * ldq;
                let iz = |i: i32, j: i32| (i - 1) as usize + (j - 1) as usize * ldz;
                let iqc = |i: i32, j: i32| (i - 1) as usize + (j - 1) as usize * ldqc;
                let (istartm, istopm) = if ilschur { (1, n) } else { (ilo, ihi) };
                let nn = Trans::NoTranspose;
                let tt = Trans::Transpose;
                let mut i = 1;
                while i <= nshifts - 2 {
                    let iu = (i - 1) as usize;
                    if si[iu] != -si[iu + 1] {
                        let swap = sr[iu];
                        sr[iu] = sr[iu + 1];
                        sr[iu + 1] = sr[iu + 2];
                        sr[iu + 2] = swap;
                        let swap = si[iu];
                        si[iu] = si[iu + 1];
                        si[iu + 1] = si[iu + 2];
                        si[iu + 2] = swap;
                        let swap = ss[iu];
                        ss[iu] = ss[iu + 1];
                        ss[iu + 1] = ss[iu + 2];
                        ss[iu + 2] = swap;
                    }
                    i += 2;
                }
                let ns = nshifts - nshifts % 2;
                let npos = 1.max(nblock_desired - ns);
                let (nsu, nbu) = (ns as usize, nblock_desired as usize);
                let _ = nbu;
                laset('A', nsu + 1, nsu + 1, 0.0, 1.0, qc, 0, ldqc);
                laset('A', nsu, nsu, 0.0, 1.0, zc, 0, ldzc);
                let (mut c1, mut s1, mut c2, mut s2, mut temp) =
                    (0.0 as T, 0.0 as T, 0.0 as T, 0.0 as T, 0.0 as T);
                let mut i = 1;
                while i <= ns {
                    let iu = (i - 1) as usize;
                    let mut v = [0.0 as T; 3];
                    laqz1(
                        a,
                        ia(ilo, ilo),
                        lda,
                        b,
                        ib(ilo, ilo),
                        ldb,
                        sr[iu],
                        sr[iu + 1],
                        si[iu],
                        ss[iu],
                        ss[iu + 1],
                        &mut v,
                    );
                    let mut r = 0.0 as T;
                    lartg(v[1], v[2], &mut c1, &mut s1, &mut r);
                    v[1] = r;
                    lartg(v[0], v[1], &mut c2, &mut s2, &mut temp);
                    rt(a, ns, ia(ilo + 1, ilo), lda, ia(ilo + 2, ilo), lda, c1, s1);
                    rt(a, ns, ia(ilo, ilo), lda, ia(ilo + 1, ilo), lda, c2, s2);
                    rt(b, ns, ib(ilo + 1, ilo), ldb, ib(ilo + 2, ilo), ldb, c1, s1);
                    rt(b, ns, ib(ilo, ilo), ldb, ib(ilo + 1, ilo), ldb, c2, s2);
                    rt(qc, ns + 1, iqc(1, 2), 1, iqc(1, 3), 1, c1, s1);
                    rt(qc, ns + 1, iqc(1, 1), 1, iqc(1, 2), 1, c2, s2);
                    let mut j = 1;
                    while j <= ns - 1 - i {
                        laqz2(
                            true,
                            true,
                            j,
                            1,
                            ns,
                            ihi - ilo + 1,
                            &mut a[ia(ilo, ilo)..],
                            lda,
                            &mut b[ib(ilo, ilo)..],
                            ldb,
                            ns + 1,
                            1,
                            qc,
                            ldqc,
                            ns,
                            1,
                            zc,
                            ldzc,
                        );
                        j += 1;
                    }
                    i += 2;
                }
                let mut sheight = ns + 1;
                let mut swidth = istopm - (ilo + ns) + 1;
                let shu = |x: i32| x as usize;
                if swidth > 0 {
                    mul_l(
                        tt,
                        nn,
                        shu(sheight),
                        shu(swidth),
                        shu(sheight),
                        qc,
                        0,
                        ldqc,
                        a,
                        ia(ilo, ilo + ns),
                        lda,
                        work,
                        shu(sheight),
                    );
                    mul_l(
                        tt,
                        nn,
                        shu(sheight),
                        shu(swidth),
                        shu(sheight),
                        qc,
                        0,
                        ldqc,
                        b,
                        ib(ilo, ilo + ns),
                        ldb,
                        work,
                        shu(sheight),
                    );
                }
                if ilq {
                    mul_r(
                        nn,
                        nn,
                        nsu_n(n),
                        shu(sheight),
                        shu(sheight),
                        qc,
                        0,
                        ldqc,
                        q,
                        iq(1, ilo),
                        ldq,
                        work,
                        nsu_n(n),
                    );
                }
                sheight = ilo - 1 - istartm + 1;
                swidth = ns;
                if sheight > 0 {
                    mul_r(
                        nn,
                        nn,
                        shu(sheight),
                        shu(swidth),
                        shu(swidth),
                        zc,
                        0,
                        ldzc,
                        a,
                        ia(istartm, ilo),
                        lda,
                        work,
                        shu(sheight),
                    );
                    mul_r(
                        nn,
                        nn,
                        shu(sheight),
                        shu(swidth),
                        shu(swidth),
                        zc,
                        0,
                        ldzc,
                        b,
                        ib(istartm, ilo),
                        ldb,
                        work,
                        shu(sheight),
                    );
                }
                if ilz {
                    mul_r(
                        nn,
                        nn,
                        nsu_n(n),
                        shu(swidth),
                        shu(swidth),
                        zc,
                        0,
                        ldzc,
                        z,
                        iz(1, ilo),
                        ldz,
                        work,
                        nsu_n(n),
                    );
                }
                let mut k = ilo;
                while k < ihi - ns {
                    let np = (ihi - ns - k).min(npos);
                    let nblock = ns + np;
                    let istartb = k + 1;
                    let istopb = k + nblock - 1;
                    laset(
                        'A',
                        (ns + np) as usize,
                        (ns + np) as usize,
                        0.0,
                        1.0,
                        qc,
                        0,
                        ldqc,
                    );
                    laset(
                        'A',
                        (ns + np) as usize,
                        (ns + np) as usize,
                        0.0,
                        1.0,
                        zc,
                        0,
                        ldzc,
                    );
                    let mut i = ns - 1;
                    while i >= 0 {
                        for j in 0..=np - 1 {
                            laqz2(
                                true,
                                true,
                                k + i + j - 1,
                                istartb,
                                istopb,
                                ihi,
                                a,
                                lda,
                                b,
                                ldb,
                                nblock,
                                k + 1,
                                qc,
                                ldqc,
                                nblock,
                                k,
                                zc,
                                ldzc,
                            );
                        }
                        i -= 2;
                    }
                    sheight = ns + np;
                    swidth = istopm - (k + ns + np) + 1;
                    if swidth > 0 {
                        mul_l(
                            tt,
                            nn,
                            shu(sheight),
                            shu(swidth),
                            shu(sheight),
                            qc,
                            0,
                            ldqc,
                            a,
                            ia(k + 1, k + ns + np),
                            lda,
                            work,
                            shu(sheight),
                        );
                        mul_l(
                            tt,
                            nn,
                            shu(sheight),
                            shu(swidth),
                            shu(sheight),
                            qc,
                            0,
                            ldqc,
                            b,
                            ib(k + 1, k + ns + np),
                            ldb,
                            work,
                            shu(sheight),
                        );
                    }
                    if ilq {
                        mul_r(
                            nn,
                            nn,
                            nsu_n(n),
                            shu(nblock),
                            shu(nblock),
                            qc,
                            0,
                            ldqc,
                            q,
                            iq(1, k + 1),
                            ldq,
                            work,
                            nsu_n(n),
                        );
                    }
                    sheight = k - istartm + 1;
                    swidth = nblock;
                    if sheight > 0 {
                        mul_r(
                            nn,
                            nn,
                            shu(sheight),
                            shu(swidth),
                            shu(swidth),
                            zc,
                            0,
                            ldzc,
                            a,
                            ia(istartm, k),
                            lda,
                            work,
                            shu(sheight),
                        );
                        mul_r(
                            nn,
                            nn,
                            shu(sheight),
                            shu(swidth),
                            shu(swidth),
                            zc,
                            0,
                            ldzc,
                            b,
                            ib(istartm, k),
                            ldb,
                            work,
                            shu(sheight),
                        );
                    }
                    if ilz {
                        mul_r(
                            nn,
                            nn,
                            nsu_n(n),
                            shu(nblock),
                            shu(nblock),
                            zc,
                            0,
                            ldzc,
                            z,
                            iz(1, k),
                            ldz,
                            work,
                            nsu_n(n),
                        );
                    }
                    k += np;
                }
                laset('A', nsu, nsu, 0.0, 1.0, qc, 0, ldqc);
                laset('A', nsu + 1, nsu + 1, 0.0, 1.0, zc, 0, ldzc);
                let istartb = ihi - ns + 1;
                let istopb = ihi;
                let mut i = 1;
                while i <= ns {
                    for ishift in (ihi - i - 1)..=(ihi - 2) {
                        laqz2(
                            true,
                            true,
                            ishift,
                            istartb,
                            istopb,
                            ihi,
                            a,
                            lda,
                            b,
                            ldb,
                            ns,
                            ihi - ns + 1,
                            qc,
                            ldqc,
                            ns + 1,
                            ihi - ns,
                            zc,
                            ldzc,
                        );
                    }
                    i += 2;
                }
                sheight = ns;
                swidth = istopm - (ihi + 1) + 1;
                if swidth > 0 {
                    mul_l(
                        tt,
                        nn,
                        shu(sheight),
                        shu(swidth),
                        shu(sheight),
                        qc,
                        0,
                        ldqc,
                        a,
                        ia(ihi - ns + 1, ihi + 1),
                        lda,
                        work,
                        shu(sheight),
                    );
                    mul_l(
                        tt,
                        nn,
                        shu(sheight),
                        shu(swidth),
                        shu(sheight),
                        qc,
                        0,
                        ldqc,
                        b,
                        ib(ihi - ns + 1, ihi + 1),
                        ldb,
                        work,
                        shu(sheight),
                    );
                }
                if ilq {
                    mul_r(
                        nn,
                        nn,
                        nsu_n(n),
                        nsu,
                        nsu,
                        qc,
                        0,
                        ldqc,
                        q,
                        iq(1, ihi - ns + 1),
                        ldq,
                        work,
                        nsu_n(n),
                    );
                }
                sheight = ihi - ns - istartm + 1;
                swidth = ns + 1;
                if sheight > 0 {
                    mul_r(
                        nn,
                        nn,
                        shu(sheight),
                        shu(swidth),
                        shu(swidth),
                        zc,
                        0,
                        ldzc,
                        a,
                        ia(istartm, ihi - ns),
                        lda,
                        work,
                        shu(sheight),
                    );
                    mul_r(
                        nn,
                        nn,
                        shu(sheight),
                        shu(swidth),
                        shu(swidth),
                        zc,
                        0,
                        ldzc,
                        b,
                        ib(istartm, ihi - ns),
                        ldb,
                        work,
                        shu(sheight),
                    );
                }
                if ilz {
                    mul_r(
                        nn,
                        nn,
                        nsu_n(n),
                        nsu + 1,
                        nsu + 1,
                        zc,
                        0,
                        ldzc,
                        z,
                        iz(1, ihi - ns),
                        ldz,
                        work,
                        nsu_n(n),
                    );
                }
            }

            fn nsu_n(n: i32) -> usize {
                n as usize
            }

            /// The `hgeqz` fall-back on slices (copies in and out of compact arrays).
            pub(super) fn hgeqz_w(
                job: SchurJob,
                cq: Compz,
                cz: Compz,
                n: i32,
                ilo: i32,
                ihi: i32,
                a: &mut [T],
                lda: usize,
                b: &mut [T],
                ldb: usize,
                alphar: &mut [T],
                alphai: &mut [T],
                beta: &mut [T],
                q: &mut [T],
                ldq: usize,
                z: &mut [T],
                ldz: usize,
                work: &mut [T],
            ) -> i32 {
                let nu = n as usize;
                let mut af = block(a, 0, lda, nu, nu);
                let mut bf = block(b, 0, ldb, nu, nu);
                let mut qf = if cq != Compz::NoVectors {
                    block(q, 0, ldq, nu, nu)
                } else {
                    FortranArray::new(&[0.0 as T], &[1, 1])
                };
                let mut zf = if cz != Compz::NoVectors {
                    block(z, 0, ldz, nu, nu)
                } else {
                    FortranArray::new(&[0.0 as T], &[1, 1])
                };
                let mut arf = FortranArray::new(&alphar[..nu.max(1)], &[nu.max(1)]);
                let mut aif = FortranArray::new(&alphai[..nu.max(1)], &[nu.max(1)]);
                let mut bef = FortranArray::new(&beta[..nu.max(1)], &[nu.max(1)]);
                // HGEQZ only needs N entries of workspace (and reports the optimum in the first)
                let wl = nu.max(1).min(work.len().max(1));
                let mut wf = FortranArray::new(&work[..wl], &[wl]);
                let ldq1 = if cq != Compz::NoVectors { nu.max(1) } else { 1 };
                let ldz1 = if cz != Compz::NoVectors { nu.max(1) } else { 1 };
                let info = $hgeqz(
                    job,
                    cq,
                    cz,
                    n,
                    ilo,
                    ihi,
                    &mut af,
                    nu.max(1) as i32,
                    &mut bf,
                    nu.max(1) as i32,
                    &mut arf,
                    &mut aif,
                    &mut bef,
                    &mut qf,
                    ldq1 as i32,
                    &mut zf,
                    ldz1 as i32,
                    &mut wf,
                )
                .unwrap();
                for j in 0..nu {
                    for i in 0..nu {
                        a[i + j * lda] = af.get_data()[i + j * nu];
                        b[i + j * ldb] = bf.get_data()[i + j * nu];
                        if cq != Compz::NoVectors {
                            q[i + j * ldq] = qf.get_data()[i + j * nu];
                        }
                        if cz != Compz::NoVectors {
                            z[i + j * ldz] = zf.get_data()[i + j * nu];
                        }
                    }
                }
                alphar[..nu].copy_from_slice(&arf.get_data()[..nu]);
                alphai[..nu].copy_from_slice(&aif.get_data()[..nu]);
                beta[..nu].copy_from_slice(&bef.get_data()[..nu]);
                work[..wl].copy_from_slice(&wf.get_data()[..wl]);
                info
            }

            /// `TGEXC` on window slices, with a scratch `WORK`.
            fn tgexc_w(
                jw: i32,
                a: &mut [T],
                lda: usize,
                b: &mut [T],
                ldb: usize,
                qc: &mut [T],
                ldqc: usize,
                zc: &mut [T],
                ldzc: usize,
                ifst: i32,
                ilst: i32,
            ) {
                let ju = jw as usize;
                let mut af = block(a, 0, lda, ju, ju);
                let mut bf = block(b, 0, ldb, ju, ju);
                let mut qf = block(qc, 0, ldqc, ju, ju);
                let mut zf = block(zc, 0, ldzc, ju, ju);
                let mut w = FortranArray::new(
                    &vec![0.0 as T; (4 * ju + 16).max(1)],
                    &[(4 * ju + 16).max(1)],
                );
                let (mut f, mut l) = (ifst, ilst);
                let jj = ju.max(1) as i32;
                $tgexc(
                    true, true, jw, &mut af, jj, &mut bf, jj, &mut qf, jj, &mut zf, jj, &mut f,
                    &mut l, &mut w,
                )
                .unwrap();
                for j in 0..ju {
                    for i in 0..ju {
                        a[i + j * lda] = af.get_data()[i + j * ju];
                        b[i + j * ldb] = bf.get_data()[i + j * ju];
                        qc[i + j * ldqc] = qf.get_data()[i + j * ju];
                        zc[i + j * ldzc] = zf.get_data()[i + j * ju];
                    }
                }
            }

            /// Workspace the reference's `LWORK = -1` query of `LAQZ0` returns.
            pub(super) fn laqz0_query(
                wants: SchurJob,
                wantq: Compz,
                wantz: Compz,
                n: i32,
                ilo: i32,
                ihi: i32,
                rec: i32,
            ) -> i32 {
                if n <= 0 {
                    return 1;
                }
                let name = format!("{}LAQZ0", $pfx);
                let jb = jbcmpz(wants, wantq, wantz);
                let nmin = ilaenv(12, &name, &jb, n, ilo, ihi, -1);
                if n < nmin || rec >= 2 {
                    return 1.max(n);
                }
                let nwr0 = ilaenv(13, &name, &jb, n, ilo, ihi, -1);
                let mut nwr = 2.max(nwr0);
                nwr = (ihi - ilo + 1).min((n - 1) / 3).min(nwr);
                let (nsr, nbr) = shifts(&name, &jb, n, ilo, ihi);
                let nw = nwr.max(nmin);
                let itemp1 = laqz3_query(wants, n, ilo, ihi, nw, rec);
                let itemp2 = n * nbr;
                (itemp1 + 2 * nw * nw)
                    .max(itemp2 + 2 * nbr * nbr)
                    .max(0 * nsr)
            }

            fn jbcmpz(wants: SchurJob, wantq: Compz, wantz: Compz) -> String {
                let w = if wants == SchurJob::Schur { 'S' } else { 'E' };
                let c = |x: Compz| match x {
                    Compz::NoVectors => 'N',
                    Compz::Update => 'V',
                    Compz::Identity => 'I',
                };
                format!("{w}{}{}", c(wantq), c(wantz))
            }

            fn shifts(name: &str, jb: &str, n: i32, ilo: i32, ihi: i32) -> (i32, i32) {
                let mut nsr = ilaenv(15, name, jb, n, ilo, ihi, -1);
                nsr = nsr.min((n + 6) / 9).min(ihi - ilo);
                nsr = 2.max(nsr - nsr % 2);
                let rcost = ilaenv(17, name, jb, n, ilo, ihi, -1);
                let itemp: T = (nsr as T)
                    / (1.0 as T + (2 * nsr) as T / ((rcost as T) / 100.0 * (n as T))).sqrt();
                let mut itemp1 = itemp as i32;
                itemp1 = ((itemp1 - 1) / 4) * 4 + 4;
                (nsr, nsr + itemp1)
            }

            pub(super) fn laqz3_query(
                wants: SchurJob,
                n: i32,
                ilo: i32,
                ihi: i32,
                nw: i32,
                rec: i32,
            ) -> i32 {
                let jw = nw.min(ihi - ilo + 1);
                let mut req = if jw <= 1 { 1 } else { 4 * jw + 16 };
                req = req.max(
                    laqz0_query(wants, Compz::Update, Compz::Update, jw, 1, jw, rec + 1)
                        + 2 * jw * jw,
                );
                req = req.max(n * nw).max(2 * nw * nw + n);
                req
            }

            /// `LAQZ3`: aggressive early deflation; returns `(ns, nd, info)`.
            pub(super) fn laqz3(
                ilschur: bool,
                ilq: bool,
                ilz: bool,
                n: i32,
                ilo: i32,
                ihi: i32,
                nw: i32,
                a: &mut [T],
                lda: usize,
                b: &mut [T],
                ldb: usize,
                q: &mut [T],
                ldq: usize,
                z: &mut [T],
                ldz: usize,
                alphar: &mut [T],
                alphai: &mut [T],
                beta: &mut [T],
                qc: &mut [T],
                ldqc: usize,
                zc: &mut [T],
                ldzc: usize,
                work: &mut [T],
                rec: i32,
            ) -> (i32, i32, i32) {
                let jw = nw.min(ihi - ilo + 1);
                let kwtop = ihi - jw + 1;
                let ia = |i: i32, j: i32| (i - 1) as usize + (j - 1) as usize * lda;
                let ib = |i: i32, j: i32| (i - 1) as usize + (j - 1) as usize * ldb;
                let iq = |i: i32, j: i32| (i - 1) as usize + (j - 1) as usize * ldq;
                let iz = |i: i32, j: i32| (i - 1) as usize + (j - 1) as usize * ldz;
                let iqc = |i: i32, j: i32| (i - 1) as usize + (j - 1) as usize * ldqc;
                let izc = |i: i32, j: i32| (i - 1) as usize + (j - 1) as usize * ldzc;
                let ju = jw as usize;
                let s = if kwtop == ilo {
                    0.0 as T
                } else {
                    a[ia(kwtop, kwtop - 1)]
                };
                let safmin = $lam(MachineParam::SafeMin);
                let ulp = $lam(MachineParam::Precision);
                let smlnum = safmin * ((n as T) / ulp);
                if ihi == kwtop {
                    alphar[(kwtop - 1) as usize] = a[ia(kwtop, kwtop)];
                    alphai[(kwtop - 1) as usize] = 0.0;
                    beta[(kwtop - 1) as usize] = b[ib(kwtop, kwtop)];
                    if s.abs() <= smlnum.gmax(ulp * a[ia(kwtop, kwtop)].abs()) {
                        if kwtop > ilo {
                            a[ia(kwtop, kwtop - 1)] = 0.0;
                        }
                    }
                }
                lacpy_w(ju, ju, a, ia(kwtop, kwtop), lda, work, 0, ju);
                lacpy_w(ju, ju, b, ib(kwtop, kwtop), ldb, work, ju * ju, ju);
                laset('A', ju, ju, 0.0, 1.0, qc, 0, ldqc);
                laset('A', ju, ju, 0.0, 1.0, zc, 0, ldzc);
                let qz_small_info = {
                    let (aoff, boff) = (ia(kwtop, kwtop), ib(kwtop, kwtop));
                    let (_, w2) = work.split_at_mut(2 * ju * ju);
                    laqz0_impl(
                        SchurJob::Schur,
                        Compz::Update,
                        Compz::Update,
                        jw,
                        1,
                        jw,
                        &mut a[aoff..],
                        lda,
                        &mut b[boff..],
                        ldb,
                        alphar,
                        alphai,
                        beta,
                        qc,
                        ldqc,
                        zc,
                        ldzc,
                        w2,
                        rec + 1,
                    )
                };
                if qz_small_info != 0 {
                    lacpy_w(ju, ju, work, 0, ju, a, ia(kwtop, kwtop), lda);
                    lacpy_w(ju, ju, work, ju * ju, ju, b, ib(kwtop, kwtop), ldb);
                    return (jw - qz_small_info, 0, 0);
                }
                let kwbot;
                if kwtop == ilo || s == 0.0 {
                    kwbot = kwtop - 1;
                } else {
                    let mut kb = ihi;
                    let mut k = 1;
                    let mut k2 = 1;
                    while k <= jw {
                        let mut bulge = false;
                        if kb - kwtop + 1 >= 2 {
                            bulge = a[ia(kb, kb - 1)] != 0.0;
                        }
                        if bulge {
                            let mut temp = a[ia(kb, kb)].abs()
                                + a[ia(kb, kb - 1)].abs().sqrt() * a[ia(kb - 1, kb)].abs().sqrt();
                            if temp == 0.0 {
                                temp = s.abs();
                            }
                            if (s * qc[iqc(1, kb - kwtop)])
                                .abs()
                                .max((s * qc[iqc(1, kb - kwtop + 1)]).abs())
                                <= smlnum.gmax(ulp * temp)
                            {
                                kb -= 2;
                            } else {
                                let (aoff, boff) = (ia(kwtop, kwtop), ib(kwtop, kwtop));
                                tgexc_w(
                                    jw,
                                    &mut a[aoff..],
                                    lda,
                                    &mut b[boff..],
                                    ldb,
                                    qc,
                                    ldqc,
                                    zc,
                                    ldzc,
                                    kb - kwtop + 1,
                                    k2,
                                );
                                k2 += 2;
                            }
                            k += 2;
                        } else {
                            let mut temp = a[ia(kb, kb)].abs();
                            if temp == 0.0 {
                                temp = s.abs();
                            }
                            if (s * qc[iqc(1, kb - kwtop + 1)]).abs() <= (ulp * temp).max(smlnum) {
                                kb -= 1;
                            } else {
                                let (aoff, boff) = (ia(kwtop, kwtop), ib(kwtop, kwtop));
                                tgexc_w(
                                    jw,
                                    &mut a[aoff..],
                                    lda,
                                    &mut b[boff..],
                                    ldb,
                                    qc,
                                    ldqc,
                                    zc,
                                    ldzc,
                                    kb - kwtop + 1,
                                    k2,
                                );
                                k2 += 1;
                            }
                            k += 1;
                        }
                    }
                    kwbot = kb;
                }
                let nd = ihi - kwbot;
                let ns = jw - nd;
                let mut k = kwtop;
                while k <= ihi {
                    let mut bulge = false;
                    if k < ihi && a[ia(k + 1, k)] != 0.0 {
                        bulge = true;
                    }
                    if bulge {
                        let aw = FortranArray::new(
                            &block(a, ia(k, k), lda, 2, 2).get_data().to_vec(),
                            &[2, 2],
                        );
                        let bw = FortranArray::new(
                            &block(b, ib(k, k), ldb, 2, 2).get_data().to_vec(),
                            &[2, 2],
                        );
                        let (mut s1, mut s2, mut wr1, mut wr2, mut wi) =
                            (0.0 as T, 0.0 as T, 0.0 as T, 0.0 as T, 0.0 as T);
                        $lag2(
                            &aw, 2, &bw, 2, safmin, &mut s1, &mut s2, &mut wr1, &mut wr2, &mut wi,
                        );
                        let ku = (k - 1) as usize;
                        beta[ku] = s1;
                        beta[ku + 1] = s2;
                        alphar[ku] = wr1;
                        alphar[ku + 1] = wr2;
                        alphai[ku] = wi;
                        alphai[ku + 1] = -alphai[ku];
                        k += 2;
                    } else {
                        let ku = (k - 1) as usize;
                        alphar[ku] = a[ia(k, k)];
                        alphai[ku] = 0.0;
                        beta[ku] = b[ib(k, k)];
                        k += 1;
                    }
                }
                let (mut c1, mut s1, mut temp) = (0.0 as T, 0.0 as T, 0.0 as T);
                if kwtop != ilo && s != 0.0 {
                    let a_kt = a[ia(kwtop, kwtop - 1)];
                    for (idx, kk) in (kwtop..=kwbot).enumerate() {
                        a[ia(kk, kwtop - 1)] = a_kt * qc[iqc(1, 1 + idx as i32)];
                    }
                    let mut k = kwbot - 1;
                    while k >= kwtop {
                        lartg(
                            a[ia(k, kwtop - 1)],
                            a[ia(k + 1, kwtop - 1)],
                            &mut c1,
                            &mut s1,
                            &mut temp,
                        );
                        a[ia(k, kwtop - 1)] = temp;
                        a[ia(k + 1, kwtop - 1)] = 0.0;
                        let k2 = kwtop.max(k - 1);
                        rt(a, ihi - k2 + 1, ia(k, k2), lda, ia(k + 1, k2), lda, c1, s1);
                        rt(
                            b,
                            ihi - (k - 1) + 1,
                            ib(k, k - 1),
                            ldb,
                            ib(k + 1, k - 1),
                            ldb,
                            c1,
                            s1,
                        );
                        rt(
                            qc,
                            jw,
                            iqc(1, k - kwtop + 1),
                            1,
                            iqc(1, k + 1 - kwtop + 1),
                            1,
                            c1,
                            s1,
                        );
                        k -= 1;
                    }
                    let istartm = kwtop;
                    let istopm = ihi;
                    let mut k = kwbot - 1;
                    while k >= kwtop {
                        if k >= kwtop + 1 && a[ia(k + 1, k - 1)] != 0.0 {
                            for k2 in (k - 1)..=(kwbot - 2) {
                                laqz2(
                                    true,
                                    true,
                                    k2,
                                    kwtop,
                                    kwtop + jw - 1,
                                    kwbot,
                                    a,
                                    lda,
                                    b,
                                    ldb,
                                    jw,
                                    kwtop,
                                    qc,
                                    ldqc,
                                    jw,
                                    kwtop,
                                    zc,
                                    ldzc,
                                );
                            }
                            k -= 2;
                        } else {
                            for k2 in k..=(kwbot - 2) {
                                lartg(
                                    b[ib(k2 + 1, k2 + 1)],
                                    b[ib(k2 + 1, k2)],
                                    &mut c1,
                                    &mut s1,
                                    &mut temp,
                                );
                                b[ib(k2 + 1, k2 + 1)] = temp;
                                b[ib(k2 + 1, k2)] = 0.0;
                                rt(
                                    a,
                                    k2 + 2 - istartm + 1,
                                    ia(istartm, k2 + 1),
                                    1,
                                    ia(istartm, k2),
                                    1,
                                    c1,
                                    s1,
                                );
                                rt(
                                    b,
                                    k2 - istartm + 1,
                                    ib(istartm, k2 + 1),
                                    1,
                                    ib(istartm, k2),
                                    1,
                                    c1,
                                    s1,
                                );
                                rt(
                                    zc,
                                    jw,
                                    izc(1, k2 + 1 - kwtop + 1),
                                    1,
                                    izc(1, k2 - kwtop + 1),
                                    1,
                                    c1,
                                    s1,
                                );
                                lartg(
                                    a[ia(k2 + 1, k2)],
                                    a[ia(k2 + 2, k2)],
                                    &mut c1,
                                    &mut s1,
                                    &mut temp,
                                );
                                a[ia(k2 + 1, k2)] = temp;
                                a[ia(k2 + 2, k2)] = 0.0;
                                rt(
                                    a,
                                    istopm - k2,
                                    ia(k2 + 1, k2 + 1),
                                    lda,
                                    ia(k2 + 2, k2 + 1),
                                    lda,
                                    c1,
                                    s1,
                                );
                                rt(
                                    b,
                                    istopm - k2,
                                    ib(k2 + 1, k2 + 1),
                                    ldb,
                                    ib(k2 + 2, k2 + 1),
                                    ldb,
                                    c1,
                                    s1,
                                );
                                rt(
                                    qc,
                                    jw,
                                    iqc(1, k2 + 1 - kwtop + 1),
                                    1,
                                    iqc(1, k2 + 2 - kwtop + 1),
                                    1,
                                    c1,
                                    s1,
                                );
                            }
                            lartg(
                                b[ib(kwbot, kwbot)],
                                b[ib(kwbot, kwbot - 1)],
                                &mut c1,
                                &mut s1,
                                &mut temp,
                            );
                            b[ib(kwbot, kwbot)] = temp;
                            b[ib(kwbot, kwbot - 1)] = 0.0;
                            rt(
                                b,
                                kwbot - istartm,
                                ib(istartm, kwbot),
                                1,
                                ib(istartm, kwbot - 1),
                                1,
                                c1,
                                s1,
                            );
                            rt(
                                a,
                                kwbot - istartm + 1,
                                ia(istartm, kwbot),
                                1,
                                ia(istartm, kwbot - 1),
                                1,
                                c1,
                                s1,
                            );
                            rt(
                                zc,
                                jw,
                                izc(1, kwbot - kwtop + 1),
                                1,
                                izc(1, kwbot - 1 - kwtop + 1),
                                1,
                                c1,
                                s1,
                            );
                            k -= 1;
                        }
                    }
                }
                let (istartm, istopm) = if ilschur { (1, n) } else { (ilo, ihi) };
                let nn = Trans::NoTranspose;
                let tt = Trans::Transpose;
                let uz = |x: i32| x as usize;
                if istopm - ihi > 0 {
                    mul_l(
                        tt,
                        nn,
                        ju,
                        uz(istopm - ihi),
                        ju,
                        qc,
                        0,
                        ldqc,
                        a,
                        ia(kwtop, ihi + 1),
                        lda,
                        work,
                        ju,
                    );
                    mul_l(
                        tt,
                        nn,
                        ju,
                        uz(istopm - ihi),
                        ju,
                        qc,
                        0,
                        ldqc,
                        b,
                        ib(kwtop, ihi + 1),
                        ldb,
                        work,
                        ju,
                    );
                }
                if ilq {
                    mul_r(
                        nn,
                        nn,
                        uz(n),
                        ju,
                        ju,
                        qc,
                        0,
                        ldqc,
                        q,
                        iq(1, kwtop),
                        ldq,
                        work,
                        uz(n),
                    );
                }
                if kwtop - 1 - istartm + 1 > 0 {
                    let h = uz(kwtop - istartm);
                    mul_r(
                        nn,
                        nn,
                        h,
                        ju,
                        ju,
                        zc,
                        0,
                        ldzc,
                        a,
                        ia(istartm, kwtop),
                        lda,
                        work,
                        h,
                    );
                    mul_r(
                        nn,
                        nn,
                        h,
                        ju,
                        ju,
                        zc,
                        0,
                        ldzc,
                        b,
                        ib(istartm, kwtop),
                        ldb,
                        work,
                        h,
                    );
                }
                if ilz {
                    mul_r(
                        nn,
                        nn,
                        uz(n),
                        ju,
                        ju,
                        zc,
                        0,
                        ldzc,
                        z,
                        iz(1, kwtop),
                        ldz,
                        work,
                        uz(n),
                    );
                }
                (ns, nd, 0)
            }

            /// Driver. `info > 0` as documented; argument errors are the caller's job.
            pub(super) fn laqz0_impl(
                wants: SchurJob,
                wantq: Compz,
                wantz: Compz,
                n: i32,
                ilo: i32,
                ihi: i32,
                a: &mut [T],
                lda: usize,
                b: &mut [T],
                ldb: usize,
                alphar: &mut [T],
                alphai: &mut [T],
                beta: &mut [T],
                q: &mut [T],
                ldq: usize,
                z: &mut [T],
                ldz: usize,
                work: &mut [T],
                rec: i32,
            ) -> i32 {
                let ilschur = wants == SchurJob::Schur;
                let ilq = wantq != Compz::NoVectors;
                let ilz = wantz != Compz::NoVectors;
                if n <= 0 {
                    work[0] = 1.0;
                    return 0;
                }
                let name = format!("{}LAQZ0", $pfx);
                let jb = jbcmpz(wants, wantq, wantz);
                let lwork = work.len() as i32;
                let nmin = ilaenv(12, &name, &jb, n, ilo, ihi, lwork);
                let nwr0 = ilaenv(13, &name, &jb, n, ilo, ihi, lwork);
                let mut nwr = 2.max(nwr0);
                nwr = (ihi - ilo + 1).min((n - 1) / 3).min(nwr);
                let nibble = ilaenv(14, &name, &jb, n, ilo, ihi, lwork);
                let (nsr, nbr) = shifts(&name, &jb, n, ilo, ihi);
                if n < nmin || rec >= 2 {
                    return hgeqz_w(
                        wants, wantq, wantz, n, ilo, ihi, a, lda, b, ldb, alphar, alphai, beta, q,
                        ldq, z, ldz, work,
                    );
                }
                let mut nw = nwr.max(nmin);
                let itemp1 = laqz3_query(wants, n, ilo, ihi, nw, rec);
                let itemp2 = n * nbr;
                let lworkreq = (itemp1 + 2 * nw * nw).max(itemp2 + 2 * nbr * nbr);
                if lwork < lworkreq {
                    return -19;
                }
                let _ = lworkreq;
                let ia = |i: i32, j: i32| (i - 1) as usize + (j - 1) as usize * lda;
                let ib = |i: i32, j: i32| (i - 1) as usize + (j - 1) as usize * ldb;
                let nu = n as usize;
                if wantq == Compz::Identity {
                    laset('A', nu, nu, 0.0, 1.0, q, 0, ldq);
                }
                if wantz == Compz::Identity {
                    laset('A', nu, nu, 0.0, 1.0, z, 0, ldz);
                }
                let safmin = $lam(MachineParam::SafeMin);
                let ulp = $lam(MachineParam::Precision);
                let smlnum = safmin * ((n as T) / ulp);
                let hn = (ihi - ilo + 1) as usize;
                let bwin = block(b, ib(ilo, ilo), ldb, hn, hn);
                let mut wd = FortranArray::new(&[0.0 as T], &[1]);
                let bnorm = $lanhs(Norm::Frobenius, hn as i32, &bwin, hn.max(1) as i32, &mut wd);
                let btol = safmin.max(ulp * bnorm);
                let mut istart = ilo;
                let mut istop = ihi;
                let maxit = 3 * (ihi - ilo + 1);
                let mut ld = 0i32;
                let mut eshift = 0.0 as T;
                let mut info = 0;
                let (mut c1, mut s1, mut temp) = (0.0 as T, 0.0 as T, 0.0 as T);
                let mut iiter = 1;
                while iiter <= maxit {
                    if iiter >= maxit {
                        info = istop + 1;
                        break;
                    }
                    if istart + 1 >= istop {
                        break;
                    }
                    if a[ia(istop - 1, istop - 2)].abs()
                        <= smlnum.gmax(
                            ulp * (a[ia(istop - 1, istop - 1)].abs()
                                + a[ia(istop - 2, istop - 2)].abs()),
                        )
                    {
                        a[ia(istop - 1, istop - 2)] = 0.0;
                        istop -= 2;
                        ld = 0;
                        eshift = 0.0;
                    } else if a[ia(istop, istop - 1)].abs()
                        <= smlnum.gmax(
                            ulp * (a[ia(istop, istop)].abs() + a[ia(istop - 1, istop - 1)].abs()),
                        )
                    {
                        a[ia(istop, istop - 1)] = 0.0;
                        istop -= 1;
                        ld = 0;
                        eshift = 0.0;
                    }
                    if a[ia(istart + 2, istart + 1)].abs()
                        <= smlnum.gmax(
                            ulp * (a[ia(istart + 1, istart + 1)].abs()
                                + a[ia(istart + 2, istart + 2)].abs()),
                        )
                    {
                        a[ia(istart + 2, istart + 1)] = 0.0;
                        istart += 2;
                        ld = 0;
                        eshift = 0.0;
                    } else if a[ia(istart + 1, istart)].abs()
                        <= smlnum.gmax(
                            ulp * (a[ia(istart, istart)].abs()
                                + a[ia(istart + 1, istart + 1)].abs()),
                        )
                    {
                        a[ia(istart + 1, istart)] = 0.0;
                        istart += 1;
                        ld = 0;
                        eshift = 0.0;
                    }
                    if istart + 1 >= istop {
                        break;
                    }
                    let mut istart2 = istart;
                    let mut k = istop;
                    while k >= istart + 1 {
                        if a[ia(k, k - 1)].abs()
                            <= smlnum.gmax(ulp * (a[ia(k, k)].abs() + a[ia(k - 1, k - 1)].abs()))
                        {
                            a[ia(k, k - 1)] = 0.0;
                            istart2 = k;
                            break;
                        }
                        k -= 1;
                    }
                    let (istartm, istopm) = if ilschur { (1, n) } else { (istart2, istop) };
                    let mut k = istop;
                    while k >= istart2 {
                        if b[ib(k, k)].abs() < btol {
                            b[ib(k, k)] = 0.0 as T;
                            let mut k2 = k;
                            while k2 >= istart2 + 1 {
                                lartg(
                                    b[ib(k2 - 1, k2)],
                                    b[ib(k2 - 1, k2 - 1)],
                                    &mut c1,
                                    &mut s1,
                                    &mut temp,
                                );
                                b[ib(k2 - 1, k2)] = temp;
                                b[ib(k2 - 1, k2 - 1)] = 0.0;
                                rt(
                                    b,
                                    k2 - 2 - istartm + 1,
                                    ib(istartm, k2),
                                    1,
                                    ib(istartm, k2 - 1),
                                    1,
                                    c1,
                                    s1,
                                );
                                rt(
                                    a,
                                    (k2 + 1).min(istop) - istartm + 1,
                                    ia(istartm, k2),
                                    1,
                                    ia(istartm, k2 - 1),
                                    1,
                                    c1,
                                    s1,
                                );
                                if ilz {
                                    rt(
                                        z,
                                        n,
                                        (k2 - 1) as usize * ldz,
                                        1,
                                        (k2 - 2) as usize * ldz,
                                        1,
                                        c1,
                                        s1,
                                    );
                                }
                                if k2 < istop {
                                    lartg(
                                        a[ia(k2, k2 - 1)],
                                        a[ia(k2 + 1, k2 - 1)],
                                        &mut c1,
                                        &mut s1,
                                        &mut temp,
                                    );
                                    a[ia(k2, k2 - 1)] = temp;
                                    a[ia(k2 + 1, k2 - 1)] = 0.0;
                                    rt(
                                        a,
                                        istopm - k2 + 1,
                                        ia(k2, k2),
                                        lda,
                                        ia(k2 + 1, k2),
                                        lda,
                                        c1,
                                        s1,
                                    );
                                    rt(
                                        b,
                                        istopm - k2 + 1,
                                        ib(k2, k2),
                                        ldb,
                                        ib(k2 + 1, k2),
                                        ldb,
                                        c1,
                                        s1,
                                    );
                                    if ilq {
                                        rt(
                                            q,
                                            n,
                                            (k2 - 1) as usize * ldq,
                                            1,
                                            k2 as usize * ldq,
                                            1,
                                            c1,
                                            s1,
                                        );
                                    }
                                }
                                k2 -= 1;
                            }
                            if istart2 < istop {
                                lartg(
                                    a[ia(istart2, istart2)],
                                    a[ia(istart2 + 1, istart2)],
                                    &mut c1,
                                    &mut s1,
                                    &mut temp,
                                );
                                a[ia(istart2, istart2)] = temp;
                                a[ia(istart2 + 1, istart2)] = 0.0;
                                rt(
                                    a,
                                    istopm - (istart2 + 1) + 1,
                                    ia(istart2, istart2 + 1),
                                    lda,
                                    ia(istart2 + 1, istart2 + 1),
                                    lda,
                                    c1,
                                    s1,
                                );
                                rt(
                                    b,
                                    istopm - (istart2 + 1) + 1,
                                    ib(istart2, istart2 + 1),
                                    ldb,
                                    ib(istart2 + 1, istart2 + 1),
                                    ldb,
                                    c1,
                                    s1,
                                );
                                if ilq {
                                    rt(
                                        q,
                                        n,
                                        (istart2 - 1) as usize * ldq,
                                        1,
                                        istart2 as usize * ldq,
                                        1,
                                        c1,
                                        s1,
                                    );
                                }
                            }
                            istart2 += 1;
                        }
                        k -= 1;
                    }
                    if istart2 >= istop {
                        istop = istart2 - 1;
                        ld = 0;
                        eshift = 0.0;
                        iiter += 1;
                        continue;
                    }
                    nw = nwr;
                    let nshifts = nsr;
                    let nblock = nbr;
                    if istop - istart2 + 1 < nmin {
                        if istop - istart + 1 < nmin {
                            nw = istop - istart + 1;
                            istart2 = istart;
                        } else {
                            nw = istop - istart2 + 1;
                        }
                    }
                    let nwu = (nw * nw) as usize;
                    let (n_undeflated, n_deflated) = {
                        let (qcw, rest) = work.split_at_mut(nwu);
                        let (zcw, wk) = rest.split_at_mut(nwu);
                        let (ns, nd, _) = laqz3(
                            ilschur,
                            ilq,
                            ilz,
                            n,
                            istart2,
                            istop,
                            nw,
                            a,
                            lda,
                            b,
                            ldb,
                            q,
                            ldq,
                            z,
                            ldz,
                            alphar,
                            alphai,
                            beta,
                            qcw,
                            nw as usize,
                            zcw,
                            nw as usize,
                            wk,
                            rec,
                        );
                        (ns, nd)
                    };
                    if n_deflated > 0 {
                        istop -= n_deflated;
                        ld = 0;
                        eshift = 0.0;
                    }
                    if 100 * n_deflated > nibble * (n_deflated + n_undeflated)
                        || istop - istart2 + 1 < nmin
                    {
                        iiter += 1;
                        continue;
                    }
                    ld += 1;
                    let mut ns = nshifts.min(istop - istart2);
                    ns = ns.min(n_undeflated);
                    let shiftpos = istop - n_undeflated + 1;
                    let mut i = shiftpos;
                    while i <= shiftpos + n_undeflated - 3 {
                        let iu = (i - 1) as usize;
                        if alphai[iu] != -alphai[iu + 1] {
                            let swap = alphar[iu];
                            alphar[iu] = alphar[iu + 1];
                            alphar[iu + 1] = alphar[iu + 2];
                            alphar[iu + 2] = swap;
                            let swap = alphai[iu];
                            alphai[iu] = alphai[iu + 1];
                            alphai[iu + 1] = alphai[iu + 2];
                            alphai[iu + 2] = swap;
                            let swap = beta[iu];
                            beta[iu] = beta[iu + 1];
                            beta[iu + 1] = beta[iu + 2];
                            beta[iu + 2] = swap;
                        }
                        i += 2;
                    }
                    if ld % 6 == 0 {
                        if ((maxit as T) * safmin) * a[ia(istop, istop - 1)].abs()
                            < a[ia(istop - 1, istop - 1)].abs()
                        {
                            eshift = a[ia(istop, istop - 1)] / b[ib(istop - 1, istop - 1)];
                        } else {
                            eshift = eshift + 1.0 / (safmin * (maxit as T));
                        }
                        let sp = (shiftpos - 1) as usize;
                        alphar[sp] = 1.0;
                        alphar[sp + 1] = 0.0;
                        alphai[sp] = 0.0;
                        alphai[sp + 1] = 0.0;
                        beta[sp] = eshift;
                        beta[sp + 1] = eshift;
                        ns = 2;
                    }
                    let nbl2 = (nblock * nblock) as usize;
                    {
                        let (qcw, rest) = work.split_at_mut(nbl2);
                        let (zcw, wk) = rest.split_at_mut(nbl2);
                        let sp = (shiftpos - 1) as usize;
                        laqz4(
                            ilschur,
                            ilq,
                            ilz,
                            n,
                            istart2,
                            istop,
                            ns,
                            nblock,
                            &mut alphar[sp..],
                            &mut alphai[sp..],
                            &mut beta[sp..],
                            a,
                            lda,
                            b,
                            ldb,
                            q,
                            ldq,
                            z,
                            ldz,
                            qcw,
                            nblock as usize,
                            zcw,
                            nblock as usize,
                            wk,
                        );
                    }
                    iiter += 1;
                }
                let norm_info = hgeqz_w(
                    wants, wantq, wantz, n, ilo, ihi, a, lda, b, ldb, alphar, alphai, beta, q, ldq,
                    z, ldz, work,
                );
                let _ = info;
                norm_info
            }
        }

        /// Optimal workspace (`WORK(1)` of the reference's `LWORK = -1` query).
        #[must_use]
        pub fn $ws(wants: SchurJob, wantq: Compz, wantz: Compz, n: i32, ilo: i32, ihi: i32) -> i32 {
            $m::laqz0_query(wants, wantq, wantz, n, ilo, ihi, 0)
        }

        /// Computes the generalized Schur form with aggressive early deflation
        /// (see the module docs); returns `info`.
        ///
        /// # Errors
        ///
        /// Validates `wantq`/`wantz`' sizes, `n` (4), `ilo` (5), `ihi` (6),
        /// `lda` (8), `ldb` (10), `ldq` (15), `ldz` (17) and `work` (19).
        pub fn $laqz0(
            wants: SchurJob,
            wantq: Compz,
            wantz: Compz,
            n: i32,
            ilo: i32,
            ihi: i32,
            a: &mut FortranArray<$t>,
            lda: i32,
            b: &mut FortranArray<$t>,
            ldb: i32,
            alphar: &mut FortranArray<$t>,
            alphai: &mut FortranArray<$t>,
            beta: &mut FortranArray<$t>,
            q: &mut FortranArray<$t>,
            ldq: i32,
            z: &mut FortranArray<$t>,
            ldz: i32,
            work: &mut FortranArray<$t>,
            rec: i32,
        ) -> Result<i32> {
            let bad = |p, r| Err(LapackError::invalid_argument(p, r));
            let ilq = wantq != Compz::NoVectors;
            let ilz = wantz != Compz::NoVectors;
            if n < 0 {
                return bad(4, "N must be non-negative");
            } else if ilo < 1 {
                return bad(5, "ILO must be at least 1");
            } else if ihi > n || ihi < ilo - 1 {
                return bad(6, "IHI must be in ILO-1..=N");
            } else if lda < n {
                return bad(8, "LDA must be at least N");
            } else if ldb < n {
                return bad(10, "LDB must be at least N");
            } else if ldq < 1 || (ilq && ldq < n) {
                return bad(15, "LDQ is too small");
            } else if ldz < 1 || (ilz && ldz < n) {
                return bad(17, "LDZ is too small");
            }
            if n > 0 && work.get_data().is_empty() {
                return bad(19, "WORK must not be empty");
            }
            let info = $m::laqz0_impl(
                wants,
                wantq,
                wantz,
                n,
                ilo,
                ihi,
                a.get_data_mut(),
                lda as usize,
                b.get_data_mut(),
                ldb as usize,
                alphar.get_data_mut(),
                alphai.get_data_mut(),
                beta.get_data_mut(),
                q.get_data_mut(),
                ldq as usize,
                z.get_data_mut(),
                ldz as usize,
                work.get_data_mut(),
                rec,
            );
            if info == -19 {
                return bad(19, "WORK is too short");
            }
            Ok(info)
        }

        /// Computes the first column of the shift polynomial
        /// `(beta2*A - sr2*B) * (beta1*A - sr1*B)^-1 ...` for a conjugate pair
        /// of shifts, writing the 3-vector `v`.
        ///
        /// # Errors
        ///
        /// Validates `lda` (2), `ldb` (4), the array sizes and `v` (10).
        pub fn $laqz1(
            a: &FortranArray<$t>,
            lda: i32,
            b: &FortranArray<$t>,
            ldb: i32,
            sr1: $t,
            sr2: $t,
            si: $t,
            beta1: $t,
            beta2: $t,
            v: &mut FortranArray<$t>,
        ) -> Result<()> {
            let bad = |p, r| Err(LapackError::invalid_argument(p, r));
            if lda < 3 || a.get_data().len() < 2 * lda as usize {
                return bad(2, "A must be at least 3x2");
            } else if ldb < 3 || b.get_data().len() < 2 * ldb as usize {
                return bad(4, "B must be at least 3x2");
            } else if v.get_data().len() < 3 {
                return bad(10, "V must have 3 elements");
            }
            let mut out = [0.0 as $t; 3];
            $m::laqz1(
                a.get_data(),
                0,
                lda as usize,
                b.get_data(),
                0,
                ldb as usize,
                sr1,
                sr2,
                si,
                beta1,
                beta2,
                &mut out,
            );
            v.get_data_mut()[..3].copy_from_slice(&out);
            Ok(())
        }

        /// Chases a 3x3 shift bulge in a matrix pencil down a single position.
        ///
        /// # Errors
        ///
        /// Validates `k` (3), `ihi` (6), `lda` (8), `ldb` (10), `ldq` (14) and
        /// `ldz` (18).
        pub fn $laqz2(
            ilq: bool,
            ilz: bool,
            k: i32,
            istartm: i32,
            istopm: i32,
            ihi: i32,
            a: &mut FortranArray<$t>,
            lda: i32,
            b: &mut FortranArray<$t>,
            ldb: i32,
            nq: i32,
            qstart: i32,
            q: &mut FortranArray<$t>,
            ldq: i32,
            nz: i32,
            zstart: i32,
            z: &mut FortranArray<$t>,
            ldz: i32,
        ) -> Result<()> {
            let bad = |p, r| Err(LapackError::invalid_argument(p, r));
            if k < 1 || k + 2 > ihi {
                return bad(3, "K must satisfy 1 <= K and K+2 <= IHI");
            } else if lda < ihi || b.get_data().len() < ihi as usize {
                return bad(8, "LDA must be at least IHI");
            } else if ldb < ihi {
                return bad(10, "LDB must be at least IHI");
            } else if ilq && (ldq < nq || q.get_data().len() < (ldq * (qstart + 2)) as usize) {
                return bad(14, "LDQ is too small");
            } else if ilz && (ldz < nz || z.get_data().len() < (ldz * (zstart + 2)) as usize) {
                return bad(18, "LDZ is too small");
            }
            $m::laqz2(
                ilq,
                ilz,
                k,
                istartm,
                istopm,
                ihi,
                a.get_data_mut(),
                lda as usize,
                b.get_data_mut(),
                ldb as usize,
                nq,
                qstart,
                q.get_data_mut(),
                ldq.max(1) as usize,
                nz,
                zstart,
                z.get_data_mut(),
                ldz.max(1) as usize,
            );
            Ok(())
        }

        /// Optimal workspace of `laqz3` (`WORK(1)` of the `LWORK = -1` query).
        #[must_use]
        pub fn $laqz3_ws(n: i32, ilo: i32, ihi: i32, nw: i32, rec: i32) -> i32 {
            $m::laqz3_query(SchurJob::Schur, n, ilo, ihi, nw, rec)
        }

        /// Aggressive early deflation: returns `(ns, nd, info)`, the number
        /// of unconverged (shift) eigenvalues, the number of deflated ones and
        /// the status of the nested QZ iteration.
        ///
        /// # Errors
        ///
        /// Validates `lda` (9), `ldb` (11), `ldq` (13), `ldz` (15), `ldqc`
        /// (22), `ldzc` (24) and `work` (25).
        pub fn $laqz3(
            ilschur: bool,
            ilq: bool,
            ilz: bool,
            n: i32,
            ilo: i32,
            ihi: i32,
            nw: i32,
            a: &mut FortranArray<$t>,
            lda: i32,
            b: &mut FortranArray<$t>,
            ldb: i32,
            q: &mut FortranArray<$t>,
            ldq: i32,
            z: &mut FortranArray<$t>,
            ldz: i32,
            alphar: &mut FortranArray<$t>,
            alphai: &mut FortranArray<$t>,
            beta: &mut FortranArray<$t>,
            qc: &mut FortranArray<$t>,
            ldqc: i32,
            zc: &mut FortranArray<$t>,
            ldzc: i32,
            work: &mut FortranArray<$t>,
            rec: i32,
        ) -> Result<(i32, i32, i32)> {
            let bad = |p, r| Err(LapackError::invalid_argument(p, r));
            if n < 0 {
                return bad(4, "N must be non-negative");
            } else if lda < n.max(1) {
                return bad(9, "LDA must be at least N");
            } else if ldb < n.max(1) {
                return bad(11, "LDB must be at least N");
            } else if ldq < 1 || (ilq && ldq < n) {
                return bad(13, "LDQ is too small");
            } else if ldz < 1 || (ilz && ldz < n) {
                return bad(15, "LDZ is too small");
            } else if ldqc < nw.min(ihi - ilo + 1).max(1) {
                return bad(22, "LDQC must be at least the window size");
            } else if ldzc < nw.min(ihi - ilo + 1).max(1) {
                return bad(24, "LDZC must be at least the window size");
            }
            if (work.get_data().len() as i32) < $laqz3_ws(n, ilo, ihi, nw, rec) {
                return bad(25, "WORK is too short");
            }
            Ok($m::laqz3(
                ilschur,
                ilq,
                ilz,
                n,
                ilo,
                ihi,
                nw,
                a.get_data_mut(),
                lda as usize,
                b.get_data_mut(),
                ldb as usize,
                q.get_data_mut(),
                ldq as usize,
                z.get_data_mut(),
                ldz as usize,
                alphar.get_data_mut(),
                alphai.get_data_mut(),
                beta.get_data_mut(),
                qc.get_data_mut(),
                ldqc as usize,
                zc.get_data_mut(),
                ldzc as usize,
                work.get_data_mut(),
                rec,
            ))
        }

        /// Optimal workspace of `laqz4` (`WORK(1)` of the `LWORK = -1` query).
        #[must_use]
        pub fn $laqz4_ws(n: i32, nblock_desired: i32) -> i32 {
            n * nblock_desired
        }

        /// One multishift QZ sweep over the active block.
        ///
        /// # Errors
        ///
        /// Validates `nblock_desired` (8), `lda` (13), `ldb` (15), `ldq` (17),
        /// `ldz` (19), `ldqc` (21), `ldzc` (23) and `work` (24).
        pub fn $laqz4(
            ilschur: bool,
            ilq: bool,
            ilz: bool,
            n: i32,
            ilo: i32,
            ihi: i32,
            nshifts: i32,
            nblock_desired: i32,
            sr: &mut FortranArray<$t>,
            si: &mut FortranArray<$t>,
            ss: &mut FortranArray<$t>,
            a: &mut FortranArray<$t>,
            lda: i32,
            b: &mut FortranArray<$t>,
            ldb: i32,
            q: &mut FortranArray<$t>,
            ldq: i32,
            z: &mut FortranArray<$t>,
            ldz: i32,
            qc: &mut FortranArray<$t>,
            ldqc: i32,
            zc: &mut FortranArray<$t>,
            ldzc: i32,
            work: &mut FortranArray<$t>,
        ) -> Result<()> {
            let bad = |p, r| Err(LapackError::invalid_argument(p, r));
            if nblock_desired < nshifts + 1 {
                return bad(8, "NBLOCK_DESIRED must be at least NSHIFTS+1");
            } else if (work.get_data().len() as i32) < $laqz4_ws(n, nblock_desired) {
                return bad(24, "WORK is too short");
            } else if lda < n.max(1) {
                return bad(13, "LDA must be at least N");
            } else if ldb < n.max(1) {
                return bad(15, "LDB must be at least N");
            } else if ldq < 1 || (ilq && ldq < n) {
                return bad(17, "LDQ is too small");
            } else if ldz < 1 || (ilz && ldz < n) {
                return bad(19, "LDZ is too small");
            } else if ldqc < nblock_desired.max(1) {
                return bad(21, "LDQC must be at least NBLOCK_DESIRED");
            } else if ldzc < nblock_desired.max(1) {
                return bad(23, "LDZC must be at least NBLOCK_DESIRED");
            }
            $m::laqz4(
                ilschur,
                ilq,
                ilz,
                n,
                ilo,
                ihi,
                nshifts,
                nblock_desired,
                sr.get_data_mut(),
                si.get_data_mut(),
                ss.get_data_mut(),
                a.get_data_mut(),
                lda as usize,
                b.get_data_mut(),
                ldb as usize,
                q.get_data_mut(),
                ldq as usize,
                z.get_data_mut(),
                ldz as usize,
                qc.get_data_mut(),
                ldqc as usize,
                zc.get_data_mut(),
                ldzc as usize,
                work.get_data_mut(),
            );
            Ok(())
        }
    };
}

laqz_real!(
    real_s,
    f32,
    "S",
    shgeqz,
    stgexc,
    slag2,
    slanhs,
    slamch,
    slaqz0,
    slaqz0_work_size,
    slaqz1,
    slaqz2,
    slaqz3,
    slaqz3_work_size,
    slaqz4,
    slaqz4_work_size
);
laqz_real!(
    real_d,
    f64,
    "D",
    dhgeqz,
    dtgexc,
    dlag2,
    dlanhs,
    dlamch,
    dlaqz0,
    dlaqz0_work_size,
    dlaqz1,
    dlaqz2,
    dlaqz3,
    dlaqz3_work_size,
    dlaqz4,
    dlaqz4_work_size
);
