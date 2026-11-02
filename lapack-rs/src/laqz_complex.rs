//! Complex aggressive-early-deflation QZ iteration (`claqz0`, `zlaqz0`).
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! The complex counterpart of [`crate::laqz`]: it computes the generalized
//! Schur form of a Hessenberg / triangular pair with a single-shift
//! multishift sweep and aggressive early deflation, falling back to
//! [`crate::hgeqz`] below the crossover size and at recursion depth two.
//! The reference splits the work over `zlaqz1` (one bulge-chase step),
//! `zlaqz2` (deflation window) and `zlaqz3` (sweep).
//!
//! # Arguments
//! - `wants`, `wantq`, `wantz`: As for `hgeqz`.
//! - `n`, `ilo`, `ihi`, `a`, `lda`, `b`, `ldb`: The pair.
//! - `alpha`, `beta`: The eigenvalues.
//! - `q`, `ldq`, `z`, `ldz`: The accumulated transformations.
//! - `work`: Workspace; its length is `LWORK`. `?laqz0_work_size` gives the
//!   size the reference's workspace query returns.
//! - `rec`: The recursion depth (callers pass `0`).
//!
//! # Returns
//! `info`: `0` on success, otherwise as for `hgeqz`.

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
    clippy::branches_sharing_code,
    clippy::useless_let_if_seq,
    clippy::needless_late_init,
    clippy::missing_const_for_fn,
    clippy::single_match_else
)]

use crate::helpers::GfMaxMin;
use fortran_array::prelude::*;
use num_core::complex::Complex;

use crate::blas::rot::rot;
use crate::error::{LapackError, Result};
use crate::gghd3::rotate;
use crate::helpers::blocks::block;
use crate::helpers::jsv::laset;
use crate::hgeqz::{chgeqz, zhgeqz};
use crate::ilaenv::ilaenv;
use crate::lamch::{MachineParam, dlamch, slamch};
use crate::lanhs::{clanhs, zlanhs};
use crate::larfb_gett::gemm_w;
use crate::lartg::{clartg, zlartg};
use crate::options::{Compz, Norm, SchurJob, Trans};
use crate::orm22::lacpy_w;
use crate::tgexc::{ctgexc, ztgexc};

macro_rules! laqz_cplx {
    ($m:ident, $r:ty, $pfx:expr, $hgeqz:ident, $tgexc:ident, $lanhs:ident, $lartg:ident, $lam:ident,
     $laqz0:ident, $ws:ident, $laqz1:ident, $laqz2:ident, $laqz2_ws:ident, $laqz3:ident,
     $laqz3_ws:ident) => {
        mod $m {
            use super::*;

            type R = $r;
            type T = Complex<$r>;

            const CZERO: T = Complex { re: 0.0, im: 0.0 };
            const CONE: T = Complex { re: 1.0, im: 0.0 };

            fn rt(d: &mut [T], len: i32, x: usize, incx: usize, y: usize, incy: usize, c: R, s: T) {
                rotate::<T, R>(d, rot::<T>, len, x, incx, y, incy, c, s);
            }

            /// `ZLAQZ1`: one bulge-chase step.
            pub(super) fn laqz1(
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
                let mut c: R = 0.0;
                let (mut s, mut temp) = (CZERO, CZERO);
                if k + 1 == ihi {
                    $lartg(
                        b[ib(ihi, ihi)],
                        b[ib(ihi, ihi - 1)],
                        &mut c,
                        &mut s,
                        &mut temp,
                    );
                    b[ib(ihi, ihi)] = temp;
                    b[ib(ihi, ihi - 1)] = CZERO;
                    rt(
                        b,
                        ihi - istartm,
                        ib(istartm, ihi),
                        1,
                        ib(istartm, ihi - 1),
                        1,
                        c,
                        s,
                    );
                    rt(
                        a,
                        ihi - istartm + 1,
                        ia(istartm, ihi),
                        1,
                        ia(istartm, ihi - 1),
                        1,
                        c,
                        s,
                    );
                    if ilz {
                        rt(
                            z,
                            nz,
                            iz(1, ihi - zstart + 1),
                            1,
                            iz(1, ihi - 1 - zstart + 1),
                            1,
                            c,
                            s,
                        );
                    }
                } else {
                    $lartg(
                        b[ib(k + 1, k + 1)],
                        b[ib(k + 1, k)],
                        &mut c,
                        &mut s,
                        &mut temp,
                    );
                    b[ib(k + 1, k + 1)] = temp;
                    b[ib(k + 1, k)] = CZERO;
                    rt(
                        a,
                        k + 2 - istartm + 1,
                        ia(istartm, k + 1),
                        1,
                        ia(istartm, k),
                        1,
                        c,
                        s,
                    );
                    rt(
                        b,
                        k - istartm + 1,
                        ib(istartm, k + 1),
                        1,
                        ib(istartm, k),
                        1,
                        c,
                        s,
                    );
                    if ilz {
                        rt(
                            z,
                            nz,
                            iz(1, k + 1 - zstart + 1),
                            1,
                            iz(1, k - zstart + 1),
                            1,
                            c,
                            s,
                        );
                    }
                    $lartg(a[ia(k + 1, k)], a[ia(k + 2, k)], &mut c, &mut s, &mut temp);
                    a[ia(k + 1, k)] = temp;
                    a[ia(k + 2, k)] = CZERO;
                    rt(
                        a,
                        istopm - k,
                        ia(k + 1, k + 1),
                        lda,
                        ia(k + 2, k + 1),
                        lda,
                        c,
                        s,
                    );
                    rt(
                        b,
                        istopm - k,
                        ib(k + 1, k + 1),
                        ldb,
                        ib(k + 2, k + 1),
                        ldb,
                        c,
                        s,
                    );
                    if ilq {
                        rt(
                            q,
                            nq,
                            iq(1, k + 1 - qstart + 1),
                            1,
                            iq(1, k + 2 - qstart + 1),
                            1,
                            c,
                            s.conjugate(),
                        );
                    }
                }
            }

            /// `Y := op(X) * Y` through the compact `work` window.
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
                    ta, tb, m, n, k, CONE, x, xo, ldx, y, yo, ldy, CZERO, work, 0, ldw,
                );
                lacpy_w(m, n, work, 0, ldw, y, yo, ldy);
            }

            /// `Y := Y * X` through the compact `work` window.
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
                    ta, tb, m, n, k, CONE, y, yo, ldy, x, xo, ldx, CZERO, work, 0, ldw,
                );
                lacpy_w(m, n, work, 0, ldw, y, yo, ldy);
            }

            /// `ZLAQZ3`: one multishift sweep (`alpha`/`beta` are scaled in place).
            pub(super) fn laqz3(
                ilschur: bool,
                ilq: bool,
                ilz: bool,
                n: i32,
                ilo: i32,
                ihi: i32,
                nshifts: i32,
                nblock_desired: i32,
                alpha: &mut [T],
                beta: &mut [T],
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
                let safmin = $lam(MachineParam::SafeMin);
                let safmax = 1.0 / safmin;
                if ilo >= ihi {
                    return;
                }
                let ia = |i: i32, j: i32| (i - 1) as usize + (j - 1) as usize * lda;
                let ib = |i: i32, j: i32| (i - 1) as usize + (j - 1) as usize * ldb;
                let iq = |i: i32, j: i32| (i - 1) as usize + (j - 1) as usize * ldq;
                let iz = |i: i32, j: i32| (i - 1) as usize + (j - 1) as usize * ldz;
                let iqc = |i: i32, j: i32| (i - 1) as usize + (j - 1) as usize * ldqc;
                let (istartm, istopm) = if ilschur { (1, n) } else { (ilo, ihi) };
                let ns = nshifts;
                let npos = 1.max(nblock_desired - ns);
                let nsu = ns as usize;
                let nn = Trans::NoTranspose;
                let ch = Trans::ConjugateTranspose;
                let u = |x: i32| x as usize;
                laset('A', nsu + 1, nsu + 1, CZERO, CONE, qc, 0, ldqc);
                laset('A', nsu, nsu, CZERO, CONE, zc, 0, ldzc);
                for i in 1..=ns {
                    let iu = (i - 1) as usize;
                    let scale = alpha[iu].modulus().sqrt() * beta[iu].modulus().sqrt();
                    if scale >= safmin && scale <= safmax {
                        alpha[iu] = alpha[iu] / scale;
                        beta[iu] = beta[iu] / scale;
                    }
                    let mut temp2 = beta[iu] * a[ia(ilo, ilo)] - alpha[iu] * b[ib(ilo, ilo)];
                    let mut temp3 = beta[iu] * a[ia(ilo + 1, ilo)];
                    if temp2.modulus() > safmax || temp3.modulus() > safmax {
                        temp2 = CONE;
                        temp3 = CZERO;
                    }
                    let mut c: R = 0.0;
                    let (mut s, mut temp) = (CZERO, CZERO);
                    $lartg(temp2, temp3, &mut c, &mut s, &mut temp);
                    rt(a, ns, ia(ilo, ilo), lda, ia(ilo + 1, ilo), lda, c, s);
                    rt(b, ns, ib(ilo, ilo), ldb, ib(ilo + 1, ilo), ldb, c, s);
                    rt(qc, ns + 1, iqc(1, 1), 1, iqc(1, 2), 1, c, s.conjugate());
                    for j in 1..=(ns - i) {
                        laqz1(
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
                    }
                }
                let mut sheight = ns + 1;
                let mut swidth = istopm - (ilo + ns) + 1;
                if swidth > 0 {
                    mul_l(
                        ch,
                        nn,
                        u(sheight),
                        u(swidth),
                        u(sheight),
                        qc,
                        0,
                        ldqc,
                        a,
                        ia(ilo, ilo + ns),
                        lda,
                        work,
                        u(sheight),
                    );
                    mul_l(
                        ch,
                        nn,
                        u(sheight),
                        u(swidth),
                        u(sheight),
                        qc,
                        0,
                        ldqc,
                        b,
                        ib(ilo, ilo + ns),
                        ldb,
                        work,
                        u(sheight),
                    );
                }
                if ilq {
                    mul_r(
                        nn,
                        nn,
                        u(n),
                        u(sheight),
                        u(sheight),
                        qc,
                        0,
                        ldqc,
                        q,
                        iq(1, ilo),
                        ldq,
                        work,
                        u(n),
                    );
                }
                sheight = ilo - 1 - istartm + 1;
                swidth = ns;
                if sheight > 0 {
                    mul_r(
                        nn,
                        nn,
                        u(sheight),
                        u(swidth),
                        u(swidth),
                        zc,
                        0,
                        ldzc,
                        a,
                        ia(istartm, ilo),
                        lda,
                        work,
                        u(sheight),
                    );
                    mul_r(
                        nn,
                        nn,
                        u(sheight),
                        u(swidth),
                        u(swidth),
                        zc,
                        0,
                        ldzc,
                        b,
                        ib(istartm, ilo),
                        ldb,
                        work,
                        u(sheight),
                    );
                }
                if ilz {
                    mul_r(
                        nn,
                        nn,
                        u(n),
                        u(swidth),
                        u(swidth),
                        zc,
                        0,
                        ldzc,
                        z,
                        iz(1, ilo),
                        ldz,
                        work,
                        u(n),
                    );
                }
                let mut k = ilo;
                while k < ihi - ns {
                    let np = (ihi - ns - k).min(npos);
                    let nblock = ns + np;
                    let istartb = k + 1;
                    let istopb = k + nblock - 1;
                    laset('A', u(ns + np), u(ns + np), CZERO, CONE, qc, 0, ldqc);
                    laset('A', u(ns + np), u(ns + np), CZERO, CONE, zc, 0, ldzc);
                    let mut i = ns - 1;
                    while i >= 0 {
                        for j in 0..=np - 1 {
                            laqz1(
                                true,
                                true,
                                k + i + j,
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
                        i -= 1;
                    }
                    sheight = ns + np;
                    swidth = istopm - (k + ns + np) + 1;
                    if swidth > 0 {
                        mul_l(
                            ch,
                            nn,
                            u(sheight),
                            u(swidth),
                            u(sheight),
                            qc,
                            0,
                            ldqc,
                            a,
                            ia(k + 1, k + ns + np),
                            lda,
                            work,
                            u(sheight),
                        );
                        mul_l(
                            ch,
                            nn,
                            u(sheight),
                            u(swidth),
                            u(sheight),
                            qc,
                            0,
                            ldqc,
                            b,
                            ib(k + 1, k + ns + np),
                            ldb,
                            work,
                            u(sheight),
                        );
                    }
                    if ilq {
                        mul_r(
                            nn,
                            nn,
                            u(n),
                            u(nblock),
                            u(nblock),
                            qc,
                            0,
                            ldqc,
                            q,
                            iq(1, k + 1),
                            ldq,
                            work,
                            u(n),
                        );
                    }
                    sheight = k - istartm + 1;
                    swidth = nblock;
                    if sheight > 0 {
                        mul_r(
                            nn,
                            nn,
                            u(sheight),
                            u(swidth),
                            u(swidth),
                            zc,
                            0,
                            ldzc,
                            a,
                            ia(istartm, k),
                            lda,
                            work,
                            u(sheight),
                        );
                        mul_r(
                            nn,
                            nn,
                            u(sheight),
                            u(swidth),
                            u(swidth),
                            zc,
                            0,
                            ldzc,
                            b,
                            ib(istartm, k),
                            ldb,
                            work,
                            u(sheight),
                        );
                    }
                    if ilz {
                        mul_r(
                            nn,
                            nn,
                            u(n),
                            u(nblock),
                            u(nblock),
                            zc,
                            0,
                            ldzc,
                            z,
                            iz(1, k),
                            ldz,
                            work,
                            u(n),
                        );
                    }
                    k += np;
                }
                laset('A', nsu, nsu, CZERO, CONE, qc, 0, ldqc);
                laset('A', nsu + 1, nsu + 1, CZERO, CONE, zc, 0, ldzc);
                let istartb = ihi - ns + 1;
                let istopb = ihi;
                for i in 1..=ns {
                    for ishift in (ihi - i)..=(ihi - 1) {
                        laqz1(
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
                }
                sheight = ns;
                swidth = istopm - (ihi + 1) + 1;
                if swidth > 0 {
                    mul_l(
                        ch,
                        nn,
                        u(sheight),
                        u(swidth),
                        u(sheight),
                        qc,
                        0,
                        ldqc,
                        a,
                        ia(ihi - ns + 1, ihi + 1),
                        lda,
                        work,
                        u(sheight),
                    );
                    mul_l(
                        ch,
                        nn,
                        u(sheight),
                        u(swidth),
                        u(sheight),
                        qc,
                        0,
                        ldqc,
                        b,
                        ib(ihi - ns + 1, ihi + 1),
                        ldb,
                        work,
                        u(sheight),
                    );
                }
                if ilq {
                    mul_r(
                        nn,
                        nn,
                        u(n),
                        nsu,
                        nsu,
                        qc,
                        0,
                        ldqc,
                        q,
                        iq(1, ihi - ns + 1),
                        ldq,
                        work,
                        u(n),
                    );
                }
                sheight = ihi - ns - istartm + 1;
                swidth = ns + 1;
                if sheight > 0 {
                    mul_r(
                        nn,
                        nn,
                        u(sheight),
                        u(swidth),
                        u(swidth),
                        zc,
                        0,
                        ldzc,
                        a,
                        ia(istartm, ihi - ns),
                        lda,
                        work,
                        u(sheight),
                    );
                    mul_r(
                        nn,
                        nn,
                        u(sheight),
                        u(swidth),
                        u(swidth),
                        zc,
                        0,
                        ldzc,
                        b,
                        ib(istartm, ihi - ns),
                        ldb,
                        work,
                        u(sheight),
                    );
                }
                if ilz {
                    mul_r(
                        nn,
                        nn,
                        u(n),
                        nsu + 1,
                        nsu + 1,
                        zc,
                        0,
                        ldzc,
                        z,
                        iz(1, ihi - ns),
                        ldz,
                        work,
                        u(n),
                    );
                }
            }

            /// `hgeqz` on slices (copies in and out of compact arrays).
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
                alpha: &mut [T],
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
                    FortranArray::new(&[CZERO], &[1, 1])
                };
                let mut zf = if cz != Compz::NoVectors {
                    block(z, 0, ldz, nu, nu)
                } else {
                    FortranArray::new(&[CZERO], &[1, 1])
                };
                let mut alf = FortranArray::new(&alpha[..nu.max(1)], &[nu.max(1)]);
                let mut bef = FortranArray::new(&beta[..nu.max(1)], &[nu.max(1)]);
                let wl = nu.max(1).min(work.len().max(1));
                let mut wf = FortranArray::new(&work[..wl], &[wl]);
                let mut rw = FortranArray::new(&vec![0.0 as R; nu.max(1)], &[nu.max(1)]);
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
                    &mut alf,
                    &mut bef,
                    &mut qf,
                    ldq1 as i32,
                    &mut zf,
                    ldz1 as i32,
                    &mut wf,
                    &mut rw,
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
                alpha[..nu].copy_from_slice(&alf.get_data()[..nu]);
                beta[..nu].copy_from_slice(&bef.get_data()[..nu]);
                work[..wl].copy_from_slice(&wf.get_data()[..wl]);
                info
            }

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
                let mut l = ilst;
                let jj = ju.max(1) as i32;
                $tgexc(
                    true, true, jw, &mut af, jj, &mut bf, jj, &mut qf, jj, &mut zf, jj, ifst,
                    &mut l,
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
                let itemp: R = (nsr as R)
                    / (1.0 as R + (2 * nsr) as R / ((rcost as R) / 100.0 * (n as R))).sqrt();
                let mut itemp1 = itemp as i32;
                itemp1 = ((itemp1 - 1) / 4) * 4 + 4;
                (nsr, nsr + itemp1)
            }

            /// Workspace the reference's `LWORK = -1` query of `ZLAQZ0` returns.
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
                let (_, nbr) = shifts(&name, &jb, n, ilo, ihi);
                let nw = nwr.max(nmin);
                let itemp1 = laqz2_query(wants, n, ilo, ihi, nw, rec);
                let itemp2 = n * nbr;
                (itemp1 + 2 * nw * nw).max(itemp2 + 2 * nbr * nbr)
            }

            pub(super) fn laqz2_query(
                wants: SchurJob,
                n: i32,
                ilo: i32,
                ihi: i32,
                nw: i32,
                rec: i32,
            ) -> i32 {
                let jw = nw.min(ihi - ilo + 1);
                let mut req = laqz0_query(wants, Compz::Update, Compz::Update, jw, 1, jw, rec + 1)
                    + 2 * jw * jw;
                req = req.max(n * nw).max(2 * nw * nw + n);
                req
            }

            /// `ZLAQZ2`: aggressive early deflation; returns `(ns, nd)`.
            pub(super) fn laqz2(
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
                alpha: &mut [T],
                beta: &mut [T],
                qc: &mut [T],
                ldqc: usize,
                zc: &mut [T],
                ldzc: usize,
                work: &mut [T],
                rec: i32,
            ) -> (i32, i32) {
                let jw = nw.min(ihi - ilo + 1);
                let kwtop = ihi - jw + 1;
                let ia = |i: i32, j: i32| (i - 1) as usize + (j - 1) as usize * lda;
                let ib = |i: i32, j: i32| (i - 1) as usize + (j - 1) as usize * ldb;
                let iq = |i: i32, j: i32| (i - 1) as usize + (j - 1) as usize * ldq;
                let iz = |i: i32, j: i32| (i - 1) as usize + (j - 1) as usize * ldz;
                let iqc = |i: i32, j: i32| (i - 1) as usize + (j - 1) as usize * ldqc;
                let ju = jw as usize;
                let s = if kwtop == ilo {
                    CZERO
                } else {
                    a[ia(kwtop, kwtop - 1)]
                };
                let safmin = $lam(MachineParam::SafeMin);
                let ulp = $lam(MachineParam::Precision);
                let smlnum = safmin * ((n as R) / ulp);
                if ihi == kwtop {
                    alpha[(kwtop - 1) as usize] = a[ia(kwtop, kwtop)];
                    beta[(kwtop - 1) as usize] = b[ib(kwtop, kwtop)];
                    if s.modulus() <= smlnum.gmax(ulp * a[ia(kwtop, kwtop)].modulus()) {
                        if kwtop > ilo {
                            a[ia(kwtop, kwtop - 1)] = CZERO;
                        }
                    }
                }
                lacpy_w(ju, ju, a, ia(kwtop, kwtop), lda, work, 0, ju);
                lacpy_w(ju, ju, b, ib(kwtop, kwtop), ldb, work, ju * ju, ju);
                laset('A', ju, ju, CZERO, CONE, qc, 0, ldqc);
                laset('A', ju, ju, CZERO, CONE, zc, 0, ldzc);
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
                        alpha,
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
                    return (jw - qz_small_info, 0);
                }
                let kwbot;
                if kwtop == ilo || s == CZERO {
                    kwbot = kwtop - 1;
                } else {
                    let mut kb = ihi;
                    let mut k = 1;
                    let mut k2 = 1;
                    while k <= jw {
                        let mut tempr = a[ia(kb, kb)].modulus();
                        if tempr == 0.0 {
                            tempr = s.modulus();
                        }
                        if (s * qc[iqc(1, kb - kwtop + 1)]).modulus() <= (ulp * tempr).max(smlnum) {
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
                    kwbot = kb;
                }
                let nd = ihi - kwbot;
                let ns = jw - nd;
                for k in kwtop..=ihi {
                    alpha[(k - 1) as usize] = a[ia(k, k)];
                    beta[(k - 1) as usize] = b[ib(k, k)];
                }
                if kwtop != ilo && s != CZERO {
                    let a_kt = a[ia(kwtop, kwtop - 1)];
                    for (idx, kk) in (kwtop..=kwbot).enumerate() {
                        a[ia(kk, kwtop - 1)] = a_kt * qc[iqc(1, 1 + idx as i32)].conjugate();
                    }
                    let mut c1: R = 0.0;
                    let (mut s1, mut temp) = (CZERO, CZERO);
                    let mut k = kwbot - 1;
                    while k >= kwtop {
                        $lartg(
                            a[ia(k, kwtop - 1)],
                            a[ia(k + 1, kwtop - 1)],
                            &mut c1,
                            &mut s1,
                            &mut temp,
                        );
                        a[ia(k, kwtop - 1)] = temp;
                        a[ia(k + 1, kwtop - 1)] = CZERO;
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
                            s1.conjugate(),
                        );
                        k -= 1;
                    }
                    let mut k = kwbot - 1;
                    while k >= kwtop {
                        for k2 in k..=(kwbot - 1) {
                            laqz1(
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
                        k -= 1;
                    }
                }
                let (istartm, istopm) = if ilschur { (1, n) } else { (ilo, ihi) };
                let nn = Trans::NoTranspose;
                let ch = Trans::ConjugateTranspose;
                let uz = |x: i32| x as usize;
                if istopm - ihi > 0 {
                    mul_l(
                        ch,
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
                        ch,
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
                (ns, nd)
            }

            /// Driver.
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
                alpha: &mut [T],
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
                    work[0] = CONE;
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
                        wants, wantq, wantz, n, ilo, ihi, a, lda, b, ldb, alpha, beta, q, ldq, z,
                        ldz, work,
                    );
                }
                let nw0 = nwr.max(nmin);
                let itemp1 = laqz2_query(wants, n, ilo, ihi, nw0, rec);
                let itemp2 = n * nbr;
                let lworkreq = (itemp1 + 2 * nw0 * nw0).max(itemp2 + 2 * nbr * nbr);
                if lwork < lworkreq {
                    return -18;
                }
                let ia = |i: i32, j: i32| (i - 1) as usize + (j - 1) as usize * lda;
                let ib = |i: i32, j: i32| (i - 1) as usize + (j - 1) as usize * ldb;
                let nu = n as usize;
                if wantq == Compz::Identity {
                    laset('A', nu, nu, CZERO, CONE, q, 0, ldq);
                }
                if wantz == Compz::Identity {
                    laset('A', nu, nu, CZERO, CONE, z, 0, ldz);
                }
                let safmin = $lam(MachineParam::SafeMin);
                let ulp = $lam(MachineParam::Precision);
                let smlnum = safmin * ((n as R) / ulp);
                let hn = (ihi - ilo + 1) as usize;
                let bwin = block(b, ib(ilo, ilo), ldb, hn, hn);
                let mut wd = FortranArray::new(&[0.0 as R], &[1]);
                let bnorm = $lanhs(Norm::Frobenius, hn as i32, &bwin, hn.max(1) as i32, &mut wd);
                let btol = safmin.max(ulp * bnorm);
                let mut istart = ilo;
                let mut istop = ihi;
                let maxit = 30 * (ihi - ilo + 1);
                let mut ld = 0i32;
                let mut eshift = CZERO;
                let mut c1: R = 0.0;
                let (mut s1, mut temp) = (CZERO, CZERO);
                let mut iiter = 1;
                while iiter <= maxit {
                    if iiter >= maxit {
                        break;
                    }
                    if istart + 1 >= istop {
                        break;
                    }
                    if a[ia(istop, istop - 1)].modulus()
                        <= smlnum.gmax(
                            ulp * (a[ia(istop, istop)].modulus()
                                + a[ia(istop - 1, istop - 1)].modulus()),
                        )
                    {
                        a[ia(istop, istop - 1)] = CZERO;
                        istop -= 1;
                        ld = 0;
                        eshift = CZERO;
                    }
                    if a[ia(istart + 1, istart)].modulus()
                        <= smlnum.gmax(
                            ulp * (a[ia(istart, istart)].modulus()
                                + a[ia(istart + 1, istart + 1)].modulus()),
                        )
                    {
                        a[ia(istart + 1, istart)] = CZERO;
                        istart += 1;
                        ld = 0;
                        eshift = CZERO;
                    }
                    if istart + 1 >= istop {
                        break;
                    }
                    let mut istart2 = istart;
                    let mut k = istop;
                    while k >= istart + 1 {
                        if a[ia(k, k - 1)].modulus()
                            <= smlnum
                                .max(ulp * (a[ia(k, k)].modulus() + a[ia(k - 1, k - 1)].modulus()))
                        {
                            a[ia(k, k - 1)] = CZERO;
                            istart2 = k;
                            break;
                        }
                        k -= 1;
                    }
                    let (istartm, istopm) = if ilschur { (1, n) } else { (istart2, istop) };
                    let mut k = istop;
                    while k >= istart2 {
                        if b[ib(k, k)].modulus() < btol {
                            b[ib(k, k)] = Complex::new(
                                <$r as num_core::Zero>::zero(),
                                <$r as num_core::Zero>::zero(),
                            );
                            let mut k2 = k;
                            while k2 >= istart2 + 1 {
                                $lartg(
                                    b[ib(k2 - 1, k2)],
                                    b[ib(k2 - 1, k2 - 1)],
                                    &mut c1,
                                    &mut s1,
                                    &mut temp,
                                );
                                b[ib(k2 - 1, k2)] = temp;
                                b[ib(k2 - 1, k2 - 1)] = CZERO;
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
                                    $lartg(
                                        a[ia(k2, k2 - 1)],
                                        a[ia(k2 + 1, k2 - 1)],
                                        &mut c1,
                                        &mut s1,
                                        &mut temp,
                                    );
                                    a[ia(k2, k2 - 1)] = temp;
                                    a[ia(k2 + 1, k2 - 1)] = CZERO;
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
                                            s1.conjugate(),
                                        );
                                    }
                                }
                                k2 -= 1;
                            }
                            if istart2 < istop {
                                $lartg(
                                    a[ia(istart2, istart2)],
                                    a[ia(istart2 + 1, istart2)],
                                    &mut c1,
                                    &mut s1,
                                    &mut temp,
                                );
                                a[ia(istart2, istart2)] = temp;
                                a[ia(istart2 + 1, istart2)] = CZERO;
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
                                        s1.conjugate(),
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
                        eshift = CZERO;
                        iiter += 1;
                        continue;
                    }
                    let mut nw = nwr;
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
                        laqz2(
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
                            alpha,
                            beta,
                            qcw,
                            nw as usize,
                            zcw,
                            nw as usize,
                            wk,
                            rec,
                        )
                    };
                    if n_deflated > 0 {
                        istop -= n_deflated;
                        ld = 0;
                        eshift = CZERO;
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
                    if ld % 6 == 0 {
                        if ((maxit as R) * safmin) * a[ia(istop, istop - 1)].modulus()
                            < a[ia(istop - 1, istop - 1)].modulus()
                        {
                            eshift =
                                a[ia(istop, istop - 1)].fortran_div(b[ib(istop - 1, istop - 1)]);
                        } else {
                            eshift = eshift + CONE / (safmin * (maxit as R));
                        }
                        alpha[(shiftpos - 1) as usize] = CONE;
                        beta[(shiftpos - 1) as usize] = eshift;
                        ns = 1;
                    }
                    let nbl2 = (nblock * nblock) as usize;
                    {
                        let (qcw, rest) = work.split_at_mut(nbl2);
                        let (zcw, wk) = rest.split_at_mut(nbl2);
                        let sp = (shiftpos - 1) as usize;
                        laqz3(
                            ilschur,
                            ilq,
                            ilz,
                            n,
                            istart2,
                            istop,
                            ns,
                            nblock,
                            &mut alpha[sp..],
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
                hgeqz_w(
                    wants, wantq, wantz, n, ilo, ihi, a, lda, b, ldb, alpha, beta, q, ldq, z, ldz,
                    work,
                )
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
        /// Validates `n` (4), `ilo` (5), `ihi` (6), `lda` (8), `ldb` (10),
        /// `ldq` (14), `ldz` (16) and `work` (18).
        pub fn $laqz0(
            wants: SchurJob,
            wantq: Compz,
            wantz: Compz,
            n: i32,
            ilo: i32,
            ihi: i32,
            a: &mut FortranArray<Complex<$r>>,
            lda: i32,
            b: &mut FortranArray<Complex<$r>>,
            ldb: i32,
            alpha: &mut FortranArray<Complex<$r>>,
            beta: &mut FortranArray<Complex<$r>>,
            q: &mut FortranArray<Complex<$r>>,
            ldq: i32,
            z: &mut FortranArray<Complex<$r>>,
            ldz: i32,
            work: &mut FortranArray<Complex<$r>>,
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
                return bad(14, "LDQ is too small");
            } else if ldz < 1 || (ilz && ldz < n) {
                return bad(16, "LDZ is too small");
            }
            if n > 0 && work.get_data().is_empty() {
                return bad(18, "WORK must not be empty");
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
                alpha.get_data_mut(),
                beta.get_data_mut(),
                q.get_data_mut(),
                ldq as usize,
                z.get_data_mut(),
                ldz as usize,
                work.get_data_mut(),
                rec,
            );
            if info == -18 {
                return bad(18, "WORK is too short");
            }
            Ok(info)
        }

        /// Chases a 1x1 shift bulge in a matrix pencil down a single position.
        ///
        /// # Errors
        ///
        /// Validates `k` (3), `lda` (8), `ldb` (10), `ldq` (14) and `ldz` (18).
        pub fn $laqz1(
            ilq: bool,
            ilz: bool,
            k: i32,
            istartm: i32,
            istopm: i32,
            ihi: i32,
            a: &mut FortranArray<Complex<$r>>,
            lda: i32,
            b: &mut FortranArray<Complex<$r>>,
            ldb: i32,
            nq: i32,
            qstart: i32,
            q: &mut FortranArray<Complex<$r>>,
            ldq: i32,
            nz: i32,
            zstart: i32,
            z: &mut FortranArray<Complex<$r>>,
            ldz: i32,
        ) -> Result<()> {
            let bad = |p, r| Err(LapackError::invalid_argument(p, r));
            if k < 1 || k + 1 > ihi {
                return bad(3, "K must satisfy 1 <= K and K+1 <= IHI");
            } else if lda < ihi {
                return bad(8, "LDA must be at least IHI");
            } else if ldb < ihi {
                return bad(10, "LDB must be at least IHI");
            } else if ilq && (ldq < nq || q.get_data().len() < (ldq * (qstart + 1)) as usize) {
                return bad(14, "LDQ is too small");
            } else if ilz && (ldz < nz || z.get_data().len() < (ldz * (zstart + 1)) as usize) {
                return bad(18, "LDZ is too small");
            }
            $m::laqz1(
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

        /// Optimal workspace of `laqz2` (`WORK(1)` of the `LWORK = -1` query).
        #[must_use]
        pub fn $laqz2_ws(n: i32, ilo: i32, ihi: i32, nw: i32, rec: i32) -> i32 {
            $m::laqz2_query(SchurJob::Schur, n, ilo, ihi, nw, rec)
        }

        /// Aggressive early deflation: returns `(ns, nd)`, the number of
        /// unconverged (shift) eigenvalues and the number of deflated ones.
        ///
        /// # Errors
        ///
        /// Validates `lda` (9), `ldb` (11), `ldq` (13), `ldz` (15), `ldqc`
        /// (21), `ldzc` (23) and `work` (24).
        pub fn $laqz2(
            ilschur: bool,
            ilq: bool,
            ilz: bool,
            n: i32,
            ilo: i32,
            ihi: i32,
            nw: i32,
            a: &mut FortranArray<Complex<$r>>,
            lda: i32,
            b: &mut FortranArray<Complex<$r>>,
            ldb: i32,
            q: &mut FortranArray<Complex<$r>>,
            ldq: i32,
            z: &mut FortranArray<Complex<$r>>,
            ldz: i32,
            alpha: &mut FortranArray<Complex<$r>>,
            beta: &mut FortranArray<Complex<$r>>,
            qc: &mut FortranArray<Complex<$r>>,
            ldqc: i32,
            zc: &mut FortranArray<Complex<$r>>,
            ldzc: i32,
            work: &mut FortranArray<Complex<$r>>,
            rec: i32,
        ) -> Result<(i32, i32)> {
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
                return bad(21, "LDQC must be at least the window size");
            } else if ldzc < nw.min(ihi - ilo + 1).max(1) {
                return bad(23, "LDZC must be at least the window size");
            }
            if (work.get_data().len() as i32) < $laqz2_ws(n, ilo, ihi, nw, rec) {
                return bad(24, "WORK is too short");
            }
            Ok($m::laqz2(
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
                alpha.get_data_mut(),
                beta.get_data_mut(),
                qc.get_data_mut(),
                ldqc as usize,
                zc.get_data_mut(),
                ldzc as usize,
                work.get_data_mut(),
                rec,
            ))
        }

        /// Optimal workspace of `laqz3` (`WORK(1)` of the `LWORK = -1` query).
        #[must_use]
        pub fn $laqz3_ws(n: i32, nblock_desired: i32) -> i32 {
            n * nblock_desired
        }

        /// One multishift QZ sweep over the active block.
        ///
        /// # Errors
        ///
        /// Validates `nblock_desired` (8), `lda` (12), `ldb` (14), `ldq` (16),
        /// `ldz` (18), `ldqc` (20), `ldzc` (22) and `work` (23).
        pub fn $laqz3(
            ilschur: bool,
            ilq: bool,
            ilz: bool,
            n: i32,
            ilo: i32,
            ihi: i32,
            nshifts: i32,
            nblock_desired: i32,
            alpha: &mut FortranArray<Complex<$r>>,
            beta: &mut FortranArray<Complex<$r>>,
            a: &mut FortranArray<Complex<$r>>,
            lda: i32,
            b: &mut FortranArray<Complex<$r>>,
            ldb: i32,
            q: &mut FortranArray<Complex<$r>>,
            ldq: i32,
            z: &mut FortranArray<Complex<$r>>,
            ldz: i32,
            qc: &mut FortranArray<Complex<$r>>,
            ldqc: i32,
            zc: &mut FortranArray<Complex<$r>>,
            ldzc: i32,
            work: &mut FortranArray<Complex<$r>>,
        ) -> Result<()> {
            let bad = |p, r| Err(LapackError::invalid_argument(p, r));
            if nblock_desired < nshifts + 1 {
                return bad(8, "NBLOCK_DESIRED must be at least NSHIFTS+1");
            } else if lda < n.max(1) {
                return bad(12, "LDA must be at least N");
            } else if ldb < n.max(1) {
                return bad(14, "LDB must be at least N");
            } else if ldq < 1 || (ilq && ldq < n) {
                return bad(16, "LDQ is too small");
            } else if ldz < 1 || (ilz && ldz < n) {
                return bad(18, "LDZ is too small");
            } else if ldqc < nblock_desired.max(1) {
                return bad(20, "LDQC must be at least NBLOCK_DESIRED");
            } else if ldzc < nblock_desired.max(1) {
                return bad(22, "LDZC must be at least NBLOCK_DESIRED");
            } else if (work.get_data().len() as i32) < $laqz3_ws(n, nblock_desired) {
                return bad(23, "WORK is too short");
            }
            $m::laqz3(
                ilschur,
                ilq,
                ilz,
                n,
                ilo,
                ihi,
                nshifts,
                nblock_desired,
                alpha.get_data_mut(),
                beta.get_data_mut(),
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

laqz_cplx!(
    cplx_c,
    f32,
    "C",
    chgeqz,
    ctgexc,
    clanhs,
    clartg,
    slamch,
    claqz0,
    claqz0_work_size,
    claqz1,
    claqz2,
    claqz2_work_size,
    claqz3,
    claqz3_work_size
);
laqz_cplx!(
    cplx_z,
    f64,
    "Z",
    zhgeqz,
    ztgexc,
    zlanhs,
    zlartg,
    dlamch,
    zlaqz0,
    zlaqz0_work_size,
    zlaqz1,
    zlaqz2,
    zlaqz2_work_size,
    zlaqz3,
    zlaqz3_work_size
);
