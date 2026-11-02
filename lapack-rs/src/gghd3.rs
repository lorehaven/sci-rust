//! Blocked reduction of a matrix pair to generalized Hessenberg form (`gghd3`).
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! `gghd3` reduces `(A, B)` to generalized upper Hessenberg form `(H, T)` by
//! orthogonal/unitary transformations, like [`crate::gghrd`], but processes
//! the rotations in blocks (using [`crate::orm22`]) for large problems.
//!
//! # Arguments
//! - `compq`, `compz`: `NoVectors`, `Update` or `Identity`.
//! - `n`, `ilo`, `ihi`, `a`, `lda`, `b`, `ldb`: The pair; `B` must be upper
//!   triangular on entry (it is zeroed below the diagonal).
//! - `q`, `ldq`, `z`, `ldz`: The accumulated left / right transformations.
//! - `work`: Workspace; its length is `LWORK` (at least `1`); the optimal
//!   size, `6 * n * nb`, is returned in `work(1)` and by `?gghd3_work_size`.
//!
//! # Errors
//! Validates `compq` (1), `compz` (2), `n` (3), `ilo` (4), `ihi` (5), `lda`
//! (7), `ldb` (9), `ldq` (11), `ldz` (13) and `work` (15).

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
    clippy::fn_params_excessive_bools
)]

use fortran_array::prelude::*;
use num_core::complex::Complex;

use crate::blas::gemv::gemv_s;
use crate::blas::rot::{crot, drot, srot, zrot};
use crate::blas::trmv::trmv;
use crate::error::{LapackError, Result};
use crate::gghrd::{cgghrd, dgghrd, sgghrd, zgghrd};
use crate::helpers::jsv::laset;
use crate::helpers::win::split2_mut;
use crate::ilaenv::ilaenv;
use crate::larfb_gett::gemm_w;
use crate::lartg::{clartg, dlartg, slartg, zlartg};
use crate::larz::conj_trans;
use crate::options::{Compz, Diag, Side, Trans, Uplo};
use crate::orm22::{lacpy_w, orm22_core};

pub(crate) type Lartg<T, R> = fn(T, T, &mut R, &mut T, &mut T);
pub(crate) type Rot<T, R> = fn(i32, &mut FortranArray<T>, i32, &mut FortranArray<T>, i32, R, T);

fn lartg_s(f: f32, g: f32, c: &mut f32, s: &mut f32, r: &mut f32) {
    slartg(f, g, c, s, r);
}
fn lartg_d(f: f64, g: f64, c: &mut f64, s: &mut f64, r: &mut f64) {
    dlartg(f, g, c, s, r);
}

fn neg<T: Scalar<Real = R> + Number, R: RealScalar>(x: T) -> T {
    x.scale_real(-R::one())
}

/// One rotation applied to `len` pairs of `work`: pair `k` is `(work[p0 + k], work[p0 + d + k])`,
/// `y := ctemp*y - sa*x`, `x := sb*y_old + ctemp*x`.
fn rot_pairs<T: Scalar + Number>(
    work: &mut [T],
    p0: usize,
    d: usize,
    len: usize,
    ctemp: T,
    sa: T,
    sb: T,
) {
    if len <= d {
        let (lo, hi) = work.split_at_mut(p0 + d);
        for (x, y) in lo[p0..p0 + len].iter_mut().zip(&mut hi[..len]) {
            let temp = *y;
            *y = ctemp * temp - sa * *x;
            *x = sb * temp + ctemp * *x;
        }
    } else {
        for p in p0..p0 + len {
            let temp = work[p + d];
            work[p + d] = ctemp * temp - sa * work[p];
            work[p] = sb * temp + ctemp * work[p];
        }
    }
}

/// Rotates strided vectors of one slice (`DROT` / `ZROT`).
pub(crate) fn rotate<T: Scalar<Real = R> + Number, R: RealScalar>(
    d: &mut [T],
    _rot: Rot<T, R>,
    len: i32,
    x: usize,
    incx: usize,
    y: usize,
    incy: usize,
    c: R,
    s: T,
) {
    if len <= 0 {
        return;
    }
    let cc = T::from_real(c);
    let sconj = s.conjugate();
    let count = len.unsigned_abs() as usize;
    if incx == 1 && incy == 1 && (x + count <= y || y + count <= x) {
        // two separate runs of one slice: plain zipped loops
        let (lo, hi) = (x.min(y), x.max(y));
        let (head, tail) = d.split_at_mut(hi);
        let (first, second) = (&mut head[lo..lo + count], &mut tail[..count]);
        let (xs, ys) = if x < y {
            (first, second)
        } else {
            (second, first)
        };
        for (xi, yi) in xs.iter_mut().zip(ys.iter_mut()) {
            let (x0, y0) = (*xi, *yi);
            *yi = cc * y0 - sconj * x0;
            *xi = cc * x0 + s * y0;
        }
        return;
    }
    for k in 0..len as usize {
        let (ix, iy) = (x + k * incx, y + k * incy);
        let (xi, yi) = (d[ix], d[iy]);
        let temp = cc * xi + s * yi;
        d[iy] = cc * yi - sconj * xi;
        d[ix] = temp;
    }
}

/// `GEMV(ct, m, n, 1, W(mo), ldm, x(xo), 1, beta, W(yo), 1)` with the matrix and `y` in `work`.
fn gemv_wa<T: Scalar + Number>(
    ct: Trans,
    m: usize,
    n: usize,
    work: &mut [T],
    mo: usize,
    ldm: usize,
    x: &[T],
    xo: usize,
    beta: T,
    yo: usize,
) {
    if m == 0 || n == 0 {
        return;
    }
    let (ms, ys) = split2_mut(work, mo, yo);
    gemv_s(
        ct,
        m as i32,
        n as i32,
        T::one(),
        ms,
        0,
        ldm as i32,
        x,
        xo,
        1,
        beta,
        ys,
        0,
        1,
    )
    .unwrap();
}

/// `TRMV(uplo, ct, 'N', n, W(mo), ldm, W(xo), 1)` entirely inside `work`.
fn trmv_w<T: Scalar + Number>(
    uplo: Uplo,
    ct: Trans,
    n: usize,
    work: &mut [T],
    mo: usize,
    ldm: usize,
    xo: usize,
) {
    if n == 0 {
        return;
    }
    let mat = MatRef::new(&work[mo..], ldm, n, n);
    let mut xa = FortranArray::new(&work[xo..xo + n], &[n]);
    trmv(
        uplo,
        ct,
        Diag::NonUnit,
        n as i32,
        &mat,
        ldm as i32,
        &mut xa,
        1,
    )
    .unwrap();
    work[xo..xo + n].copy_from_slice(xa.get_data());
}

/// `GEMM(ta, tb, m, n, k, 1, A(ao), lda, W(bo), ldb, 0, W(co), ldc)`: `a` in the matrix, `b` and `c` in `work`.
fn gemm_aw<T: Scalar + Number>(
    ta: Trans,
    tb: Trans,
    m: usize,
    n: usize,
    k: usize,
    a: &[T],
    ao: usize,
    lda: usize,
    work: &mut [T],
    bo: usize,
    ldb: usize,
    co: usize,
    ldc: usize,
) {
    let (bs, cs) = split2_mut(work, bo, co);
    gemm_w(
        ta,
        tb,
        m,
        n,
        k,
        T::one(),
        a,
        ao,
        lda,
        bs,
        0,
        ldb,
        T::zero(),
        cs,
        0,
        ldc,
    );
}

/// `GEMM(ta, tb, m, n, k, 1, W(ao), lda, B(bo), ldb, 0, W(co), ldc)`: `a` and `c` in `work`, `b` in the matrix.
fn gemm_wa<T: Scalar + Number>(
    ta: Trans,
    tb: Trans,
    m: usize,
    n: usize,
    k: usize,
    work: &mut [T],
    ao: usize,
    lda: usize,
    b: &[T],
    bo: usize,
    ldb: usize,
    co: usize,
    ldc: usize,
) {
    let (as_, cs) = split2_mut(work, ao, co);
    gemm_w(
        ta,
        tb,
        m,
        n,
        k,
        T::one(),
        as_,
        0,
        lda,
        b,
        bo,
        ldb,
        T::zero(),
        cs,
        0,
        ldc,
    );
}

/// `ORM22` on a matrix window with `Q` stored in `work`, scratch at `work(pw)`.
fn orm22_w<T: Scalar + Number>(
    side: Side,
    notran: bool,
    ct: Trans,
    m: usize,
    n: usize,
    nnb: usize,
    work: &mut [T],
    qo: usize,
    c: &mut [T],
    co: usize,
    ldc: usize,
    pw: usize,
    lwork_rem: usize,
) where
    T::Real: num_core::NumCast,
{
    let (qs, ws) = split2_mut(work, qo, pw);
    orm22_core(
        side,
        notran,
        ct,
        m,
        n,
        nnb,
        nnb,
        qs,
        2 * nnb,
        &mut c[co..],
        ldc,
        ws,
        lwork_rem,
    );
}

/// Everything up to (and including) the blocked sweeps; returns the final `JCOL`.
fn gghd3_core<T: Scalar<Real = R> + Number, R: RealScalar>(
    pfx: &str,
    initq: bool,
    wantq: bool,
    initz: bool,
    wantz: bool,
    n: i32,
    ilo: i32,
    ihi: i32,
    a: &mut [T],
    lda: usize,
    b: &mut [T],
    ldb: usize,
    q: &mut [T],
    ldq: usize,
    z: &mut [T],
    ldz: usize,
    work: &mut [T],
    lwork: i32,
    lwkopt: i32,
    lartg: Lartg<T, R>,
    rot: Rot<T, R>,
) -> i32
where
    T::Real: num_core::NumCast,
{
    let _ = initz;
    let (zero, one) = (T::zero(), T::one());
    let ct = conj_trans::<T>();
    let nn = Trans::NoTranspose;
    let name = format!("{pfx}GGHD3");
    let nu = n as usize;
    let ia = |i: i32, j: i32| (i - 1) as usize + (j - 1) as usize * lda;
    let ib = |i: i32, j: i32| (i - 1) as usize + (j - 1) as usize * ldb;
    let iq = |i: i32, j: i32| (i - 1) as usize + (j - 1) as usize * ldq;
    let iz = |i: i32, j: i32| (i - 1) as usize + (j - 1) as usize * ldz;

    let mut nb = ilaenv(1, &name, " ", n, ilo, ihi, -1);
    let mut nh = ihi - ilo + 1;
    let nbmin0 = ilaenv(2, &name, " ", n, ilo, ihi, -1);
    let mut nbmin = nbmin0;
    if nb > 1 && nb < nh {
        let nx = nb.max(ilaenv(3, &name, " ", n, ilo, ihi, -1));
        if nx < nh && lwork < lwkopt {
            nbmin = 2.max(ilaenv(2, &name, " ", n, ilo, ihi, -1));
            if lwork >= 6 * n * nbmin {
                nb = lwork / (6 * n);
            } else {
                nb = 1;
            }
        }
    }
    let mut jcol;
    if nb < nbmin || nb >= nh {
        jcol = ilo;
    } else {
        let kacc22 = ilaenv(16, &name, " ", n, ilo, ihi, -1);
        let blk22 = kacc22 == 2;
        jcol = ilo;
        while jcol <= ihi - 2 {
            let nnb = nb.min(ihi - jcol - 1);
            let n2nb = (ihi - jcol - 1) / nnb - 1;
            let nblst = ihi - jcol - n2nb * nnb;
            let (nbl, nn_u) = (nblst as usize, nnb as usize);
            laset('A', nbl, nbl, zero, one, work, 0, nbl);
            let mut pw = nblst * nblst + 1;
            for _ in 1..=n2nb {
                laset(
                    'A',
                    2 * nn_u,
                    2 * nn_u,
                    zero,
                    one,
                    work,
                    (pw - 1) as usize,
                    2 * nn_u,
                );
                pw += 4 * nnb * nnb;
            }
            for j in jcol..=jcol + nnb - 1 {
                let mut i = ihi;
                while i >= j + 2 {
                    let temp = a[ia(i - 1, j)];
                    let (mut c, mut s, mut r) = (R::zero(), zero, zero);
                    lartg(temp, a[ia(i, j)], &mut c, &mut s, &mut r);
                    a[ia(i - 1, j)] = r;
                    a[ia(i, j)] = T::from_real(c);
                    b[ib(i, j)] = s;
                    i -= 1;
                }
                let mut ppw = (nblst + 1) * (nblst - 2) - j + jcol + 1;
                let mut len = 2 + j - jcol;
                let mut jrow = j + n2nb * nnb + 2;
                let mut i = ihi;
                while i >= jrow {
                    let ctemp = a[ia(i, j)];
                    let s = b[ib(i, j)];
                    rot_pairs(
                        work,
                        (ppw - 1) as usize,
                        nblst as usize,
                        len as usize,
                        ctemp,
                        s,
                        s.conjugate(),
                    );
                    len += 1;
                    ppw -= nblst + 1;
                    i -= 1;
                }
                let mut ppwo = nblst * nblst + (nnb + j - jcol - 1) * 2 * nnb + nnb;
                let j0 = jrow - nnb;
                jrow = j0;
                while jrow >= j + 2 {
                    ppw = ppwo;
                    len = 2 + j - jcol;
                    let mut i = jrow + nnb - 1;
                    while i >= jrow {
                        let ctemp = a[ia(i, j)];
                        let s = b[ib(i, j)];
                        rot_pairs(
                            work,
                            (ppw - 1) as usize,
                            2 * nnb as usize,
                            len as usize,
                            ctemp,
                            s,
                            s.conjugate(),
                        );
                        len += 1;
                        ppw -= 2 * nnb + 1;
                        i -= 1;
                    }
                    ppwo += 4 * nnb * nnb;
                    jrow -= nnb;
                }
                let top = if jcol <= 2 { 0 } else { jcol };
                let mut jj = n;
                while jj >= j + 1 {
                    let mut i = (jj + 1).min(ihi);
                    if i >= j + 2 {
                        // column j of `a` and `b` is only read; column jj of `b` is rewritten in place
                        let (bl, br) = b.split_at_mut(ib(1, jj));
                        let acol = &a[ia(1, j)..];
                        let bcol = &bl[ib(1, j)..];
                        let tj = &mut br[..i as usize];
                        while i >= j + 2 {
                            let k = (i - 1) as usize;
                            let (ctemp, s) = (acol[k], bcol[k]);
                            let temp = tj[k];
                            tj[k] = ctemp * temp - s.conjugate() * tj[k - 1];
                            tj[k - 1] = s * temp + ctemp * tj[k - 1];
                            i -= 1;
                        }
                    }
                    if jj < ihi {
                        let temp = b[ib(jj + 1, jj + 1)];
                        let (mut c, mut s, mut r) = (R::zero(), zero, zero);
                        lartg(temp, b[ib(jj + 1, jj)], &mut c, &mut s, &mut r);
                        b[ib(jj + 1, jj + 1)] = r;
                        b[ib(jj + 1, jj)] = zero;
                        rotate(
                            b,
                            rot,
                            jj - top,
                            ib(top + 1, jj + 1),
                            1,
                            ib(top + 1, jj),
                            1,
                            c,
                            s,
                        );
                        a[ia(jj + 1, j)] = T::from_real(c);
                        b[ib(jj + 1, j)] = neg(s.conjugate());
                    }
                    jj -= 1;
                }
                let jj = (ihi - j - 1).rem_euclid(3);
                let mut i = ihi - j - 3;
                while i >= jj + 1 {
                    let c = a[ia(j + 1 + i, j)];
                    let s = neg(b[ib(j + 1 + i, j)]);
                    let c1 = a[ia(j + 2 + i, j)];
                    let s1 = neg(b[ib(j + 2 + i, j)]);
                    let c2 = a[ia(j + 3 + i, j)];
                    let s2 = neg(b[ib(j + 3 + i, j)]);
                    {
                        // the rows top+1..=ihi of the four columns j+i .. j+i+3, side by side
                        let (lo, hi) = ((top + 1 - 1) as usize, ihi as usize);
                        let mut cols = a[ia(1, j + i)..].chunks_mut(lda);
                        fn col<'a, T>(
                            cols: &mut std::slice::ChunksMut<'a, T>,
                            lo: usize,
                            hi: usize,
                        ) -> Option<&'a mut [T]> {
                            cols.next().map(|c| &mut c[lo..hi])
                        }
                        let col0 = col(&mut cols, lo, hi).expect("column j+i");
                        let col1 = col(&mut cols, lo, hi).expect("column j+i+1");
                        let col2 = col(&mut cols, lo, hi).expect("column j+i+2");
                        let col3 = col(&mut cols, lo, hi).expect("column j+i+3");
                        for (((x0, x1), x2), x3) in col0.iter_mut().zip(col1).zip(col2).zip(col3) {
                            let temp = *x0;
                            let mut temp1 = *x1;
                            let mut temp2 = *x2;
                            let temp3 = *x3;
                            *x3 = c2 * temp3 + s2.conjugate() * temp2;
                            temp2 = neg(s2 * temp3) + c2 * temp2;
                            *x2 = c1 * temp2 + s1.conjugate() * temp1;
                            temp1 = neg(s1 * temp2) + c1 * temp1;
                            *x1 = c * temp1 + s.conjugate() * temp;
                            *x0 = neg(s * temp1) + c * temp;
                        }
                    }
                    i -= 3;
                }
                if jj > 0 {
                    let mut i = jj;
                    while i >= 1 {
                        let c = a[ia(j + 1 + i, j)].real_part();
                        let s = neg(b[ib(j + 1 + i, j)].conjugate());
                        rotate(
                            a,
                            rot,
                            ihi - top,
                            ia(top + 1, j + i + 1),
                            1,
                            ia(top + 1, j + i),
                            1,
                            c,
                            s,
                        );
                        i -= 1;
                    }
                }
                if j < jcol + nnb - 1 {
                    let len = 1 + j - jcol;
                    let mut jrow = ihi - nblst + 1;
                    let (lu, pwu) = (len as usize, (pw - 1) as usize);
                    gemv_wa(ct, nbl, lu, work, 0, nbl, a, ia(jrow, j + 1), zero, pwu);
                    let mut ppw = pw + len;
                    for i in jrow..=jrow + nblst - len - 1 {
                        work[(ppw - 1) as usize] = a[ia(i, j + 1)];
                        ppw += 1;
                    }
                    trmv_w(
                        Uplo::Lower,
                        ct,
                        nbl - lu,
                        work,
                        (len * nblst) as usize,
                        nbl,
                        (pw + len - 1) as usize,
                    );
                    gemv_wa(
                        ct,
                        lu,
                        nbl - lu,
                        work,
                        ((len + 1) * nblst - len) as usize,
                        nbl,
                        a,
                        ia(jrow + nblst - len, j + 1),
                        one,
                        (pw + len - 1) as usize,
                    );
                    ppw = pw;
                    for i in jrow..=jrow + nblst - 1 {
                        a[ia(i, j + 1)] = work[(ppw - 1) as usize];
                        ppw += 1;
                    }
                    let mut ppwo = 1 + nblst * nblst;
                    let j0 = jrow - nnb;
                    jrow = j0;
                    while jrow >= jcol + 1 {
                        let mut ppw = pw + len;
                        for i in jrow..=jrow + nnb - 1 {
                            work[(ppw - 1) as usize] = a[ia(i, j + 1)];
                            ppw += 1;
                        }
                        ppw = pw;
                        for i in jrow + nnb..=jrow + nnb + len - 1 {
                            work[(ppw - 1) as usize] = a[ia(i, j + 1)];
                            ppw += 1;
                        }
                        trmv_w(
                            Uplo::Upper,
                            ct,
                            lu,
                            work,
                            (ppwo + nnb - 1) as usize,
                            2 * nn_u,
                            pwu,
                        );
                        trmv_w(
                            Uplo::Lower,
                            ct,
                            nn_u,
                            work,
                            (ppwo + 2 * len * nnb - 1) as usize,
                            2 * nn_u,
                            (pw + len - 1) as usize,
                        );
                        gemv_wa(
                            ct,
                            nn_u,
                            lu,
                            work,
                            (ppwo - 1) as usize,
                            2 * nn_u,
                            a,
                            ia(jrow, j + 1),
                            one,
                            pwu,
                        );
                        gemv_wa(
                            ct,
                            lu,
                            nn_u,
                            work,
                            (ppwo + 2 * len * nnb + nnb - 1) as usize,
                            2 * nn_u,
                            a,
                            ia(jrow + nnb, j + 1),
                            one,
                            (pw + len - 1) as usize,
                        );
                        ppw = pw;
                        for i in jrow..=jrow + len + nnb - 1 {
                            a[ia(i, j + 1)] = work[(ppw - 1) as usize];
                            ppw += 1;
                        }
                        ppwo += 4 * nnb * nnb;
                        jrow -= nnb;
                    }
                }
            }
            let top = if jcol <= 2 { 0 } else { jcol };
            let cola = n - jcol - nnb + 1;
            let colu = cola as usize;
            let pwu = (pw - 1) as usize;
            let pw_fixed = pw;
            let lwrem = |pw: i32| (lwork - pw + 1).max(0) as usize;
            let mut j = ihi - nblst + 1;
            gemm_wa(
                ct,
                nn,
                nbl,
                colu,
                nbl,
                work,
                0,
                nbl,
                a,
                ia(j, jcol + nnb),
                lda,
                pwu,
                nbl,
            );
            lacpy_w(
                nbl,
                colu,
                work,
                pwu,
                nbl,
                &mut a[ia(j, jcol + nnb)..],
                0,
                lda,
            );
            let mut ppwo = nblst * nblst + 1;
            let j0 = j - nnb;
            j = j0;
            while j >= jcol + 1 {
                if blk22 {
                    orm22_w(
                        Side::Left,
                        false,
                        ct,
                        2 * nn_u,
                        colu,
                        nn_u,
                        work,
                        (ppwo - 1) as usize,
                        &mut a[..],
                        ia(j, jcol + nnb),
                        lda,
                        pwu,
                        lwrem(pw),
                    );
                } else {
                    gemm_wa(
                        ct,
                        nn,
                        2 * nn_u,
                        colu,
                        2 * nn_u,
                        work,
                        (ppwo - 1) as usize,
                        2 * nn_u,
                        a,
                        ia(j, jcol + nnb),
                        lda,
                        pwu,
                        2 * nn_u,
                    );
                    lacpy_w(
                        2 * nn_u,
                        colu,
                        work,
                        pwu,
                        2 * nn_u,
                        &mut a[ia(j, jcol + nnb)..],
                        0,
                        lda,
                    );
                }
                ppwo += 4 * nnb * nnb;
                j -= nnb;
            }
            // accumulate into Q / Z (the reference tests INITQ for both)
            let sweep = |wanted: bool,
                         qz: &mut [T],
                         ldx: usize,
                         ix: &dyn Fn(i32, i32) -> usize,
                         work: &mut [T]| {
                if !wanted {
                    return;
                }
                let mut j = ihi - nblst + 1;
                let (mut topq, mut nh2) = if initq {
                    let t = 2.max(j - jcol + 1);
                    (t, ihi - t + 1)
                } else {
                    (1, n)
                };
                gemm_aw(
                    nn,
                    nn,
                    nh2 as usize,
                    nbl,
                    nbl,
                    qz,
                    ix(topq, j),
                    ldx,
                    work,
                    0,
                    nbl,
                    pwu,
                    nh2 as usize,
                );
                lacpy_w(
                    nh2 as usize,
                    nbl,
                    work,
                    pwu,
                    nh2 as usize,
                    &mut qz[ix(topq, j)..],
                    0,
                    ldx,
                );
                let mut ppwo = nblst * nblst + 1;
                let j0 = j - nnb;
                j = j0;
                while j >= jcol + 1 {
                    if initq {
                        topq = 2.max(j - jcol + 1);
                        nh2 = ihi - topq + 1;
                    }
                    if blk22 {
                        orm22_w(
                            Side::Right,
                            true,
                            ct,
                            nh2 as usize,
                            2 * nn_u,
                            nn_u,
                            work,
                            (ppwo - 1) as usize,
                            qz,
                            ix(topq, j),
                            ldx,
                            pwu,
                            lwrem(pw_fixed),
                        );
                    } else {
                        gemm_aw(
                            nn,
                            nn,
                            nh2 as usize,
                            2 * nn_u,
                            2 * nn_u,
                            qz,
                            ix(topq, j),
                            ldx,
                            work,
                            (ppwo - 1) as usize,
                            2 * nn_u,
                            pwu,
                            nh2 as usize,
                        );
                        lacpy_w(
                            nh2 as usize,
                            2 * nn_u,
                            work,
                            pwu,
                            nh2 as usize,
                            &mut qz[ix(topq, j)..],
                            0,
                            ldx,
                        );
                    }
                    ppwo += 4 * nnb * nnb;
                    j -= nnb;
                }
            };
            sweep(wantq, q, ldq, &iq, work);
            if wantz || top > 0 {
                laset('A', nbl, nbl, zero, one, work, 0, nbl);
                pw = nblst * nblst + 1;
                for _ in 1..=n2nb {
                    laset(
                        'A',
                        2 * nn_u,
                        2 * nn_u,
                        zero,
                        one,
                        work,
                        (pw - 1) as usize,
                        2 * nn_u,
                    );
                    pw += 4 * nnb * nnb;
                }
                for j in jcol..=jcol + nnb - 1 {
                    let mut ppw = (nblst + 1) * (nblst - 2) - j + jcol + 1;
                    let mut len = 2 + j - jcol;
                    let mut jrow = j + n2nb * nnb + 2;
                    let mut i = ihi;
                    while i >= jrow {
                        let ctemp = a[ia(i, j)];
                        a[ia(i, j)] = zero;
                        let s = b[ib(i, j)];
                        b[ib(i, j)] = zero;
                        rot_pairs(
                            work,
                            (ppw - 1) as usize,
                            nblst as usize,
                            len as usize,
                            ctemp,
                            s.conjugate(),
                            s,
                        );
                        len += 1;
                        ppw -= nblst + 1;
                        i -= 1;
                    }
                    let mut ppwo = nblst * nblst + (nnb + j - jcol - 1) * 2 * nnb + nnb;
                    let j0 = jrow - nnb;
                    jrow = j0;
                    while jrow >= j + 2 {
                        ppw = ppwo;
                        len = 2 + j - jcol;
                        let mut i = jrow + nnb - 1;
                        while i >= jrow {
                            let ctemp = a[ia(i, j)];
                            a[ia(i, j)] = zero;
                            let s = b[ib(i, j)];
                            b[ib(i, j)] = zero;
                            rot_pairs(
                                work,
                                (ppw - 1) as usize,
                                2 * nnb as usize,
                                len as usize,
                                ctemp,
                                s.conjugate(),
                                s,
                            );
                            len += 1;
                            ppw -= 2 * nnb + 1;
                            i -= 1;
                        }
                        ppwo += 4 * nnb * nnb;
                        jrow -= nnb;
                    }
                }
            } else {
                laset(
                    'L',
                    (ihi - jcol - 1) as usize,
                    nn_u,
                    zero,
                    zero,
                    a,
                    ia(jcol + 2, jcol),
                    lda,
                );
                laset(
                    'L',
                    (ihi - jcol - 1) as usize,
                    nn_u,
                    zero,
                    zero,
                    b,
                    ib(jcol + 2, jcol),
                    ldb,
                );
            }
            let pwu = (pw - 1) as usize;
            if top > 0 {
                let tu = top as usize;
                for (mat, ldm, ix) in [
                    (&mut *a, lda, &ia as &dyn Fn(i32, i32) -> usize),
                    (&mut *b, ldb, &ib as &dyn Fn(i32, i32) -> usize),
                ] {
                    let mut j = ihi - nblst + 1;
                    gemm_aw(
                        nn,
                        nn,
                        tu,
                        nbl,
                        nbl,
                        mat,
                        ix(1, j),
                        ldm,
                        work,
                        0,
                        nbl,
                        pwu,
                        tu,
                    );
                    lacpy_w(tu, nbl, work, pwu, tu, &mut mat[ix(1, j)..], 0, ldm);
                    let mut ppwo = nblst * nblst + 1;
                    let j0 = j - nnb;
                    j = j0;
                    while j >= jcol + 1 {
                        if blk22 {
                            orm22_w(
                                Side::Right,
                                true,
                                ct,
                                tu,
                                2 * nn_u,
                                nn_u,
                                work,
                                (ppwo - 1) as usize,
                                mat,
                                ix(1, j),
                                ldm,
                                pwu,
                                lwrem(pw),
                            );
                        } else {
                            gemm_aw(
                                nn,
                                nn,
                                tu,
                                2 * nn_u,
                                2 * nn_u,
                                mat,
                                ix(1, j),
                                ldm,
                                work,
                                (ppwo - 1) as usize,
                                2 * nn_u,
                                pwu,
                                tu,
                            );
                            lacpy_w(tu, 2 * nn_u, work, pwu, tu, &mut mat[ix(1, j)..], 0, ldm);
                        }
                        ppwo += 4 * nnb * nnb;
                        j -= nnb;
                    }
                }
            }
            sweep(wantz, z, ldz, &iz, work);
            jcol += nb;
        }
    }
    let _ = (nu, &mut nh);
    jcol
}

macro_rules! gghd3_wrapper {
    ($(#[$doc:meta])* $name:ident, $ws:ident, $t:ty, $r:ty, $pfx:expr, $gghrd:ident, $lartg:expr, $rot:ident) => {
        /// Optimal workspace (`WORK(1)` of the reference's `LWORK = -1` query).
        #[must_use]
        pub fn $ws(n: i32, ilo: i32, ihi: i32) -> i32 {
            let nb = ilaenv(1, concat!($pfx, "GGHD3"), " ", n, ilo, ihi, -1);
            if ihi - ilo + 1 <= 1 { 1 } else { 6 * n * nb }
        }

        $(#[$doc])*
        ///
        /// # Errors
        ///
        /// See the module docs.
        pub fn $name(
            compq: Compz, compz: Compz, n: i32, ilo: i32, ihi: i32, a: &mut FortranArray<$t>, lda: i32,
            b: &mut FortranArray<$t>, ldb: i32, q: &mut FortranArray<$t>, ldq: i32, z: &mut FortranArray<$t>,
            ldz: i32, work: &mut FortranArray<$t>,
        ) -> Result<()> {
            let initq = compq == Compz::Identity;
            let wantq = initq || compq == Compz::Update;
            let initz = compz == Compz::Identity;
            let wantz = initz || compz == Compz::Update;
            let lwork = work.get_data().len() as i32;
            let lwkopt = $ws(n, ilo, ihi);
            let bad = |p, r| Err(LapackError::invalid_argument(p, r));
            let set1 = |w: &mut FortranArray<$t>, v: i32| {
                if !w.get_data().is_empty() {
                    w.get_data_mut()[0] = <$t as Scalar>::from_real(v as $r);
                }
            };
            set1(work, lwkopt);
            if n < 0 {
                return bad(3, "N must be non-negative");
            } else if ilo < 1 {
                return bad(4, "ILO must be at least 1");
            } else if ihi > n || ihi < ilo - 1 {
                return bad(5, "IHI must be in ILO-1..=N");
            } else if lda < 1.max(n) {
                return bad(7, "LDA must be at least max(1, N)");
            } else if ldb < 1.max(n) {
                return bad(9, "LDB must be at least max(1, N)");
            } else if (wantq && ldq < n) || ldq < 1 {
                return bad(11, "LDQ is too small");
            } else if (wantz && ldz < n) || ldz < 1 {
                return bad(13, "LDZ is too small");
            } else if lwork < 1 {
                return bad(15, "WORK must have at least one entry");
            }
            let nu = n as usize;
            if initq {
                laset('A', nu, nu, <$t as num_core::Zero>::zero(), <$t as num_core::One>::one(), q.get_data_mut(), 0, ldq as usize);
            }
            if initz {
                laset('A', nu, nu, <$t as num_core::Zero>::zero(), <$t as num_core::One>::one(), z.get_data_mut(), 0, ldz as usize);
            }
            if n > 1 {
                laset('L', nu - 1, nu - 1, <$t as num_core::Zero>::zero(), <$t as num_core::Zero>::zero(), b.get_data_mut(), 1, ldb as usize);
            }
            if ihi - ilo + 1 <= 1 {
                work.get_data_mut()[0] = <$t as num_core::One>::one();
                return Ok(());
            }
            let jcol = gghd3_core::<$t, $r>(
                $pfx, initq, wantq, initz, wantz, n, ilo, ihi, a.get_data_mut(), lda as usize, b.get_data_mut(),
                ldb as usize, q.get_data_mut(), ldq as usize, z.get_data_mut(), ldz as usize, work.get_data_mut(),
                lwork, lwkopt, $lartg, $rot,
            );
            let mut cq = compq;
            let mut cz = compz;
            if jcol != ilo {
                if wantq {
                    cq = Compz::Update;
                }
                if wantz {
                    cz = Compz::Update;
                }
            }
            if jcol < ihi {
                $gghrd(cq, cz, n, jcol, ihi, a, lda, b, ldb, q, ldq, z, ldz)?;
            }
            set1(work, lwkopt);
            Ok(())
        }
    };
}

gghd3_wrapper!(
    /// Real Single Precision implementation of gghd3
    sgghd3,
    sgghd3_work_size,
    f32,
    f32,
    "S",
    sgghrd,
    lartg_s,
    srot
);
gghd3_wrapper!(
    /// Real Double Precision implementation of gghd3
    dgghd3,
    dgghd3_work_size,
    f64,
    f64,
    "D",
    dgghrd,
    lartg_d,
    drot
);
gghd3_wrapper!(
    /// Complex Single Precision implementation of gghd3
    cgghd3,
    cgghd3_work_size,
    Complex<f32>,
    f32,
    "C",
    cgghrd,
    clartg,
    crot
);
gghd3_wrapper!(
    /// Complex Double Precision implementation of gghd3
    zgghd3,
    zgghd3_work_size,
    Complex<f64>,
    f64,
    "Z",
    zgghrd,
    zlartg,
    zrot
);
