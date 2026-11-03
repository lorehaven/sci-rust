//! Slice-level glue for `gejsv`: strided BLAS-1 style helpers with the exact
//! reference arithmetic, and a trait giving the four element types a uniform
//! window-based interface to the QR/LQ/condition routines `gejsv` calls.

#![allow(
    clippy::assign_op_pattern,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::float_cmp,
    clippy::many_single_char_names,
    clippy::missing_const_for_fn,
    clippy::redundant_pub_crate,
    clippy::too_many_arguments,
    clippy::type_complexity
)]

use fortran_array::prelude::*;
use num_core::complex::Complex;

use crate::error::Result;
use crate::gelqf::{cgelqf, dgelqf, sgelqf, zgelqf};
use crate::geqp3::{cgeqp3, dgeqp3, sgeqp3, zgeqp3};
use crate::geqrf::{cgeqrf, dgeqrf, sgeqrf, zgeqrf};
use crate::helpers::blocks::{block, put_block, vector};
use crate::lassq::lassq as lassq_generic;
use crate::options::{Side, Trans, Uplo};
use crate::orgqr::{cungqr, dorgqr, sorgqr, zungqr};
use crate::ormlq::{cunmlq, dormlq, sormlq, zunmlq};
use crate::ormqr::{cunmqr, dormqr, sormqr, zunmqr};
use crate::pocon::{cpocon, dpocon, spocon, zpocon};

/// `DCOPY(n, X(xo), incx, Y(yo), incy)` between two slices.
pub(crate) fn copy_strided<T: Copy>(
    n: usize,
    x: &[T],
    xo: usize,
    incx: usize,
    y: &mut [T],
    yo: usize,
    incy: usize,
) {
    for i in 0..n {
        y[yo + i * incy] = x[xo + i * incx];
    }
}

/// The same inside one slice, element by element in order (the overlapping
/// `DCOPY(.., V(p,p), LDV, V(p,p), 1)` calls depend on this order).
pub(crate) fn copy_inplace<T: Copy>(
    n: usize,
    buf: &mut [T],
    xo: usize,
    incx: usize,
    yo: usize,
    incy: usize,
) {
    for i in 0..n {
        buf[yo + i * incy] = buf[xo + i * incx];
    }
}

/// `DLACPY(kind, m, n, A(ao), lda, B(bo), ldb)`; `kind` is `U`, `L` or other
/// (all).
pub(crate) fn lacpy<T: Copy>(
    kind: char,
    m: usize,
    n: usize,
    a: &[T],
    ao: usize,
    lda: usize,
    b: &mut [T],
    bo: usize,
    ldb: usize,
) {
    for j in 0..n {
        let (lo, hi) = match kind {
            'U' => (0, (j + 1).min(m)),
            'L' => (j.min(m), m),
            _ => (0, m),
        };
        for i in lo..hi {
            b[bo + i + j * ldb] = a[ao + i + j * lda];
        }
    }
}

/// `DLASET(kind, m, n, alpha, beta, A(ao), lda)`.
pub(crate) fn laset<T: Copy>(
    kind: char,
    m: usize,
    n: usize,
    alpha: T,
    beta: T,
    a: &mut [T],
    ao: usize,
    lda: usize,
) {
    match kind {
        'U' => {
            for j in 1..n {
                for i in 0..(j.min(m)) {
                    a[ao + i + j * lda] = alpha;
                }
            }
        }
        'L' => {
            for j in 0..n.min(m) {
                for i in (j + 1)..m {
                    a[ao + i + j * lda] = alpha;
                }
            }
        }
        _ => {
            for j in 0..n {
                for i in 0..m {
                    a[ao + i + j * lda] = alpha;
                }
            }
        }
    }
    for i in 0..m.min(n) {
        a[ao + i + i * lda] = beta;
    }
}

/// `DSCAL(n, sa, X(xo), incx)` (a scalar of exactly one returns early).
pub(crate) fn scal_strided<T: Scalar + Number>(
    n: usize,
    sa: T,
    x: &mut [T],
    xo: usize,
    incx: usize,
) {
    if sa == T::one() {
        return;
    }
    for i in 0..n {
        x[xo + i * incx] = x[xo + i * incx] * sa;
    }
}

/// `ZDSCAL(n, sa, X(xo), incx)` with a real scalar.
pub(crate) fn dscal_strided<T: Scalar + Number>(
    n: usize,
    sa: T::Real,
    x: &mut [T],
    xo: usize,
    incx: usize,
) {
    if sa == <T::Real as num_core::One>::one() {
        return;
    }
    for i in 0..n {
        x[xo + i * incx] = x[xo + i * incx].scale_real(sa);
    }
}

fn gather<T: Copy>(n: usize, x: &[T], xo: usize, incx: usize) -> Vec<T> {
    (0..n).map(|i| x[xo + i * incx]).collect()
}

/// `IDAMAX`-style index (1-based) over a strided vector.
pub(crate) fn idamax_strided<T: Jsv>(n: usize, x: &[T], xo: usize, incx: usize) -> usize {
    T::iamax(&gather(n, x, xo, incx))
}

/// `DNRM2`-style norm over a strided vector.
pub(crate) fn nrm2_strided<T: Jsv>(n: usize, x: &[T], xo: usize, incx: usize) -> T::Real {
    T::nrm2(&gather(n, x, xo, incx))
}

/// `DLASSQ(n, X(xo), incx, scale, sumsq)` over a strided vector.
pub(crate) fn lassq_strided<T: Jsv>(
    n: usize,
    x: &[T],
    xo: usize,
    incx: usize,
    scale: &mut T::Real,
    sumsq: &mut T::Real,
) {
    T::lassq(&gather(n, x, xo, incx), scale, sumsq);
}

/// One of the four element types `gejsv` is instantiated for.
pub(crate) trait Jsv: Scalar + Number {
    fn nrm2(x: &[Self]) -> Self::Real;
    fn lassq(x: &[Self], scale: &mut Self::Real, sumsq: &mut Self::Real);
    /// `IDAMAX` / `IZAMAX` (1-based).
    fn iamax(x: &[Self]) -> usize;
    fn geqrf(
        m: i32,
        n: i32,
        a: &mut [Self],
        lda: i32,
        tau: &mut [Self],
        work: &mut [Self],
    ) -> Result<()>;
    fn gelqf(
        m: i32,
        n: i32,
        a: &mut [Self],
        lda: i32,
        tau: &mut [Self],
        work: &mut [Self],
    ) -> Result<()>;
    fn orgqr(
        m: i32,
        n: i32,
        k: i32,
        a: &mut [Self],
        lda: i32,
        tau: &[Self],
        work: &mut [Self],
    ) -> Result<()>;
    /// `?ORMQR` / `?UNMQR`; `a` is `nq`-by-`k`, `c` is `m`-by-`n`.
    fn ormqr(
        side: Side,
        trans: Trans,
        m: i32,
        n: i32,
        k: i32,
        a: &[Self],
        lda: i32,
        tau: &[Self],
        c: &mut [Self],
        ldc: i32,
        work: &mut [Self],
    ) -> Result<()>;
    /// `?ORMLQ` / `?UNMLQ`; `a` is `k`-by-`nq`.
    fn ormlq(
        side: Side,
        trans: Trans,
        m: i32,
        n: i32,
        k: i32,
        a: &[Self],
        lda: i32,
        tau: &[Self],
        c: &mut [Self],
        ldc: i32,
        work: &mut [Self],
    ) -> Result<()>;
    fn geqp3(
        m: i32,
        n: i32,
        a: &mut [Self],
        lda: i32,
        jpvt: &mut [i32],
        tau: &mut [Self],
        work: &mut [Self],
        rwork: &mut [Self::Real],
    ) -> Result<()>;
    /// `?LASCL('G', 0, 0, cfrom, cto, m, n, A, lda)`.
    fn lascl_general(
        cfrom: Self::Real,
        cto: Self::Real,
        m: i32,
        n: i32,
        a: &mut [Self],
        lda: i32,
    ) -> Result<()>;
    /// `?LAPMR`: permutes the rows of the `m`-by-`n` matrix `x` (compact, `n`
    /// columns) according to `k`.
    fn lapmr(forwrd: bool, m: i32, n: i32, x: &mut [Self], ldx: i32, k: &mut [i32]);
    /// `?POCON` with `ANORM = 1`.
    fn pocon(
        uplo: Uplo,
        n: i32,
        a: &[Self],
        lda: i32,
        work: &mut [Self],
        rwork: &mut [Self::Real],
        iwork: &mut [i32],
    ) -> Result<Self::Real>;
}

fn fa<T: Number>(x: &[T]) -> FortranArray<T> {
    vector(x)
}

fn back<T: Number>(dst: &mut [T], src: &FortranArray<T>) {
    let len = dst.len().min(src.get_data().len());
    dst[..len].copy_from_slice(&src.get_data()[..len]);
}

/// The part of a workspace a blocked QR / LQ / `ormqr` style callee can use for an `m`-by-`n` problem:
/// its blocking never asks for more than `64 (m + n)` entries, so a longer caller workspace is not copied.
fn wcap(len: usize, m: i32, n: i32) -> usize {
    len.min(64 * (m.max(0).unsigned_abs() as usize + n.max(0).unsigned_abs() as usize) + 4160)
}

macro_rules! impl_jsv {
    ($t:ty, $r:ty, $pfx:expr, $complex:expr, $nrm2:path, $iamax:path, $geqrf:path, $gelqf:path,
     $orgqr:path, $ormqr:path, $ormlq:path, $pocon:path, $geqp3:path, $lapmr:path) => {
        impl Jsv for $t {
            fn nrm2(x: &[Self]) -> $r {
                $nrm2(x.len() as i32, &fa(x), 1)
            }
            fn lassq(x: &[Self], scale: &mut $r, sumsq: &mut $r) {
                if $complex {
                    lassq_generic(
                        x.len() as i32,
                        &fa(x),
                        1,
                        scale,
                        sumsq,
                        |z: Self| [z.real_part().abs(), z.imag_part().abs()],
                        2,
                    );
                } else {
                    lassq_generic(
                        x.len() as i32,
                        &fa(x),
                        1,
                        scale,
                        sumsq,
                        |z: Self| [z.real_part().abs(), 0.0],
                        1,
                    );
                }
            }
            fn iamax(x: &[Self]) -> usize {
                let v = MatRef::new(x, x.len(), x.len(), 1);
                let n = x.len() as i32;
                if $complex {
                    crate::blas::iamax::iamax_complex(
                        n,
                        &v,
                        1,
                        <$r as num_core::Float>::max_value(),
                    ) as usize
                } else {
                    crate::blas::iamax::iamax_real(n, &v, 1) as usize
                }
            }
            fn geqrf(
                m: i32,
                n: i32,
                a: &mut [Self],
                lda: i32,
                tau: &mut [Self],
                work: &mut [Self],
            ) -> Result<()> {
                let mut am = block(a, 0, lda as usize, m as usize, n as usize);
                let (mut t, mut w) = (fa(tau), fa(&work[..wcap(work.len(), m, n)]));
                $geqrf(m, n, &mut am, m.max(1), &mut t, &mut w)?;
                put_block(a, 0, lda as usize, m as usize, n as usize, &am);
                back(tau, &t);
                back(work, &w);
                Ok(())
            }
            fn gelqf(
                m: i32,
                n: i32,
                a: &mut [Self],
                lda: i32,
                tau: &mut [Self],
                work: &mut [Self],
            ) -> Result<()> {
                let mut am = block(a, 0, lda as usize, m as usize, n as usize);
                let (mut t, mut w) = (fa(tau), fa(&work[..wcap(work.len(), m, n)]));
                $gelqf(m, n, &mut am, m.max(1), &mut t, &mut w)?;
                put_block(a, 0, lda as usize, m as usize, n as usize, &am);
                back(tau, &t);
                back(work, &w);
                Ok(())
            }
            fn orgqr(
                m: i32,
                n: i32,
                k: i32,
                a: &mut [Self],
                lda: i32,
                tau: &[Self],
                work: &mut [Self],
            ) -> Result<()> {
                let mut am = block(a, 0, lda as usize, m as usize, n as usize);
                let (t, mut w) = (fa(tau), fa(&work[..wcap(work.len(), m, n)]));
                $orgqr(m, n, k, &mut am, m.max(1), &t, &mut w)?;
                put_block(a, 0, lda as usize, m as usize, n as usize, &am);
                back(work, &w);
                Ok(())
            }
            fn ormqr(
                side: Side,
                trans: Trans,
                m: i32,
                n: i32,
                k: i32,
                a: &[Self],
                lda: i32,
                tau: &[Self],
                c: &mut [Self],
                ldc: i32,
                work: &mut [Self],
            ) -> Result<()> {
                let nq = if side == Side::Left { m } else { n };
                let am = block(a, 0, lda as usize, nq as usize, k as usize);
                let mut cm = block(c, 0, ldc as usize, m as usize, n as usize);
                let (t, mut w) = (fa(tau), fa(&work[..wcap(work.len(), m, n)]));
                $ormqr(
                    side,
                    trans,
                    m,
                    n,
                    k,
                    &am,
                    nq.max(1),
                    &t,
                    &mut cm,
                    m.max(1),
                    &mut w,
                )?;
                put_block(c, 0, ldc as usize, m as usize, n as usize, &cm);
                back(work, &w);
                Ok(())
            }
            fn ormlq(
                side: Side,
                trans: Trans,
                m: i32,
                n: i32,
                k: i32,
                a: &[Self],
                lda: i32,
                tau: &[Self],
                c: &mut [Self],
                ldc: i32,
                work: &mut [Self],
            ) -> Result<()> {
                let nq = if side == Side::Left { m } else { n };
                let am = block(a, 0, lda as usize, k as usize, nq as usize);
                let mut cm = block(c, 0, ldc as usize, m as usize, n as usize);
                let (t, mut w) = (fa(tau), fa(&work[..wcap(work.len(), m, n)]));
                $ormlq(
                    side,
                    trans,
                    m,
                    n,
                    k,
                    &am,
                    k.max(1),
                    &t,
                    &mut cm,
                    m.max(1),
                    &mut w,
                )?;
                put_block(c, 0, ldc as usize, m as usize, n as usize, &cm);
                back(work, &w);
                Ok(())
            }
            fn geqp3(
                m: i32,
                n: i32,
                a: &mut [Self],
                lda: i32,
                jpvt: &mut [i32],
                tau: &mut [Self],
                work: &mut [Self],
                rwork: &mut [$r],
            ) -> Result<()> {
                let mut am = block(a, 0, lda as usize, m as usize, n as usize);
                let mut jp = FortranArray::new(jpvt, &[jpvt.len().max(1)]);
                let (mut t, mut w, mut rw) =
                    (fa(tau), fa(&work[..wcap(work.len(), m, n)]), fa(rwork));
                $geqp3(m, n, &mut am, m.max(1), &mut jp, &mut t, &mut w, &mut rw)?;
                put_block(a, 0, lda as usize, m as usize, n as usize, &am);
                jpvt.copy_from_slice(&jp.get_data()[..jpvt.len()]);
                back(tau, &t);
                back(work, &w);
                back(rwork, &rw);
                Ok(())
            }
            fn lascl_general(
                cfrom: $r,
                cto: $r,
                m: i32,
                n: i32,
                a: &mut [Self],
                lda: i32,
            ) -> Result<()> {
                let mut am = block(a, 0, lda as usize, m as usize, n as usize);
                crate::lascl::lascl(
                    crate::options::MatrixType::General,
                    0,
                    0,
                    cfrom,
                    cto,
                    m,
                    n,
                    &mut am,
                    m.max(1),
                    <$r as crate::helpers::jacobi::Ops>::safe_min(),
                )?;
                put_block(a, 0, lda as usize, m as usize, n as usize, &am);
                Ok(())
            }

            fn lapmr(forwrd: bool, m: i32, n: i32, x: &mut [Self], ldx: i32, k: &mut [i32]) {
                let mut xm = block(x, 0, ldx as usize, m as usize, n as usize);
                let mut kk = FortranArray::new(&k[..], &[k.len().max(1)]);
                $lapmr(forwrd, m, n, &mut xm, m.max(1), &mut kk);
                put_block(x, 0, ldx as usize, m as usize, n as usize, &xm);
                k.copy_from_slice(&kk.get_data()[..k.len()]);
            }

            fn pocon(
                uplo: Uplo,
                n: i32,
                a: &[Self],
                lda: i32,
                work: &mut [Self],
                rwork: &mut [$r],
                iwork: &mut [i32],
            ) -> Result<$r> {
                let am = block(a, 0, lda as usize, n as usize, n as usize);
                let (mut w, mut rw) = (fa(work), fa(rwork));
                let il_ = (n.max(1) as usize).min(iwork.len().max(1));
                let ik_ = il_.min(iwork.len());
                let mut iw = FortranArray::new(&iwork[..ik_], &[il_]);
                let r = $pocon(uplo, n, &am, n.max(1), &mut w, &mut rw, &mut iw)?;
                iwork[..ik_].copy_from_slice(&iw.get_data()[..ik_]);
                back(work, &w);
                back(rwork, &rw);
                Ok(r)
            }
        }
    };
}

fn geqp3_s(
    m: i32,
    n: i32,
    a: &mut FortranArray<f32>,
    lda: i32,
    jp: &mut FortranArray<i32>,
    t: &mut FortranArray<f32>,
    w: &mut FortranArray<f32>,
    _rw: &mut FortranArray<f32>,
) -> Result<()> {
    sgeqp3(m, n, a, lda, jp, t, w)
}
fn geqp3_d(
    m: i32,
    n: i32,
    a: &mut FortranArray<f64>,
    lda: i32,
    jp: &mut FortranArray<i32>,
    t: &mut FortranArray<f64>,
    w: &mut FortranArray<f64>,
    _rw: &mut FortranArray<f64>,
) -> Result<()> {
    dgeqp3(m, n, a, lda, jp, t, w)
}
fn geqp3_c(
    m: i32,
    n: i32,
    a: &mut FortranArray<Complex<f32>>,
    lda: i32,
    jp: &mut FortranArray<i32>,
    t: &mut FortranArray<Complex<f32>>,
    w: &mut FortranArray<Complex<f32>>,
    rw: &mut FortranArray<f32>,
) -> Result<()> {
    cgeqp3(m, n, a, lda, jp, t, w, rw)
}
fn geqp3_z(
    m: i32,
    n: i32,
    a: &mut FortranArray<Complex<f64>>,
    lda: i32,
    jp: &mut FortranArray<i32>,
    t: &mut FortranArray<Complex<f64>>,
    w: &mut FortranArray<Complex<f64>>,
    rw: &mut FortranArray<f64>,
) -> Result<()> {
    zgeqp3(m, n, a, lda, jp, t, w, rw)
}
fn pocon_s(
    u: Uplo,
    n: i32,
    a: &FortranArray<f32>,
    lda: i32,
    w: &mut FortranArray<f32>,
    _rw: &mut FortranArray<f32>,
    iw: &mut FortranArray<i32>,
) -> Result<f32> {
    spocon(u, n, a, lda, 1.0, w, iw)
}
fn pocon_d(
    u: Uplo,
    n: i32,
    a: &FortranArray<f64>,
    lda: i32,
    w: &mut FortranArray<f64>,
    _rw: &mut FortranArray<f64>,
    iw: &mut FortranArray<i32>,
) -> Result<f64> {
    dpocon(u, n, a, lda, 1.0, w, iw)
}
fn pocon_c(
    u: Uplo,
    n: i32,
    a: &FortranArray<Complex<f32>>,
    lda: i32,
    w: &mut FortranArray<Complex<f32>>,
    rw: &mut FortranArray<f32>,
    _iw: &mut FortranArray<i32>,
) -> Result<f32> {
    cpocon(u, n, a, lda, 1.0, w, rw)
}
fn pocon_z(
    u: Uplo,
    n: i32,
    a: &FortranArray<Complex<f64>>,
    lda: i32,
    w: &mut FortranArray<Complex<f64>>,
    rw: &mut FortranArray<f64>,
    _iw: &mut FortranArray<i32>,
) -> Result<f64> {
    zpocon(u, n, a, lda, 1.0, w, rw)
}

impl_jsv!(
    f32,
    f32,
    'S',
    false,
    crate::blas::nrm2::snrm2,
    crate::blas::iamax::isamax,
    sgeqrf,
    sgelqf,
    sorgqr,
    sormqr,
    sormlq,
    pocon_s,
    geqp3_s,
    crate::lapmr::slapmr
);
impl_jsv!(
    f64,
    f64,
    'D',
    false,
    crate::blas::nrm2::dnrm2,
    crate::blas::iamax::idamax,
    dgeqrf,
    dgelqf,
    dorgqr,
    dormqr,
    dormlq,
    pocon_d,
    geqp3_d,
    crate::lapmr::dlapmr
);
impl_jsv!(
    Complex<f32>,
    f32,
    'C',
    true,
    crate::blas::nrm2::scnrm2,
    crate::blas::iamax::icamax,
    cgeqrf,
    cgelqf,
    cungqr,
    cunmqr,
    cunmlq,
    pocon_c,
    geqp3_c,
    crate::lapmr::clapmr
);
impl_jsv!(
    Complex<f64>,
    f64,
    'Z',
    true,
    crate::blas::nrm2::dznrm2,
    crate::blas::iamax::izamax,
    zgeqrf,
    zgelqf,
    zungqr,
    zunmqr,
    zunmlq,
    pocon_z,
    geqp3_z,
    crate::lapmr::zlapmr
);
