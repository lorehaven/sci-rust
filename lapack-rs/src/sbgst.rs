//! Reduces a generalized symmetric-definite band eigenproblem: `sbgst`, `hbgst`.
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! Reduces `A·x = λ·B·x` with `A` real symmetric (complex Hermitian, `hbgst`)
//! and `B` positive definite, both banded, to the standard form
//! `C·y = λ·y`, using the split Cholesky factor of `B` computed by `pbstf`.
//! `C` has the same bandwidth as `A`. Optionally forms the transformation
//! matrix `X` that turns the eigenvectors of `C` into those of the original
//! problem.
//!
//! # Arguments
//! - `vect`: [`BandVect::NoQ`] or [`BandVect::Form`] (`X` is formed).
//! - `uplo`, `n`, `ka`, `kb`, `ab`, `ldab`, `bb`, `ldbb`: The matrices;
//!   `ab` is overwritten by `C`.
//! - `x`, `ldx`: `[out]` the transformation matrix when `vect` is `Form`.
//! - `work` (and `rwork`, complex): `2n` entries in total.
//!
//! # Note
//! The body of the two reductions was generated from the reference source
//! by a statement translator and then checked against the reference.
//!
//! # Errors
//! `vect` (1, `Update` is rejected), `n` (3), `ka` (4), `kb` (5), `ldab` (7),
//! `ldbb` (9), `ldx` (11).

#![allow(
    clippy::assign_op_pattern,
    clippy::branches_sharing_code,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    clippy::cognitive_complexity,
    clippy::float_cmp,
    clippy::if_not_else,
    clippy::if_same_then_else,
    clippy::many_single_char_names,
    clippy::missing_const_for_fn,
    clippy::needless_late_init,
    clippy::needless_range_loop,
    clippy::range_minus_one,
    clippy::range_plus_one,
    clippy::semicolon_if_nothing_returned,
    clippy::similar_names,
    clippy::suboptimal_flops,
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::type_complexity,
    clippy::unnecessary_wraps,
    clippy::useless_let_if_seq,
    clippy::missing_panics_doc,
    clippy::manual_midpoint,
    clippy::option_as_ref_deref
)]

use fortran_array::prelude::*;
use num::complex::Complex;

use crate::blas::ger::ger;
use crate::blas::rot::{crot, drot, srot, zrot};
use crate::error::{LapackError, Result};
use crate::helpers::blocks::{block, put_block, vget, vput};
use crate::largv::{
    clar2v, clargv, clartv, dlar2v, dlargv, dlartv, slar2v, slargv, slartv, zlar2v, zlargv, zlartv,
};
use crate::lartg::{clartg, dlartg, slartg, zlartg};
use crate::options::{BandVect, Uplo};

type Fa<T> = FortranArray<T>;

struct Kit<T: Number, R: Number> {
    lartg: fn(T, T, &mut R, &mut T, &mut T),
    largv: fn(i32, &mut Fa<T>, i32, &mut Fa<T>, i32, &mut Fa<R>, i32),
    lartv: fn(i32, &mut Fa<T>, i32, &mut Fa<T>, i32, &Fa<R>, &Fa<T>, i32),
    lar2v: fn(i32, &mut Fa<T>, &mut Fa<T>, &mut Fa<T>, i32, &Fa<R>, &Fa<T>, i32),
    rot: fn(i32, &mut Fa<T>, i32, &mut Fa<T>, i32, R, T),
}

fn o1(i: i32) -> usize {
    (i - 1) as usize
}

fn o2<X: Number>(a: &Fa<X>, i: i32, j: i32) -> usize {
    (i - 1) as usize + (j - 1) as usize * a.get_shape()[0]
}

fn imin(a: i32, b: i32) -> i32 {
    a.min(b)
}

fn imax(a: i32, b: i32) -> i32 {
    a.max(b)
}

fn neg<T: Scalar<Real = R> + Number, R: RealScalar>(x: T) -> T {
    x.scale_real(-R::one())
}

fn lartv_w<T: Number, R: Number>(
    kit: &Kit<T, R>,
    n: i32,
    ab: &mut Fa<T>,
    ox: usize,
    incx: i32,
    oy: usize,
    incy: i32,
    c: &Fa<R>,
    oc: usize,
    s: &Fa<T>,
    os: usize,
    incc: i32,
) {
    if n <= 0 {
        return;
    }
    let nu = n as usize;
    let mut xa = vget(ab.get_data(), ox, incx as usize, nu);
    let mut ya = vget(ab.get_data(), oy, incy as usize, nu);
    let ca = vget(c.get_data(), oc, incc as usize, nu);
    let sa = vget(s.get_data(), os, incc as usize, nu);
    (kit.lartv)(n, &mut xa, 1, &mut ya, 1, &ca, &sa, 1);
    vput(ab.get_data_mut(), ox, incx as usize, nu, &xa);
    vput(ab.get_data_mut(), oy, incy as usize, nu, &ya);
}

/// `y` and `c` live in one array (the real routines).
fn largv_w<R: Number>(
    kit: &Kit<R, R>,
    n: i32,
    x: &mut Fa<R>,
    ox: usize,
    incx: i32,
    y: &mut Fa<R>,
    oy: usize,
    incy: i32,
    oc: usize,
    incc: i32,
) {
    if n <= 0 {
        return;
    }
    let nu = n as usize;
    let mut xa = vget(x.get_data(), ox, incx as usize, nu);
    let mut ya = vget(y.get_data(), oy, incy as usize, nu);
    let mut ca = vget(y.get_data(), oc, incc as usize, nu);
    (kit.largv)(n, &mut xa, 1, &mut ya, 1, &mut ca, 1);
    vput(x.get_data_mut(), ox, incx as usize, nu, &xa);
    vput(y.get_data_mut(), oy, incy as usize, nu, &ya);
    vput(y.get_data_mut(), oc, incc as usize, nu, &ca);
}

/// `y` and `c` in different arrays (the complex routines).
fn largv_w2<T: Number, R: Number>(
    kit: &Kit<T, R>,
    n: i32,
    x: &mut Fa<T>,
    ox: usize,
    incx: i32,
    y: &mut Fa<T>,
    oy: usize,
    incy: i32,
    c: &mut Fa<R>,
    oc: usize,
    incc: i32,
) {
    if n <= 0 {
        return;
    }
    let nu = n as usize;
    let mut xa = vget(x.get_data(), ox, incx as usize, nu);
    let mut ya = vget(y.get_data(), oy, incy as usize, nu);
    let mut ca = vget(c.get_data(), oc, incc as usize, nu);
    (kit.largv)(n, &mut xa, 1, &mut ya, 1, &mut ca, 1);
    vput(x.get_data_mut(), ox, incx as usize, nu, &xa);
    vput(y.get_data_mut(), oy, incy as usize, nu, &ya);
    vput(c.get_data_mut(), oc, incc as usize, nu, &ca);
}

fn lar2v_w<T: Number, R: Number>(
    kit: &Kit<T, R>,
    n: i32,
    ab: &mut Fa<T>,
    ox: usize,
    oy: usize,
    oz: usize,
    inc: i32,
    c: &Fa<R>,
    oc: usize,
    s: &Fa<T>,
    os: usize,
    incc: i32,
) {
    if n <= 0 {
        return;
    }
    let nu = n as usize;
    let mut xa = vget(ab.get_data(), ox, inc as usize, nu);
    let mut ya = vget(ab.get_data(), oy, inc as usize, nu);
    let mut za = vget(ab.get_data(), oz, inc as usize, nu);
    let ca = vget(c.get_data(), oc, incc as usize, nu);
    let sa = vget(s.get_data(), os, incc as usize, nu);
    (kit.lar2v)(n, &mut xa, &mut ya, &mut za, 1, &ca, &sa, 1);
    vput(ab.get_data_mut(), ox, inc as usize, nu, &xa);
    vput(ab.get_data_mut(), oy, inc as usize, nu, &ya);
    vput(ab.get_data_mut(), oz, inc as usize, nu, &za);
}

fn rot_w<T: Number, R: Number>(
    kit: &Kit<T, R>,
    n: i32,
    x: &mut Fa<T>,
    ox: usize,
    incx: i32,
    oy: usize,
    incy: i32,
    c: R,
    s: T,
) {
    if n <= 0 {
        return;
    }
    let nu = n as usize;
    let mut xa = vget(x.get_data(), ox, incx as usize, nu);
    let mut ya = vget(x.get_data(), oy, incy as usize, nu);
    (kit.rot)(n, &mut xa, 1, &mut ya, 1, c, s);
    vput(x.get_data_mut(), ox, incx as usize, nu, &xa);
    vput(x.get_data_mut(), oy, incy as usize, nu, &ya);
}

fn scal_w<T: Scalar<Real = R> + Number, R: RealScalar>(
    n: i32,
    alpha: R,
    x: &mut Fa<T>,
    ox: usize,
    inc: i32,
) {
    for k in 0..n.max(0) as usize {
        let p = ox + k * inc as usize;
        x.get_data_mut()[p] = x.get_data()[p].scale_real(alpha);
    }
}

fn lacgv_w<T: Scalar + Number>(n: i32, x: &mut Fa<T>, ox: usize, inc: i32) {
    for k in 0..n.max(0) as usize {
        let p = ox + k * inc as usize;
        x.get_data_mut()[p] = x.get_data()[p].conjugate();
    }
}

/// `A(oa..) := alpha*x*y(^H) + A` with `x` and `A` both in `xa`, ld `lda`.
fn ger_w<T: Scalar + Number>(
    conj: bool,
    m: i32,
    n: i32,
    alpha: T,
    xa: &mut Fa<T>,
    ox: usize,
    incx: i32,
    y: &Fa<T>,
    oy: usize,
    incy: i32,
    oa: usize,
    lda: i32,
) {
    if m <= 0 || n <= 0 {
        return;
    }
    let (mu, nu) = (m as usize, n as usize);
    let xv = vget(xa.get_data(), ox, incx as usize, mu);
    let yv = vget(y.get_data(), oy, incy as usize, nu);
    let mut am = block(xa.get_data(), oa, lda as usize, mu, nu);
    let _ = ger(conj, m, n, alpha, &xv, 1, &yv, 1, &mut am, m);
    put_block(xa.get_data_mut(), oa, lda as usize, mu, nu, &am);
}

#[allow(
    unused_assignments,
    unused_mut,
    unused_variables,
    unreachable_code,
    unused_parens,
    clippy::all,
    clippy::pedantic,
    clippy::nursery
)]
fn sbgst_real<R: RealScalar + Number>(
    kit: &Kit<R, R>,
    wantx: bool,
    upper: bool,
    n: i32,
    ka: i32,
    kb: i32,
    mut ab: &mut Fa<R>,
    bb: &Fa<R>,
    ldbb: i32,
    mut x: &mut Fa<R>,
    ldx: i32,
    mut work: &mut Fa<R>,
    ldab: i32,
) {
    let (zero, one) = (R::zero(), R::one());
    let fr = |v: i32| -> R { R::from(v).expect("fits") };
    let lit = |v: f64| -> R { R::from(v).expect("fits") };
    let ka1 = ka + 1;
    let kb1 = kb + 1;
    let mut i: i32 = 0;
    let mut i0: i32 = 0;
    let mut i1: i32 = 0;
    let mut i2: i32 = 0;
    let mut inca: i32 = 0;
    let mut j: i32 = 0;
    let mut j1: i32 = 0;
    let mut j1t: i32 = 0;
    let mut j2: i32 = 0;
    let mut j2t: i32 = 0;
    let mut k: i32 = 0;
    let mut kbt: i32 = 0;
    let mut l: i32 = 0;
    let mut m: i32 = 0;
    let mut nr: i32 = 0;
    let mut nrt: i32 = 0;
    let mut nx: i32 = 0;
    let (mut bii, mut ra, mut ra1, mut t_) = (zero, zero, zero, zero);
    let mut update: bool;
    inca = (ldab * ka1);
    if wantx {
        for jj_ in 1..=n {
            for ii_ in 1..=n {
                x[(ii_, jj_)] = if ii_ == jj_ { one } else { zero };
            }
        }
    }
    m = ((n + kb) / 2);
    update = true;
    i = (n + 1);
    'l10: loop {
        'l480: {
            if update {
                i = (i - 1);
                kbt = imin(kb, (i - 1));
                i0 = (i - 1);
                i1 = imin(n, (i + ka));
                i2 = ((i - kbt) + ka1);
                if (i < (m + 1)) {
                    update = false;
                    i = (i + 1);
                    i0 = m;
                    if (ka == 0) {
                        break 'l480;
                    }
                    continue 'l10;
                }
            } else {
                i = (i + ka);
                if (i > (n - 1)) {
                    break 'l480;
                }
            }
            if upper {
                if update {
                    bii = bb[(kb1, i)];
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (i, i1, 1);
                        j = lo_;
                        while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                            ab[(((i - j) + ka1), j)] = (ab[(((i - j) + ka1), j)] / bii);
                            j += st_;
                        }
                    }
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (imax(1, (i - ka)), i, 1);
                        j = lo_;
                        while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                            ab[(((j - i) + ka1), i)] = (ab[(((j - i) + ka1), i)] / bii);
                            j += st_;
                        }
                    }
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = ((i - kbt), (i - 1), 1);
                        k = lo_;
                        while (st_ > 0 && k <= hi_) || (st_ < 0 && k >= hi_) {
                            {
                                let (lo_, hi_, st_): (i32, i32, i32) = ((i - kbt), k, 1);
                                j = lo_;
                                while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                                    ab[(((j - k) + ka1), k)] = (((ab[(((j - k) + ka1), k)]
                                        - (bb[(((j - i) + kb1), i)] * ab[(((k - i) + ka1), i)]))
                                        - (bb[(((k - i) + kb1), i)] * ab[(((j - i) + ka1), i)]))
                                        + ((ab[(ka1, i)] * bb[(((j - i) + kb1), i)])
                                            * bb[(((k - i) + kb1), i)]));
                                    j += st_;
                                }
                            }
                            {
                                let (lo_, hi_, st_): (i32, i32, i32) =
                                    (imax(1, (i - ka)), ((i - kbt) - 1), 1);
                                j = lo_;
                                while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                                    ab[(((j - k) + ka1), k)] = (ab[(((j - k) + ka1), k)]
                                        - (bb[(((k - i) + kb1), i)] * ab[(((j - i) + ka1), i)]));
                                    j += st_;
                                }
                            }
                            k += st_;
                        }
                    }
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (i, i1, 1);
                        j = lo_;
                        while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                            {
                                let (lo_, hi_, st_): (i32, i32, i32) =
                                    (imax((j - ka), (i - kbt)), (i - 1), 1);
                                k = lo_;
                                while (st_ > 0 && k <= hi_) || (st_ < 0 && k >= hi_) {
                                    ab[(((k - j) + ka1), j)] = (ab[(((k - j) + ka1), j)]
                                        - (bb[(((k - i) + kb1), i)] * ab[(((i - j) + ka1), j)]));
                                    k += st_;
                                }
                            }
                            j += st_;
                        }
                    }
                    if wantx {
                        {
                            let ox = o2(&x, (m + 1), i);
                            let al_ = (one / bii);
                            scal_w((n - m), al_, &mut x, ox, 1);
                        }
                        if (kbt > 0) {
                            {
                                let (ox, oy, oa) = (
                                    o2(&x, (m + 1), i),
                                    o2(&bb, (kb1 - kbt), i),
                                    o2(&x, (m + 1), (i - kbt)),
                                );
                                let al_ = -(one);
                                ger_w(false, (n - m), kbt, al_, &mut x, ox, 1, &bb, oy, 1, oa, ldx);
                            }
                        }
                    }
                    ra1 = ab[(((i - i1) + ka1), i1)];
                }
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, (kb - 1), 1);
                    k = lo_;
                    while (st_ > 0 && k <= hi_) || (st_ < 0 && k >= hi_) {
                        if update {
                            if ((((i - k) + ka) < n) && ((i - k) > 1)) {
                                {
                                    let (mut c_, mut s_, mut r_) = (zero, zero, zero);
                                    let (f_, g_) = (ab[((k + 1), ((i - k) + ka))], ra1);
                                    (kit.lartg)(f_, g_, &mut c_, &mut s_, &mut r_);
                                    work[((((n + i) - k) + ka) - m)] = c_;
                                    work[(((i - k) + ka) - m)] = s_;
                                    ra = r_;
                                }
                                t_ = -(bb[((kb1 - k), i)] * ra1);
                                work[(i - k)] = ((work[((((n + i) - k) + ka) - m)] * t_)
                                    - (work[(((i - k) + ka) - m)] * ab[(1, ((i - k) + ka))]));
                                ab[(1, ((i - k) + ka))] = ((work[(((i - k) + ka) - m)] * t_)
                                    + (work[((((n + i) - k) + ka) - m)] * ab[(1, ((i - k) + ka))]));
                                ra1 = ra;
                            }
                        }
                        j2 = (((i - k) - 1) + (imax(1, ((k - i0) + 2)) * ka1));
                        nr = (((n - j2) + ka) / ka1);
                        j1 = (j2 + ((nr - 1) * ka1));
                        if update {
                            j2t = imax(j2, (((i + (2 * ka)) - k) + 1));
                        } else {
                            j2t = j2;
                        }
                        nrt = (((n - j2t) + ka) / ka1);
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) = (j2t, j1, ka1);
                            j = lo_;
                            while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                                work[(j - m)] = (work[(j - m)] * ab[(1, (j + 1))]);
                                ab[(1, (j + 1))] = (work[((n + j) - m)] * ab[(1, (j + 1))]);
                                j += st_;
                            }
                        }
                        if (nrt > 0) {
                            {
                                let (ox, oy, oc) =
                                    (o2(&ab, 1, j2t), o1((j2t - m)), o1(((n + j2t) - m)));
                                largv_w(kit, nrt, &mut ab, ox, inca, &mut work, oy, ka1, oc, ka1);
                            }
                        }
                        if (nr > 0) {
                            {
                                let (lo_, hi_, st_): (i32, i32, i32) = (1, (ka - 1), 1);
                                l = lo_;
                                while (st_ > 0 && l <= hi_) || (st_ < 0 && l >= hi_) {
                                    {
                                        let (ox, oy, oc, os) = (
                                            o2(&ab, (ka1 - l), j2),
                                            o2(&ab, (ka - l), (j2 + 1)),
                                            o1(((n + j2) - m)),
                                            o1((j2 - m)),
                                        );
                                        lartv_w(
                                            kit, nr, &mut ab, ox, inca, oy, inca, &work, oc, &work,
                                            os, ka1,
                                        );
                                    }
                                    l += st_;
                                }
                            }
                            {
                                let (ox, oy, oz, oc, os) = (
                                    o2(&ab, ka1, j2),
                                    o2(&ab, ka1, (j2 + 1)),
                                    o2(&ab, ka, (j2 + 1)),
                                    o1(((n + j2) - m)),
                                    o1((j2 - m)),
                                );
                                lar2v_w(
                                    kit, nr, &mut ab, ox, oy, oz, inca, &work, oc, &work, os, ka1,
                                );
                            }
                        }
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) = ((ka - 1), ((kb - k) + 1), -(1));
                            l = lo_;
                            while (st_ > 0 && l <= hi_) || (st_ < 0 && l >= hi_) {
                                nrt = (((n - j2) + l) / ka1);
                                if (nrt > 0) {
                                    {
                                        let (ox, oy, oc, os) = (
                                            o2(&ab, l, ((j2 + ka1) - l)),
                                            o2(&ab, (l + 1), ((j2 + ka1) - l)),
                                            o1(((n + j2) - m)),
                                            o1((j2 - m)),
                                        );
                                        lartv_w(
                                            kit, nrt, &mut ab, ox, inca, oy, inca, &work, oc,
                                            &work, os, ka1,
                                        );
                                    }
                                }
                                l += st_;
                            }
                        }
                        if wantx {
                            {
                                let (lo_, hi_, st_): (i32, i32, i32) = (j2, j1, ka1);
                                j = lo_;
                                while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                                    {
                                        let (ox, oy) =
                                            (o2(&x, (m + 1), j), o2(&x, (m + 1), (j + 1)));
                                        let (c_, s_) = (work[((n + j) - m)], work[(j - m)]);
                                        rot_w(kit, (n - m), &mut x, ox, 1, oy, 1, c_, s_);
                                    }
                                    j += st_;
                                }
                            }
                        }
                        k += st_;
                    }
                }
                if update {
                    if ((i2 <= n) && (kbt > 0)) {
                        work[(i - kbt)] = -(bb[((kb1 - kbt), i)] * ra1);
                    }
                }
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (kb, 1, -(1));
                    k = lo_;
                    while (st_ > 0 && k <= hi_) || (st_ < 0 && k >= hi_) {
                        if update {
                            j2 = (((i - k) - 1) + (imax(2, ((k - i0) + 1)) * ka1));
                        } else {
                            j2 = (((i - k) - 1) + (imax(1, ((k - i0) + 1)) * ka1));
                        }
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) = ((kb - k), 1, -(1));
                            l = lo_;
                            while (st_ > 0 && l <= hi_) || (st_ < 0 && l >= hi_) {
                                nrt = ((((n - j2) + ka) + l) / ka1);
                                if (nrt > 0) {
                                    {
                                        let (ox, oy, oc, os) = (
                                            o2(&ab, l, ((j2 - l) + 1)),
                                            o2(&ab, (l + 1), ((j2 - l) + 1)),
                                            o1(((n + j2) - ka)),
                                            o1((j2 - ka)),
                                        );
                                        lartv_w(
                                            kit, nrt, &mut ab, ox, inca, oy, inca, &work, oc,
                                            &work, os, ka1,
                                        );
                                    }
                                }
                                l += st_;
                            }
                        }
                        nr = (((n - j2) + ka) / ka1);
                        j1 = (j2 + ((nr - 1) * ka1));
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) = (j1, j2, -(ka1));
                            j = lo_;
                            while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                                work[j] = work[(j - ka)];
                                work[(n + j)] = work[((n + j) - ka)];
                                j += st_;
                            }
                        }
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) = (j2, j1, ka1);
                            j = lo_;
                            while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                                work[j] = (work[j] * ab[(1, (j + 1))]);
                                ab[(1, (j + 1))] = (work[(n + j)] * ab[(1, (j + 1))]);
                                j += st_;
                            }
                        }
                        if update {
                            if (((i - k) < (n - ka)) && (k <= kbt)) {
                                work[((i - k) + ka)] = work[(i - k)];
                            }
                        }
                        k += st_;
                    }
                }
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (kb, 1, -(1));
                    k = lo_;
                    while (st_ > 0 && k <= hi_) || (st_ < 0 && k >= hi_) {
                        j2 = (((i - k) - 1) + (imax(1, ((k - i0) + 1)) * ka1));
                        nr = (((n - j2) + ka) / ka1);
                        j1 = (j2 + ((nr - 1) * ka1));
                        if (nr > 0) {
                            {
                                let (ox, oy, oc) = (o2(&ab, 1, j2), o1(j2), o1((n + j2)));
                                largv_w(kit, nr, &mut ab, ox, inca, &mut work, oy, ka1, oc, ka1);
                            }
                            {
                                let (lo_, hi_, st_): (i32, i32, i32) = (1, (ka - 1), 1);
                                l = lo_;
                                while (st_ > 0 && l <= hi_) || (st_ < 0 && l >= hi_) {
                                    {
                                        let (ox, oy, oc, os) = (
                                            o2(&ab, (ka1 - l), j2),
                                            o2(&ab, (ka - l), (j2 + 1)),
                                            o1((n + j2)),
                                            o1(j2),
                                        );
                                        lartv_w(
                                            kit, nr, &mut ab, ox, inca, oy, inca, &work, oc, &work,
                                            os, ka1,
                                        );
                                    }
                                    l += st_;
                                }
                            }
                            {
                                let (ox, oy, oz, oc, os) = (
                                    o2(&ab, ka1, j2),
                                    o2(&ab, ka1, (j2 + 1)),
                                    o2(&ab, ka, (j2 + 1)),
                                    o1((n + j2)),
                                    o1(j2),
                                );
                                lar2v_w(
                                    kit, nr, &mut ab, ox, oy, oz, inca, &work, oc, &work, os, ka1,
                                );
                            }
                        }
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) = ((ka - 1), ((kb - k) + 1), -(1));
                            l = lo_;
                            while (st_ > 0 && l <= hi_) || (st_ < 0 && l >= hi_) {
                                nrt = (((n - j2) + l) / ka1);
                                if (nrt > 0) {
                                    {
                                        let (ox, oy, oc, os) = (
                                            o2(&ab, l, ((j2 + ka1) - l)),
                                            o2(&ab, (l + 1), ((j2 + ka1) - l)),
                                            o1((n + j2)),
                                            o1(j2),
                                        );
                                        lartv_w(
                                            kit, nrt, &mut ab, ox, inca, oy, inca, &work, oc,
                                            &work, os, ka1,
                                        );
                                    }
                                }
                                l += st_;
                            }
                        }
                        if wantx {
                            {
                                let (lo_, hi_, st_): (i32, i32, i32) = (j2, j1, ka1);
                                j = lo_;
                                while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                                    {
                                        let (ox, oy) =
                                            (o2(&x, (m + 1), j), o2(&x, (m + 1), (j + 1)));
                                        let (c_, s_) = (work[(n + j)], work[j]);
                                        rot_w(kit, (n - m), &mut x, ox, 1, oy, 1, c_, s_);
                                    }
                                    j += st_;
                                }
                            }
                        }
                        k += st_;
                    }
                }
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, (kb - 1), 1);
                    k = lo_;
                    while (st_ > 0 && k <= hi_) || (st_ < 0 && k >= hi_) {
                        j2 = (((i - k) - 1) + (imax(1, ((k - i0) + 2)) * ka1));
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) = ((kb - k), 1, -(1));
                            l = lo_;
                            while (st_ > 0 && l <= hi_) || (st_ < 0 && l >= hi_) {
                                nrt = (((n - j2) + l) / ka1);
                                if (nrt > 0) {
                                    {
                                        let (ox, oy, oc, os) = (
                                            o2(&ab, l, ((j2 + ka1) - l)),
                                            o2(&ab, (l + 1), ((j2 + ka1) - l)),
                                            o1(((n + j2) - m)),
                                            o1((j2 - m)),
                                        );
                                        lartv_w(
                                            kit, nrt, &mut ab, ox, inca, oy, inca, &work, oc,
                                            &work, os, ka1,
                                        );
                                    }
                                }
                                l += st_;
                            }
                        }
                        k += st_;
                    }
                }
                if (kb > 1) {
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) =
                            ((n - 1), (((i - kb) + (2 * ka)) + 1), -(1));
                        j = lo_;
                        while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                            work[((n + j) - m)] = work[(((n + j) - ka) - m)];
                            work[(j - m)] = work[((j - ka) - m)];
                            j += st_;
                        }
                    }
                }
            } else {
                if update {
                    bii = bb[(1, i)];
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (i, i1, 1);
                        j = lo_;
                        while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                            ab[(((j - i) + 1), i)] = (ab[(((j - i) + 1), i)] / bii);
                            j += st_;
                        }
                    }
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (imax(1, (i - ka)), i, 1);
                        j = lo_;
                        while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                            ab[(((i - j) + 1), j)] = (ab[(((i - j) + 1), j)] / bii);
                            j += st_;
                        }
                    }
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = ((i - kbt), (i - 1), 1);
                        k = lo_;
                        while (st_ > 0 && k <= hi_) || (st_ < 0 && k >= hi_) {
                            {
                                let (lo_, hi_, st_): (i32, i32, i32) = ((i - kbt), k, 1);
                                j = lo_;
                                while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                                    ab[(((k - j) + 1), j)] = (((ab[(((k - j) + 1), j)]
                                        - (bb[(((i - j) + 1), j)] * ab[(((i - k) + 1), k)]))
                                        - (bb[(((i - k) + 1), k)] * ab[(((i - j) + 1), j)]))
                                        + ((ab[(1, i)] * bb[(((i - j) + 1), j)])
                                            * bb[(((i - k) + 1), k)]));
                                    j += st_;
                                }
                            }
                            {
                                let (lo_, hi_, st_): (i32, i32, i32) =
                                    (imax(1, (i - ka)), ((i - kbt) - 1), 1);
                                j = lo_;
                                while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                                    ab[(((k - j) + 1), j)] = (ab[(((k - j) + 1), j)]
                                        - (bb[(((i - k) + 1), k)] * ab[(((i - j) + 1), j)]));
                                    j += st_;
                                }
                            }
                            k += st_;
                        }
                    }
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (i, i1, 1);
                        j = lo_;
                        while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                            {
                                let (lo_, hi_, st_): (i32, i32, i32) =
                                    (imax((j - ka), (i - kbt)), (i - 1), 1);
                                k = lo_;
                                while (st_ > 0 && k <= hi_) || (st_ < 0 && k >= hi_) {
                                    ab[(((j - k) + 1), k)] = (ab[(((j - k) + 1), k)]
                                        - (bb[(((i - k) + 1), k)] * ab[(((j - i) + 1), i)]));
                                    k += st_;
                                }
                            }
                            j += st_;
                        }
                    }
                    if wantx {
                        {
                            let ox = o2(&x, (m + 1), i);
                            let al_ = (one / bii);
                            scal_w((n - m), al_, &mut x, ox, 1);
                        }
                        if (kbt > 0) {
                            {
                                let (ox, oy, oa) = (
                                    o2(&x, (m + 1), i),
                                    o2(&bb, (kbt + 1), (i - kbt)),
                                    o2(&x, (m + 1), (i - kbt)),
                                );
                                let al_ = -(one);
                                ger_w(
                                    false,
                                    (n - m),
                                    kbt,
                                    al_,
                                    &mut x,
                                    ox,
                                    1,
                                    &bb,
                                    oy,
                                    (ldbb - 1),
                                    oa,
                                    ldx,
                                );
                            }
                        }
                    }
                    ra1 = ab[(((i1 - i) + 1), i)];
                }
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, (kb - 1), 1);
                    k = lo_;
                    while (st_ > 0 && k <= hi_) || (st_ < 0 && k >= hi_) {
                        if update {
                            if ((((i - k) + ka) < n) && ((i - k) > 1)) {
                                {
                                    let (mut c_, mut s_, mut r_) = (zero, zero, zero);
                                    let (f_, g_) = (ab[((ka1 - k), i)], ra1);
                                    (kit.lartg)(f_, g_, &mut c_, &mut s_, &mut r_);
                                    work[((((n + i) - k) + ka) - m)] = c_;
                                    work[(((i - k) + ka) - m)] = s_;
                                    ra = r_;
                                }
                                t_ = -(bb[((k + 1), (i - k))] * ra1);
                                work[(i - k)] = ((work[((((n + i) - k) + ka) - m)] * t_)
                                    - (work[(((i - k) + ka) - m)] * ab[(ka1, (i - k))]));
                                ab[(ka1, (i - k))] = ((work[(((i - k) + ka) - m)] * t_)
                                    + (work[((((n + i) - k) + ka) - m)] * ab[(ka1, (i - k))]));
                                ra1 = ra;
                            }
                        }
                        j2 = (((i - k) - 1) + (imax(1, ((k - i0) + 2)) * ka1));
                        nr = (((n - j2) + ka) / ka1);
                        j1 = (j2 + ((nr - 1) * ka1));
                        if update {
                            j2t = imax(j2, (((i + (2 * ka)) - k) + 1));
                        } else {
                            j2t = j2;
                        }
                        nrt = (((n - j2t) + ka) / ka1);
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) = (j2t, j1, ka1);
                            j = lo_;
                            while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                                work[(j - m)] = (work[(j - m)] * ab[(ka1, ((j - ka) + 1))]);
                                ab[(ka1, ((j - ka) + 1))] =
                                    (work[((n + j) - m)] * ab[(ka1, ((j - ka) + 1))]);
                                j += st_;
                            }
                        }
                        if (nrt > 0) {
                            {
                                let (ox, oy, oc) =
                                    (o2(&ab, ka1, (j2t - ka)), o1((j2t - m)), o1(((n + j2t) - m)));
                                largv_w(kit, nrt, &mut ab, ox, inca, &mut work, oy, ka1, oc, ka1);
                            }
                        }
                        if (nr > 0) {
                            {
                                let (lo_, hi_, st_): (i32, i32, i32) = (1, (ka - 1), 1);
                                l = lo_;
                                while (st_ > 0 && l <= hi_) || (st_ < 0 && l >= hi_) {
                                    {
                                        let (ox, oy, oc, os) = (
                                            o2(&ab, (l + 1), (j2 - l)),
                                            o2(&ab, (l + 2), (j2 - l)),
                                            o1(((n + j2) - m)),
                                            o1((j2 - m)),
                                        );
                                        lartv_w(
                                            kit, nr, &mut ab, ox, inca, oy, inca, &work, oc, &work,
                                            os, ka1,
                                        );
                                    }
                                    l += st_;
                                }
                            }
                            {
                                let (ox, oy, oz, oc, os) = (
                                    o2(&ab, 1, j2),
                                    o2(&ab, 1, (j2 + 1)),
                                    o2(&ab, 2, j2),
                                    o1(((n + j2) - m)),
                                    o1((j2 - m)),
                                );
                                lar2v_w(
                                    kit, nr, &mut ab, ox, oy, oz, inca, &work, oc, &work, os, ka1,
                                );
                            }
                        }
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) = ((ka - 1), ((kb - k) + 1), -(1));
                            l = lo_;
                            while (st_ > 0 && l <= hi_) || (st_ < 0 && l >= hi_) {
                                nrt = (((n - j2) + l) / ka1);
                                if (nrt > 0) {
                                    {
                                        let (ox, oy, oc, os) = (
                                            o2(&ab, ((ka1 - l) + 1), j2),
                                            o2(&ab, (ka1 - l), (j2 + 1)),
                                            o1(((n + j2) - m)),
                                            o1((j2 - m)),
                                        );
                                        lartv_w(
                                            kit, nrt, &mut ab, ox, inca, oy, inca, &work, oc,
                                            &work, os, ka1,
                                        );
                                    }
                                }
                                l += st_;
                            }
                        }
                        if wantx {
                            {
                                let (lo_, hi_, st_): (i32, i32, i32) = (j2, j1, ka1);
                                j = lo_;
                                while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                                    {
                                        let (ox, oy) =
                                            (o2(&x, (m + 1), j), o2(&x, (m + 1), (j + 1)));
                                        let (c_, s_) = (work[((n + j) - m)], work[(j - m)]);
                                        rot_w(kit, (n - m), &mut x, ox, 1, oy, 1, c_, s_);
                                    }
                                    j += st_;
                                }
                            }
                        }
                        k += st_;
                    }
                }
                if update {
                    if ((i2 <= n) && (kbt > 0)) {
                        work[(i - kbt)] = -(bb[((kbt + 1), (i - kbt))] * ra1);
                    }
                }
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (kb, 1, -(1));
                    k = lo_;
                    while (st_ > 0 && k <= hi_) || (st_ < 0 && k >= hi_) {
                        if update {
                            j2 = (((i - k) - 1) + (imax(2, ((k - i0) + 1)) * ka1));
                        } else {
                            j2 = (((i - k) - 1) + (imax(1, ((k - i0) + 1)) * ka1));
                        }
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) = ((kb - k), 1, -(1));
                            l = lo_;
                            while (st_ > 0 && l <= hi_) || (st_ < 0 && l >= hi_) {
                                nrt = ((((n - j2) + ka) + l) / ka1);
                                if (nrt > 0) {
                                    {
                                        let (ox, oy, oc, os) = (
                                            o2(&ab, ((ka1 - l) + 1), (j2 - ka)),
                                            o2(&ab, (ka1 - l), ((j2 - ka) + 1)),
                                            o1(((n + j2) - ka)),
                                            o1((j2 - ka)),
                                        );
                                        lartv_w(
                                            kit, nrt, &mut ab, ox, inca, oy, inca, &work, oc,
                                            &work, os, ka1,
                                        );
                                    }
                                }
                                l += st_;
                            }
                        }
                        nr = (((n - j2) + ka) / ka1);
                        j1 = (j2 + ((nr - 1) * ka1));
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) = (j1, j2, -(ka1));
                            j = lo_;
                            while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                                work[j] = work[(j - ka)];
                                work[(n + j)] = work[((n + j) - ka)];
                                j += st_;
                            }
                        }
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) = (j2, j1, ka1);
                            j = lo_;
                            while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                                work[j] = (work[j] * ab[(ka1, ((j - ka) + 1))]);
                                ab[(ka1, ((j - ka) + 1))] =
                                    (work[(n + j)] * ab[(ka1, ((j - ka) + 1))]);
                                j += st_;
                            }
                        }
                        if update {
                            if (((i - k) < (n - ka)) && (k <= kbt)) {
                                work[((i - k) + ka)] = work[(i - k)];
                            }
                        }
                        k += st_;
                    }
                }
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (kb, 1, -(1));
                    k = lo_;
                    while (st_ > 0 && k <= hi_) || (st_ < 0 && k >= hi_) {
                        j2 = (((i - k) - 1) + (imax(1, ((k - i0) + 1)) * ka1));
                        nr = (((n - j2) + ka) / ka1);
                        j1 = (j2 + ((nr - 1) * ka1));
                        if (nr > 0) {
                            {
                                let (ox, oy, oc) = (o2(&ab, ka1, (j2 - ka)), o1(j2), o1((n + j2)));
                                largv_w(kit, nr, &mut ab, ox, inca, &mut work, oy, ka1, oc, ka1);
                            }
                            {
                                let (lo_, hi_, st_): (i32, i32, i32) = (1, (ka - 1), 1);
                                l = lo_;
                                while (st_ > 0 && l <= hi_) || (st_ < 0 && l >= hi_) {
                                    {
                                        let (ox, oy, oc, os) = (
                                            o2(&ab, (l + 1), (j2 - l)),
                                            o2(&ab, (l + 2), (j2 - l)),
                                            o1((n + j2)),
                                            o1(j2),
                                        );
                                        lartv_w(
                                            kit, nr, &mut ab, ox, inca, oy, inca, &work, oc, &work,
                                            os, ka1,
                                        );
                                    }
                                    l += st_;
                                }
                            }
                            {
                                let (ox, oy, oz, oc, os) = (
                                    o2(&ab, 1, j2),
                                    o2(&ab, 1, (j2 + 1)),
                                    o2(&ab, 2, j2),
                                    o1((n + j2)),
                                    o1(j2),
                                );
                                lar2v_w(
                                    kit, nr, &mut ab, ox, oy, oz, inca, &work, oc, &work, os, ka1,
                                );
                            }
                        }
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) = ((ka - 1), ((kb - k) + 1), -(1));
                            l = lo_;
                            while (st_ > 0 && l <= hi_) || (st_ < 0 && l >= hi_) {
                                nrt = (((n - j2) + l) / ka1);
                                if (nrt > 0) {
                                    {
                                        let (ox, oy, oc, os) = (
                                            o2(&ab, ((ka1 - l) + 1), j2),
                                            o2(&ab, (ka1 - l), (j2 + 1)),
                                            o1((n + j2)),
                                            o1(j2),
                                        );
                                        lartv_w(
                                            kit, nrt, &mut ab, ox, inca, oy, inca, &work, oc,
                                            &work, os, ka1,
                                        );
                                    }
                                }
                                l += st_;
                            }
                        }
                        if wantx {
                            {
                                let (lo_, hi_, st_): (i32, i32, i32) = (j2, j1, ka1);
                                j = lo_;
                                while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                                    {
                                        let (ox, oy) =
                                            (o2(&x, (m + 1), j), o2(&x, (m + 1), (j + 1)));
                                        let (c_, s_) = (work[(n + j)], work[j]);
                                        rot_w(kit, (n - m), &mut x, ox, 1, oy, 1, c_, s_);
                                    }
                                    j += st_;
                                }
                            }
                        }
                        k += st_;
                    }
                }
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, (kb - 1), 1);
                    k = lo_;
                    while (st_ > 0 && k <= hi_) || (st_ < 0 && k >= hi_) {
                        j2 = (((i - k) - 1) + (imax(1, ((k - i0) + 2)) * ka1));
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) = ((kb - k), 1, -(1));
                            l = lo_;
                            while (st_ > 0 && l <= hi_) || (st_ < 0 && l >= hi_) {
                                nrt = (((n - j2) + l) / ka1);
                                if (nrt > 0) {
                                    {
                                        let (ox, oy, oc, os) = (
                                            o2(&ab, ((ka1 - l) + 1), j2),
                                            o2(&ab, (ka1 - l), (j2 + 1)),
                                            o1(((n + j2) - m)),
                                            o1((j2 - m)),
                                        );
                                        lartv_w(
                                            kit, nrt, &mut ab, ox, inca, oy, inca, &work, oc,
                                            &work, os, ka1,
                                        );
                                    }
                                }
                                l += st_;
                            }
                        }
                        k += st_;
                    }
                }
                if (kb > 1) {
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) =
                            ((n - 1), (((i - kb) + (2 * ka)) + 1), -(1));
                        j = lo_;
                        while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                            work[((n + j) - m)] = work[(((n + j) - ka) - m)];
                            work[(j - m)] = work[((j - ka) - m)];
                            j += st_;
                        }
                    }
                }
            }
            continue 'l10;
        }
        break 'l10;
    }

    update = true;
    i = 0;
    'l490: loop {
        if update {
            i = (i + 1);
            kbt = imin(kb, (m - i));
            i0 = (i + 1);
            i1 = imax(1, (i - ka));
            i2 = ((i + kbt) - ka1);
            if (i > m) {
                update = false;
                i = (i - 1);
                i0 = (m + 1);
                if (ka == 0) {
                    return;
                }
                continue 'l490;
            }
        } else {
            i = (i - ka);
            if (i < 2) {
                return;
            }
        }
        if (i < (m - kbt)) {
            nx = m;
        } else {
            nx = n;
        }
        if upper {
            if update {
                bii = bb[(kb1, i)];
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (i1, i, 1);
                    j = lo_;
                    while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                        ab[(((j - i) + ka1), i)] = (ab[(((j - i) + ka1), i)] / bii);
                        j += st_;
                    }
                }
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (i, imin(n, (i + ka)), 1);
                    j = lo_;
                    while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                        ab[(((i - j) + ka1), j)] = (ab[(((i - j) + ka1), j)] / bii);
                        j += st_;
                    }
                }
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = ((i + 1), (i + kbt), 1);
                    k = lo_;
                    while (st_ > 0 && k <= hi_) || (st_ < 0 && k >= hi_) {
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) = (k, (i + kbt), 1);
                            j = lo_;
                            while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                                ab[(((k - j) + ka1), j)] = (((ab[(((k - j) + ka1), j)]
                                    - (bb[(((i - j) + kb1), j)] * ab[(((i - k) + ka1), k)]))
                                    - (bb[(((i - k) + kb1), k)] * ab[(((i - j) + ka1), j)]))
                                    + ((ab[(ka1, i)] * bb[(((i - j) + kb1), j)])
                                        * bb[(((i - k) + kb1), k)]));
                                j += st_;
                            }
                        }
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) =
                                (((i + kbt) + 1), imin(n, (i + ka)), 1);
                            j = lo_;
                            while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                                ab[(((k - j) + ka1), j)] = (ab[(((k - j) + ka1), j)]
                                    - (bb[(((i - k) + kb1), k)] * ab[(((i - j) + ka1), j)]));
                                j += st_;
                            }
                        }
                        k += st_;
                    }
                }
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (i1, i, 1);
                    j = lo_;
                    while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) =
                                ((i + 1), imin((j + ka), (i + kbt)), 1);
                            k = lo_;
                            while (st_ > 0 && k <= hi_) || (st_ < 0 && k >= hi_) {
                                ab[(((j - k) + ka1), k)] = (ab[(((j - k) + ka1), k)]
                                    - (bb[(((i - k) + kb1), k)] * ab[(((j - i) + ka1), i)]));
                                k += st_;
                            }
                        }
                        j += st_;
                    }
                }
                if wantx {
                    {
                        let ox = o2(&x, 1, i);
                        let al_ = (one / bii);
                        scal_w(nx, al_, &mut x, ox, 1);
                    }
                    if (kbt > 0) {
                        {
                            let (ox, oy, oa) =
                                (o2(&x, 1, i), o2(&bb, kb, (i + 1)), o2(&x, 1, (i + 1)));
                            let al_ = -(one);
                            ger_w(
                                false,
                                nx,
                                kbt,
                                al_,
                                &mut x,
                                ox,
                                1,
                                &bb,
                                oy,
                                (ldbb - 1),
                                oa,
                                ldx,
                            );
                        }
                    }
                }
                ra1 = ab[(((i1 - i) + ka1), i)];
            }
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, (kb - 1), 1);
                k = lo_;
                while (st_ > 0 && k <= hi_) || (st_ < 0 && k >= hi_) {
                    if update {
                        if ((((i + k) - ka1) > 0) && ((i + k) < m)) {
                            {
                                let (mut c_, mut s_, mut r_) = (zero, zero, zero);
                                let (f_, g_) = (ab[((k + 1), i)], ra1);
                                (kit.lartg)(f_, g_, &mut c_, &mut s_, &mut r_);
                                work[(((n + i) + k) - ka)] = c_;
                                work[((i + k) - ka)] = s_;
                                ra = r_;
                            }
                            t_ = -(bb[((kb1 - k), (i + k))] * ra1);
                            work[(((m - kb) + i) + k)] = ((work[(((n + i) + k) - ka)] * t_)
                                - (work[((i + k) - ka)] * ab[(1, (i + k))]));
                            ab[(1, (i + k))] = ((work[((i + k) - ka)] * t_)
                                + (work[(((n + i) + k) - ka)] * ab[(1, (i + k))]));
                            ra1 = ra;
                        }
                    }
                    j2 = (((i + k) + 1) - (imax(1, (((k + i0) - m) + 1)) * ka1));
                    nr = (((j2 + ka) - 1) / ka1);
                    j1 = (j2 - ((nr - 1) * ka1));
                    if update {
                        j2t = imin(j2, (((i - (2 * ka)) + k) - 1));
                    } else {
                        j2t = j2;
                    }
                    nrt = (((j2t + ka) - 1) / ka1);
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (j1, j2t, ka1);
                        j = lo_;
                        while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                            work[j] = (work[j] * ab[(1, ((j + ka) - 1))]);
                            ab[(1, ((j + ka) - 1))] = (work[(n + j)] * ab[(1, ((j + ka) - 1))]);
                            j += st_;
                        }
                    }
                    if (nrt > 0) {
                        {
                            let (ox, oy, oc) = (o2(&ab, 1, (j1 + ka)), o1(j1), o1((n + j1)));
                            largv_w(kit, nrt, &mut ab, ox, inca, &mut work, oy, ka1, oc, ka1);
                        }
                    }
                    if (nr > 0) {
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) = (1, (ka - 1), 1);
                            l = lo_;
                            while (st_ > 0 && l <= hi_) || (st_ < 0 && l >= hi_) {
                                {
                                    let (ox, oy, oc, os) = (
                                        o2(&ab, (ka1 - l), (j1 + l)),
                                        o2(&ab, (ka - l), (j1 + l)),
                                        o1((n + j1)),
                                        o1(j1),
                                    );
                                    lartv_w(
                                        kit, nr, &mut ab, ox, inca, oy, inca, &work, oc, &work, os,
                                        ka1,
                                    );
                                }
                                l += st_;
                            }
                        }
                        {
                            let (ox, oy, oz, oc, os) = (
                                o2(&ab, ka1, j1),
                                o2(&ab, ka1, (j1 - 1)),
                                o2(&ab, ka, j1),
                                o1((n + j1)),
                                o1(j1),
                            );
                            lar2v_w(
                                kit, nr, &mut ab, ox, oy, oz, inca, &work, oc, &work, os, ka1,
                            );
                        }
                    }
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = ((ka - 1), ((kb - k) + 1), -(1));
                        l = lo_;
                        while (st_ > 0 && l <= hi_) || (st_ < 0 && l >= hi_) {
                            nrt = (((j2 + l) - 1) / ka1);
                            j1t = (j2 - ((nrt - 1) * ka1));
                            if (nrt > 0) {
                                {
                                    let (ox, oy, oc, os) = (
                                        o2(&ab, l, j1t),
                                        o2(&ab, (l + 1), (j1t - 1)),
                                        o1((n + j1t)),
                                        o1(j1t),
                                    );
                                    lartv_w(
                                        kit, nrt, &mut ab, ox, inca, oy, inca, &work, oc, &work,
                                        os, ka1,
                                    );
                                }
                            }
                            l += st_;
                        }
                    }
                    if wantx {
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) = (j1, j2, ka1);
                            j = lo_;
                            while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                                {
                                    let (ox, oy) = (o2(&x, 1, j), o2(&x, 1, (j - 1)));
                                    let (c_, s_) = (work[(n + j)], work[j]);
                                    rot_w(kit, nx, &mut x, ox, 1, oy, 1, c_, s_);
                                }
                                j += st_;
                            }
                        }
                    }
                    k += st_;
                }
            }
            if update {
                if ((i2 > 0) && (kbt > 0)) {
                    work[(((m - kb) + i) + kbt)] = -(bb[((kb1 - kbt), (i + kbt))] * ra1);
                }
            }
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (kb, 1, -(1));
                k = lo_;
                while (st_ > 0 && k <= hi_) || (st_ < 0 && k >= hi_) {
                    if update {
                        j2 = (((i + k) + 1) - (imax(2, ((k + i0) - m)) * ka1));
                    } else {
                        j2 = (((i + k) + 1) - (imax(1, ((k + i0) - m)) * ka1));
                    }
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = ((kb - k), 1, -(1));
                        l = lo_;
                        while (st_ > 0 && l <= hi_) || (st_ < 0 && l >= hi_) {
                            nrt = ((((j2 + ka) + l) - 1) / ka1);
                            j1t = (j2 - ((nrt - 1) * ka1));
                            if (nrt > 0) {
                                {
                                    let (ox, oy, oc, os) = (
                                        o2(&ab, l, (j1t + ka)),
                                        o2(&ab, (l + 1), ((j1t + ka) - 1)),
                                        o1(((((n + m) - kb) + j1t) + ka)),
                                        o1((((m - kb) + j1t) + ka)),
                                    );
                                    lartv_w(
                                        kit, nrt, &mut ab, ox, inca, oy, inca, &work, oc, &work,
                                        os, ka1,
                                    );
                                }
                            }
                            l += st_;
                        }
                    }
                    nr = (((j2 + ka) - 1) / ka1);
                    j1 = (j2 - ((nr - 1) * ka1));
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (j1, j2, ka1);
                        j = lo_;
                        while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                            work[((m - kb) + j)] = work[(((m - kb) + j) + ka)];
                            work[(((n + m) - kb) + j)] = work[((((n + m) - kb) + j) + ka)];
                            j += st_;
                        }
                    }
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (j1, j2, ka1);
                        j = lo_;
                        while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                            work[((m - kb) + j)] = (work[((m - kb) + j)] * ab[(1, ((j + ka) - 1))]);
                            ab[(1, ((j + ka) - 1))] =
                                (work[(((n + m) - kb) + j)] * ab[(1, ((j + ka) - 1))]);
                            j += st_;
                        }
                    }
                    if update {
                        if (((i + k) > ka1) && (k <= kbt)) {
                            work[((((m - kb) + i) + k) - ka)] = work[(((m - kb) + i) + k)];
                        }
                    }
                    k += st_;
                }
            }
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (kb, 1, -(1));
                k = lo_;
                while (st_ > 0 && k <= hi_) || (st_ < 0 && k >= hi_) {
                    j2 = (((i + k) + 1) - (imax(1, ((k + i0) - m)) * ka1));
                    nr = (((j2 + ka) - 1) / ka1);
                    j1 = (j2 - ((nr - 1) * ka1));
                    if (nr > 0) {
                        {
                            let (ox, oy, oc) = (
                                o2(&ab, 1, (j1 + ka)),
                                o1(((m - kb) + j1)),
                                o1((((n + m) - kb) + j1)),
                            );
                            largv_w(kit, nr, &mut ab, ox, inca, &mut work, oy, ka1, oc, ka1);
                        }
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) = (1, (ka - 1), 1);
                            l = lo_;
                            while (st_ > 0 && l <= hi_) || (st_ < 0 && l >= hi_) {
                                {
                                    let (ox, oy, oc, os) = (
                                        o2(&ab, (ka1 - l), (j1 + l)),
                                        o2(&ab, (ka - l), (j1 + l)),
                                        o1((((n + m) - kb) + j1)),
                                        o1(((m - kb) + j1)),
                                    );
                                    lartv_w(
                                        kit, nr, &mut ab, ox, inca, oy, inca, &work, oc, &work, os,
                                        ka1,
                                    );
                                }
                                l += st_;
                            }
                        }
                        {
                            let (ox, oy, oz, oc, os) = (
                                o2(&ab, ka1, j1),
                                o2(&ab, ka1, (j1 - 1)),
                                o2(&ab, ka, j1),
                                o1((((n + m) - kb) + j1)),
                                o1(((m - kb) + j1)),
                            );
                            lar2v_w(
                                kit, nr, &mut ab, ox, oy, oz, inca, &work, oc, &work, os, ka1,
                            );
                        }
                    }
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = ((ka - 1), ((kb - k) + 1), -(1));
                        l = lo_;
                        while (st_ > 0 && l <= hi_) || (st_ < 0 && l >= hi_) {
                            nrt = (((j2 + l) - 1) / ka1);
                            j1t = (j2 - ((nrt - 1) * ka1));
                            if (nrt > 0) {
                                {
                                    let (ox, oy, oc, os) = (
                                        o2(&ab, l, j1t),
                                        o2(&ab, (l + 1), (j1t - 1)),
                                        o1((((n + m) - kb) + j1t)),
                                        o1(((m - kb) + j1t)),
                                    );
                                    lartv_w(
                                        kit, nrt, &mut ab, ox, inca, oy, inca, &work, oc, &work,
                                        os, ka1,
                                    );
                                }
                            }
                            l += st_;
                        }
                    }
                    if wantx {
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) = (j1, j2, ka1);
                            j = lo_;
                            while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                                {
                                    let (ox, oy) = (o2(&x, 1, j), o2(&x, 1, (j - 1)));
                                    let (c_, s_) =
                                        (work[(((n + m) - kb) + j)], work[((m - kb) + j)]);
                                    rot_w(kit, nx, &mut x, ox, 1, oy, 1, c_, s_);
                                }
                                j += st_;
                            }
                        }
                    }
                    k += st_;
                }
            }
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, (kb - 1), 1);
                k = lo_;
                while (st_ > 0 && k <= hi_) || (st_ < 0 && k >= hi_) {
                    j2 = (((i + k) + 1) - (imax(1, (((k + i0) - m) + 1)) * ka1));
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = ((kb - k), 1, -(1));
                        l = lo_;
                        while (st_ > 0 && l <= hi_) || (st_ < 0 && l >= hi_) {
                            nrt = (((j2 + l) - 1) / ka1);
                            j1t = (j2 - ((nrt - 1) * ka1));
                            if (nrt > 0) {
                                {
                                    let (ox, oy, oc, os) = (
                                        o2(&ab, l, j1t),
                                        o2(&ab, (l + 1), (j1t - 1)),
                                        o1((n + j1t)),
                                        o1(j1t),
                                    );
                                    lartv_w(
                                        kit, nrt, &mut ab, ox, inca, oy, inca, &work, oc, &work,
                                        os, ka1,
                                    );
                                }
                            }
                            l += st_;
                        }
                    }
                    k += st_;
                }
            }
            if (kb > 1) {
                {
                    let (lo_, hi_, st_): (i32, i32, i32) =
                        (2, ((imin((i + kb), m) - (2 * ka)) - 1), 1);
                    j = lo_;
                    while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                        work[(n + j)] = work[((n + j) + ka)];
                        work[j] = work[(j + ka)];
                        j += st_;
                    }
                }
            }
        } else {
            if update {
                bii = bb[(1, i)];
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (i1, i, 1);
                    j = lo_;
                    while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                        ab[(((i - j) + 1), j)] = (ab[(((i - j) + 1), j)] / bii);
                        j += st_;
                    }
                }
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (i, imin(n, (i + ka)), 1);
                    j = lo_;
                    while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                        ab[(((j - i) + 1), i)] = (ab[(((j - i) + 1), i)] / bii);
                        j += st_;
                    }
                }
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = ((i + 1), (i + kbt), 1);
                    k = lo_;
                    while (st_ > 0 && k <= hi_) || (st_ < 0 && k >= hi_) {
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) = (k, (i + kbt), 1);
                            j = lo_;
                            while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                                ab[(((j - k) + 1), k)] = (((ab[(((j - k) + 1), k)]
                                    - (bb[(((j - i) + 1), i)] * ab[(((k - i) + 1), i)]))
                                    - (bb[(((k - i) + 1), i)] * ab[(((j - i) + 1), i)]))
                                    + ((ab[(1, i)] * bb[(((j - i) + 1), i)])
                                        * bb[(((k - i) + 1), i)]));
                                j += st_;
                            }
                        }
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) =
                                (((i + kbt) + 1), imin(n, (i + ka)), 1);
                            j = lo_;
                            while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                                ab[(((j - k) + 1), k)] = (ab[(((j - k) + 1), k)]
                                    - (bb[(((k - i) + 1), i)] * ab[(((j - i) + 1), i)]));
                                j += st_;
                            }
                        }
                        k += st_;
                    }
                }
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (i1, i, 1);
                    j = lo_;
                    while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) =
                                ((i + 1), imin((j + ka), (i + kbt)), 1);
                            k = lo_;
                            while (st_ > 0 && k <= hi_) || (st_ < 0 && k >= hi_) {
                                ab[(((k - j) + 1), j)] = (ab[(((k - j) + 1), j)]
                                    - (bb[(((k - i) + 1), i)] * ab[(((i - j) + 1), j)]));
                                k += st_;
                            }
                        }
                        j += st_;
                    }
                }
                if wantx {
                    {
                        let ox = o2(&x, 1, i);
                        let al_ = (one / bii);
                        scal_w(nx, al_, &mut x, ox, 1);
                    }
                    if (kbt > 0) {
                        {
                            let (ox, oy, oa) = (o2(&x, 1, i), o2(&bb, 2, i), o2(&x, 1, (i + 1)));
                            let al_ = -(one);
                            ger_w(false, nx, kbt, al_, &mut x, ox, 1, &bb, oy, 1, oa, ldx);
                        }
                    }
                }
                ra1 = ab[(((i - i1) + 1), i1)];
            }
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, (kb - 1), 1);
                k = lo_;
                while (st_ > 0 && k <= hi_) || (st_ < 0 && k >= hi_) {
                    if update {
                        if ((((i + k) - ka1) > 0) && ((i + k) < m)) {
                            {
                                let (mut c_, mut s_, mut r_) = (zero, zero, zero);
                                let (f_, g_) = (ab[((ka1 - k), ((i + k) - ka))], ra1);
                                (kit.lartg)(f_, g_, &mut c_, &mut s_, &mut r_);
                                work[(((n + i) + k) - ka)] = c_;
                                work[((i + k) - ka)] = s_;
                                ra = r_;
                            }
                            t_ = -(bb[((k + 1), i)] * ra1);
                            work[(((m - kb) + i) + k)] = ((work[(((n + i) + k) - ka)] * t_)
                                - (work[((i + k) - ka)] * ab[(ka1, ((i + k) - ka))]));
                            ab[(ka1, ((i + k) - ka))] = ((work[((i + k) - ka)] * t_)
                                + (work[(((n + i) + k) - ka)] * ab[(ka1, ((i + k) - ka))]));
                            ra1 = ra;
                        }
                    }
                    j2 = (((i + k) + 1) - (imax(1, (((k + i0) - m) + 1)) * ka1));
                    nr = (((j2 + ka) - 1) / ka1);
                    j1 = (j2 - ((nr - 1) * ka1));
                    if update {
                        j2t = imin(j2, (((i - (2 * ka)) + k) - 1));
                    } else {
                        j2t = j2;
                    }
                    nrt = (((j2t + ka) - 1) / ka1);
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (j1, j2t, ka1);
                        j = lo_;
                        while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                            work[j] = (work[j] * ab[(ka1, (j - 1))]);
                            ab[(ka1, (j - 1))] = (work[(n + j)] * ab[(ka1, (j - 1))]);
                            j += st_;
                        }
                    }
                    if (nrt > 0) {
                        {
                            let (ox, oy, oc) = (o2(&ab, ka1, j1), o1(j1), o1((n + j1)));
                            largv_w(kit, nrt, &mut ab, ox, inca, &mut work, oy, ka1, oc, ka1);
                        }
                    }
                    if (nr > 0) {
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) = (1, (ka - 1), 1);
                            l = lo_;
                            while (st_ > 0 && l <= hi_) || (st_ < 0 && l >= hi_) {
                                {
                                    let (ox, oy, oc, os) = (
                                        o2(&ab, (l + 1), j1),
                                        o2(&ab, (l + 2), (j1 - 1)),
                                        o1((n + j1)),
                                        o1(j1),
                                    );
                                    lartv_w(
                                        kit, nr, &mut ab, ox, inca, oy, inca, &work, oc, &work, os,
                                        ka1,
                                    );
                                }
                                l += st_;
                            }
                        }
                        {
                            let (ox, oy, oz, oc, os) = (
                                o2(&ab, 1, j1),
                                o2(&ab, 1, (j1 - 1)),
                                o2(&ab, 2, (j1 - 1)),
                                o1((n + j1)),
                                o1(j1),
                            );
                            lar2v_w(
                                kit, nr, &mut ab, ox, oy, oz, inca, &work, oc, &work, os, ka1,
                            );
                        }
                    }
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = ((ka - 1), ((kb - k) + 1), -(1));
                        l = lo_;
                        while (st_ > 0 && l <= hi_) || (st_ < 0 && l >= hi_) {
                            nrt = (((j2 + l) - 1) / ka1);
                            j1t = (j2 - ((nrt - 1) * ka1));
                            if (nrt > 0) {
                                {
                                    let (ox, oy, oc, os) = (
                                        o2(&ab, ((ka1 - l) + 1), ((j1t - ka1) + l)),
                                        o2(&ab, (ka1 - l), ((j1t - ka1) + l)),
                                        o1((n + j1t)),
                                        o1(j1t),
                                    );
                                    lartv_w(
                                        kit, nrt, &mut ab, ox, inca, oy, inca, &work, oc, &work,
                                        os, ka1,
                                    );
                                }
                            }
                            l += st_;
                        }
                    }
                    if wantx {
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) = (j1, j2, ka1);
                            j = lo_;
                            while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                                {
                                    let (ox, oy) = (o2(&x, 1, j), o2(&x, 1, (j - 1)));
                                    let (c_, s_) = (work[(n + j)], work[j]);
                                    rot_w(kit, nx, &mut x, ox, 1, oy, 1, c_, s_);
                                }
                                j += st_;
                            }
                        }
                    }
                    k += st_;
                }
            }
            if update {
                if ((i2 > 0) && (kbt > 0)) {
                    work[(((m - kb) + i) + kbt)] = -(bb[((kbt + 1), i)] * ra1);
                }
            }
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (kb, 1, -(1));
                k = lo_;
                while (st_ > 0 && k <= hi_) || (st_ < 0 && k >= hi_) {
                    if update {
                        j2 = (((i + k) + 1) - (imax(2, ((k + i0) - m)) * ka1));
                    } else {
                        j2 = (((i + k) + 1) - (imax(1, ((k + i0) - m)) * ka1));
                    }
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = ((kb - k), 1, -(1));
                        l = lo_;
                        while (st_ > 0 && l <= hi_) || (st_ < 0 && l >= hi_) {
                            nrt = ((((j2 + ka) + l) - 1) / ka1);
                            j1t = (j2 - ((nrt - 1) * ka1));
                            if (nrt > 0) {
                                {
                                    let (ox, oy, oc, os) = (
                                        o2(&ab, ((ka1 - l) + 1), ((j1t + l) - 1)),
                                        o2(&ab, (ka1 - l), ((j1t + l) - 1)),
                                        o1(((((n + m) - kb) + j1t) + ka)),
                                        o1((((m - kb) + j1t) + ka)),
                                    );
                                    lartv_w(
                                        kit, nrt, &mut ab, ox, inca, oy, inca, &work, oc, &work,
                                        os, ka1,
                                    );
                                }
                            }
                            l += st_;
                        }
                    }
                    nr = (((j2 + ka) - 1) / ka1);
                    j1 = (j2 - ((nr - 1) * ka1));
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (j1, j2, ka1);
                        j = lo_;
                        while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                            work[((m - kb) + j)] = work[(((m - kb) + j) + ka)];
                            work[(((n + m) - kb) + j)] = work[((((n + m) - kb) + j) + ka)];
                            j += st_;
                        }
                    }
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (j1, j2, ka1);
                        j = lo_;
                        while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                            work[((m - kb) + j)] = (work[((m - kb) + j)] * ab[(ka1, (j - 1))]);
                            ab[(ka1, (j - 1))] = (work[(((n + m) - kb) + j)] * ab[(ka1, (j - 1))]);
                            j += st_;
                        }
                    }
                    if update {
                        if (((i + k) > ka1) && (k <= kbt)) {
                            work[((((m - kb) + i) + k) - ka)] = work[(((m - kb) + i) + k)];
                        }
                    }
                    k += st_;
                }
            }
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (kb, 1, -(1));
                k = lo_;
                while (st_ > 0 && k <= hi_) || (st_ < 0 && k >= hi_) {
                    j2 = (((i + k) + 1) - (imax(1, ((k + i0) - m)) * ka1));
                    nr = (((j2 + ka) - 1) / ka1);
                    j1 = (j2 - ((nr - 1) * ka1));
                    if (nr > 0) {
                        {
                            let (ox, oy, oc) = (
                                o2(&ab, ka1, j1),
                                o1(((m - kb) + j1)),
                                o1((((n + m) - kb) + j1)),
                            );
                            largv_w(kit, nr, &mut ab, ox, inca, &mut work, oy, ka1, oc, ka1);
                        }
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) = (1, (ka - 1), 1);
                            l = lo_;
                            while (st_ > 0 && l <= hi_) || (st_ < 0 && l >= hi_) {
                                {
                                    let (ox, oy, oc, os) = (
                                        o2(&ab, (l + 1), j1),
                                        o2(&ab, (l + 2), (j1 - 1)),
                                        o1((((n + m) - kb) + j1)),
                                        o1(((m - kb) + j1)),
                                    );
                                    lartv_w(
                                        kit, nr, &mut ab, ox, inca, oy, inca, &work, oc, &work, os,
                                        ka1,
                                    );
                                }
                                l += st_;
                            }
                        }
                        {
                            let (ox, oy, oz, oc, os) = (
                                o2(&ab, 1, j1),
                                o2(&ab, 1, (j1 - 1)),
                                o2(&ab, 2, (j1 - 1)),
                                o1((((n + m) - kb) + j1)),
                                o1(((m - kb) + j1)),
                            );
                            lar2v_w(
                                kit, nr, &mut ab, ox, oy, oz, inca, &work, oc, &work, os, ka1,
                            );
                        }
                    }
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = ((ka - 1), ((kb - k) + 1), -(1));
                        l = lo_;
                        while (st_ > 0 && l <= hi_) || (st_ < 0 && l >= hi_) {
                            nrt = (((j2 + l) - 1) / ka1);
                            j1t = (j2 - ((nrt - 1) * ka1));
                            if (nrt > 0) {
                                {
                                    let (ox, oy, oc, os) = (
                                        o2(&ab, ((ka1 - l) + 1), ((j1t - ka1) + l)),
                                        o2(&ab, (ka1 - l), ((j1t - ka1) + l)),
                                        o1((((n + m) - kb) + j1t)),
                                        o1(((m - kb) + j1t)),
                                    );
                                    lartv_w(
                                        kit, nrt, &mut ab, ox, inca, oy, inca, &work, oc, &work,
                                        os, ka1,
                                    );
                                }
                            }
                            l += st_;
                        }
                    }
                    if wantx {
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) = (j1, j2, ka1);
                            j = lo_;
                            while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                                {
                                    let (ox, oy) = (o2(&x, 1, j), o2(&x, 1, (j - 1)));
                                    let (c_, s_) =
                                        (work[(((n + m) - kb) + j)], work[((m - kb) + j)]);
                                    rot_w(kit, nx, &mut x, ox, 1, oy, 1, c_, s_);
                                }
                                j += st_;
                            }
                        }
                    }
                    k += st_;
                }
            }
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, (kb - 1), 1);
                k = lo_;
                while (st_ > 0 && k <= hi_) || (st_ < 0 && k >= hi_) {
                    j2 = (((i + k) + 1) - (imax(1, (((k + i0) - m) + 1)) * ka1));
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = ((kb - k), 1, -(1));
                        l = lo_;
                        while (st_ > 0 && l <= hi_) || (st_ < 0 && l >= hi_) {
                            nrt = (((j2 + l) - 1) / ka1);
                            j1t = (j2 - ((nrt - 1) * ka1));
                            if (nrt > 0) {
                                {
                                    let (ox, oy, oc, os) = (
                                        o2(&ab, ((ka1 - l) + 1), ((j1t - ka1) + l)),
                                        o2(&ab, (ka1 - l), ((j1t - ka1) + l)),
                                        o1((n + j1t)),
                                        o1(j1t),
                                    );
                                    lartv_w(
                                        kit, nrt, &mut ab, ox, inca, oy, inca, &work, oc, &work,
                                        os, ka1,
                                    );
                                }
                            }
                            l += st_;
                        }
                    }
                    k += st_;
                }
            }
            if (kb > 1) {
                {
                    let (lo_, hi_, st_): (i32, i32, i32) =
                        (2, ((imin((i + kb), m) - (2 * ka)) - 1), 1);
                    j = lo_;
                    while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                        work[(n + j)] = work[((n + j) + ka)];
                        work[j] = work[(j + ka)];
                        j += st_;
                    }
                }
            }
        }
        continue 'l490;
        break 'l490;
    }
}

#[allow(
    unused_assignments,
    unused_mut,
    unused_variables,
    unreachable_code,
    unused_parens,
    clippy::all,
    clippy::pedantic,
    clippy::nursery
)]
fn hbgst_cplx<T: Scalar<Real = R> + Number, R: RealScalar + Number>(
    kit: &Kit<T, R>,
    wantx: bool,
    upper: bool,
    n: i32,
    ka: i32,
    kb: i32,
    mut ab: &mut Fa<T>,
    bb: &Fa<T>,
    ldbb: i32,
    mut x: &mut Fa<T>,
    ldx: i32,
    mut work: &mut Fa<T>,
    mut rwork: &mut Fa<R>,
    ldab: i32,
) {
    let (zero, one) = (R::zero(), R::one());
    let (czero, cone) = (T::zero(), T::one());
    let fr = |v: i32| -> R { R::from(v).expect("fits") };
    let lit = |v: f64| -> R { R::from(v).expect("fits") };
    let ka1 = ka + 1;
    let kb1 = kb + 1;
    let mut i: i32 = 0;
    let mut i0: i32 = 0;
    let mut i1: i32 = 0;
    let mut i2: i32 = 0;
    let mut inca: i32 = 0;
    let mut j: i32 = 0;
    let mut j1: i32 = 0;
    let mut j1t: i32 = 0;
    let mut j2: i32 = 0;
    let mut j2t: i32 = 0;
    let mut k: i32 = 0;
    let mut kbt: i32 = 0;
    let mut l: i32 = 0;
    let mut m: i32 = 0;
    let mut nr: i32 = 0;
    let mut nrt: i32 = 0;
    let mut nx: i32 = 0;
    let mut bii = zero;
    let (mut ra, mut ra1, mut t_) = (czero, czero, czero);
    let mut update: bool;
    inca = (ldab * ka1);
    if wantx {
        for jj_ in 1..=n {
            for ii_ in 1..=n {
                x[(ii_, jj_)] = if ii_ == jj_ { cone } else { czero };
            }
        }
    }
    m = ((n + kb) / 2);
    update = true;
    i = (n + 1);
    'l10: loop {
        'l480: {
            if update {
                i = (i - 1);
                kbt = imin(kb, (i - 1));
                i0 = (i - 1);
                i1 = imin(n, (i + ka));
                i2 = ((i - kbt) + ka1);
                if (i < (m + 1)) {
                    update = false;
                    i = (i + 1);
                    i0 = m;
                    if (ka == 0) {
                        break 'l480;
                    }
                    continue 'l10;
                }
            } else {
                i = (i + ka);
                if (i > (n - 1)) {
                    break 'l480;
                }
            }
            if upper {
                if update {
                    bii = (bb[(kb1, i)]).real_part();
                    ab[(ka1, i)] = T::from_real((((ab[(ka1, i)]).real_part() / bii) / bii));
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = ((i + 1), i1, 1);
                        j = lo_;
                        while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                            ab[(((i - j) + ka1), j)] =
                                ab[(((i - j) + ka1), j)].fortran_div(T::from_real(bii));
                            j += st_;
                        }
                    }
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (imax(1, (i - ka)), (i - 1), 1);
                        j = lo_;
                        while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                            ab[(((j - i) + ka1), i)] =
                                ab[(((j - i) + ka1), i)].fortran_div(T::from_real(bii));
                            j += st_;
                        }
                    }
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = ((i - kbt), (i - 1), 1);
                        k = lo_;
                        while (st_ > 0 && k <= hi_) || (st_ < 0 && k >= hi_) {
                            {
                                let (lo_, hi_, st_): (i32, i32, i32) = ((i - kbt), k, 1);
                                j = lo_;
                                while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                                    ab[(((j - k) + ka1), k)] = (((ab[(((j - k) + ka1), k)]
                                        - (bb[(((j - i) + kb1), i)]
                                            * (ab[(((k - i) + ka1), i)]).conjugate()))
                                        - ((bb[(((k - i) + kb1), i)]).conjugate()
                                            * ab[(((j - i) + ka1), i)]))
                                        + ((T::from_real((ab[(ka1, i)]).real_part())
                                            * bb[(((j - i) + kb1), i)])
                                            * (bb[(((k - i) + kb1), i)]).conjugate()));
                                    j += st_;
                                }
                            }
                            {
                                let (lo_, hi_, st_): (i32, i32, i32) =
                                    (imax(1, (i - ka)), ((i - kbt) - 1), 1);
                                j = lo_;
                                while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                                    ab[(((j - k) + ka1), k)] = (ab[(((j - k) + ka1), k)]
                                        - ((bb[(((k - i) + kb1), i)]).conjugate()
                                            * ab[(((j - i) + ka1), i)]));
                                    j += st_;
                                }
                            }
                            k += st_;
                        }
                    }
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (i, i1, 1);
                        j = lo_;
                        while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                            {
                                let (lo_, hi_, st_): (i32, i32, i32) =
                                    (imax((j - ka), (i - kbt)), (i - 1), 1);
                                k = lo_;
                                while (st_ > 0 && k <= hi_) || (st_ < 0 && k >= hi_) {
                                    ab[(((k - j) + ka1), j)] = (ab[(((k - j) + ka1), j)]
                                        - (bb[(((k - i) + kb1), i)] * ab[(((i - j) + ka1), j)]));
                                    k += st_;
                                }
                            }
                            j += st_;
                        }
                    }
                    if wantx {
                        {
                            let ox = o2(&x, (m + 1), i);
                            let al_ = (one / bii);
                            scal_w((n - m), al_, &mut x, ox, 1);
                        }
                        if (kbt > 0) {
                            {
                                let (ox, oy, oa) = (
                                    o2(&x, (m + 1), i),
                                    o2(&bb, (kb1 - kbt), i),
                                    o2(&x, (m + 1), (i - kbt)),
                                );
                                let al_ = neg(cone);
                                ger_w(true, (n - m), kbt, al_, &mut x, ox, 1, &bb, oy, 1, oa, ldx);
                            }
                        }
                    }
                    ra1 = ab[(((i - i1) + ka1), i1)];
                }
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, (kb - 1), 1);
                    k = lo_;
                    while (st_ > 0 && k <= hi_) || (st_ < 0 && k >= hi_) {
                        if update {
                            if ((((i - k) + ka) < n) && ((i - k) > 1)) {
                                {
                                    let (mut c_, mut s_, mut r_) = (zero, T::zero(), T::zero());
                                    let (f_, g_) = (ab[((k + 1), ((i - k) + ka))], ra1);
                                    (kit.lartg)(f_, g_, &mut c_, &mut s_, &mut r_);
                                    rwork[(((i - k) + ka) - m)] = c_;
                                    work[(((i - k) + ka) - m)] = s_;
                                    ra = r_;
                                }
                                t_ = neg((bb[((kb1 - k), i)] * ra1));
                                work[(i - k)] = ((T::from_real(rwork[(((i - k) + ka) - m)]) * t_)
                                    - ((work[(((i - k) + ka) - m)]).conjugate()
                                        * ab[(1, ((i - k) + ka))]));
                                ab[(1, ((i - k) + ka))] = ((work[(((i - k) + ka) - m)] * t_)
                                    + (T::from_real(rwork[(((i - k) + ka) - m)])
                                        * ab[(1, ((i - k) + ka))]));
                                ra1 = ra;
                            }
                        }
                        j2 = (((i - k) - 1) + (imax(1, ((k - i0) + 2)) * ka1));
                        nr = (((n - j2) + ka) / ka1);
                        j1 = (j2 + ((nr - 1) * ka1));
                        if update {
                            j2t = imax(j2, (((i + (2 * ka)) - k) + 1));
                        } else {
                            j2t = j2;
                        }
                        nrt = (((n - j2t) + ka) / ka1);
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) = (j2t, j1, ka1);
                            j = lo_;
                            while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                                work[(j - m)] = (work[(j - m)] * ab[(1, (j + 1))]);
                                ab[(1, (j + 1))] =
                                    (T::from_real(rwork[(j - m)]) * ab[(1, (j + 1))]);
                                j += st_;
                            }
                        }
                        if (nrt > 0) {
                            {
                                let (ox, oy, oc) = (o2(&ab, 1, j2t), o1((j2t - m)), o1((j2t - m)));
                                largv_w2(
                                    kit, nrt, &mut ab, ox, inca, &mut work, oy, ka1, &mut rwork,
                                    oc, ka1,
                                );
                            }
                        }
                        if (nr > 0) {
                            {
                                let (lo_, hi_, st_): (i32, i32, i32) = (1, (ka - 1), 1);
                                l = lo_;
                                while (st_ > 0 && l <= hi_) || (st_ < 0 && l >= hi_) {
                                    {
                                        let (ox, oy, oc, os) = (
                                            o2(&ab, (ka1 - l), j2),
                                            o2(&ab, (ka - l), (j2 + 1)),
                                            o1((j2 - m)),
                                            o1((j2 - m)),
                                        );
                                        lartv_w(
                                            kit, nr, &mut ab, ox, inca, oy, inca, &rwork, oc,
                                            &work, os, ka1,
                                        );
                                    }
                                    l += st_;
                                }
                            }
                            {
                                let (ox, oy, oz, oc, os) = (
                                    o2(&ab, ka1, j2),
                                    o2(&ab, ka1, (j2 + 1)),
                                    o2(&ab, ka, (j2 + 1)),
                                    o1((j2 - m)),
                                    o1((j2 - m)),
                                );
                                lar2v_w(
                                    kit, nr, &mut ab, ox, oy, oz, inca, &rwork, oc, &work, os, ka1,
                                );
                            }
                            {
                                let ox = o1((j2 - m));
                                lacgv_w(nr, &mut work, ox, ka1);
                            }
                        }
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) = ((ka - 1), ((kb - k) + 1), -(1));
                            l = lo_;
                            while (st_ > 0 && l <= hi_) || (st_ < 0 && l >= hi_) {
                                nrt = (((n - j2) + l) / ka1);
                                if (nrt > 0) {
                                    {
                                        let (ox, oy, oc, os) = (
                                            o2(&ab, l, ((j2 + ka1) - l)),
                                            o2(&ab, (l + 1), ((j2 + ka1) - l)),
                                            o1((j2 - m)),
                                            o1((j2 - m)),
                                        );
                                        lartv_w(
                                            kit, nrt, &mut ab, ox, inca, oy, inca, &rwork, oc,
                                            &work, os, ka1,
                                        );
                                    }
                                }
                                l += st_;
                            }
                        }
                        if wantx {
                            {
                                let (lo_, hi_, st_): (i32, i32, i32) = (j2, j1, ka1);
                                j = lo_;
                                while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                                    {
                                        let (ox, oy) =
                                            (o2(&x, (m + 1), j), o2(&x, (m + 1), (j + 1)));
                                        let (c_, s_) =
                                            (rwork[(j - m)], (work[(j - m)]).conjugate());
                                        rot_w(kit, (n - m), &mut x, ox, 1, oy, 1, c_, s_);
                                    }
                                    j += st_;
                                }
                            }
                        }
                        k += st_;
                    }
                }
                if update {
                    if ((i2 <= n) && (kbt > 0)) {
                        work[(i - kbt)] = neg((bb[((kb1 - kbt), i)] * ra1));
                    }
                }
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (kb, 1, -(1));
                    k = lo_;
                    while (st_ > 0 && k <= hi_) || (st_ < 0 && k >= hi_) {
                        if update {
                            j2 = (((i - k) - 1) + (imax(2, ((k - i0) + 1)) * ka1));
                        } else {
                            j2 = (((i - k) - 1) + (imax(1, ((k - i0) + 1)) * ka1));
                        }
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) = ((kb - k), 1, -(1));
                            l = lo_;
                            while (st_ > 0 && l <= hi_) || (st_ < 0 && l >= hi_) {
                                nrt = ((((n - j2) + ka) + l) / ka1);
                                if (nrt > 0) {
                                    {
                                        let (ox, oy, oc, os) = (
                                            o2(&ab, l, ((j2 - l) + 1)),
                                            o2(&ab, (l + 1), ((j2 - l) + 1)),
                                            o1((j2 - ka)),
                                            o1((j2 - ka)),
                                        );
                                        lartv_w(
                                            kit, nrt, &mut ab, ox, inca, oy, inca, &rwork, oc,
                                            &work, os, ka1,
                                        );
                                    }
                                }
                                l += st_;
                            }
                        }
                        nr = (((n - j2) + ka) / ka1);
                        j1 = (j2 + ((nr - 1) * ka1));
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) = (j1, j2, -(ka1));
                            j = lo_;
                            while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                                work[j] = work[(j - ka)];
                                rwork[j] = rwork[(j - ka)];
                                j += st_;
                            }
                        }
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) = (j2, j1, ka1);
                            j = lo_;
                            while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                                work[j] = (work[j] * ab[(1, (j + 1))]);
                                ab[(1, (j + 1))] = (T::from_real(rwork[j]) * ab[(1, (j + 1))]);
                                j += st_;
                            }
                        }
                        if update {
                            if (((i - k) < (n - ka)) && (k <= kbt)) {
                                work[((i - k) + ka)] = work[(i - k)];
                            }
                        }
                        k += st_;
                    }
                }
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (kb, 1, -(1));
                    k = lo_;
                    while (st_ > 0 && k <= hi_) || (st_ < 0 && k >= hi_) {
                        j2 = (((i - k) - 1) + (imax(1, ((k - i0) + 1)) * ka1));
                        nr = (((n - j2) + ka) / ka1);
                        j1 = (j2 + ((nr - 1) * ka1));
                        if (nr > 0) {
                            {
                                let (ox, oy, oc) = (o2(&ab, 1, j2), o1(j2), o1(j2));
                                largv_w2(
                                    kit, nr, &mut ab, ox, inca, &mut work, oy, ka1, &mut rwork, oc,
                                    ka1,
                                );
                            }
                            {
                                let (lo_, hi_, st_): (i32, i32, i32) = (1, (ka - 1), 1);
                                l = lo_;
                                while (st_ > 0 && l <= hi_) || (st_ < 0 && l >= hi_) {
                                    {
                                        let (ox, oy, oc, os) = (
                                            o2(&ab, (ka1 - l), j2),
                                            o2(&ab, (ka - l), (j2 + 1)),
                                            o1(j2),
                                            o1(j2),
                                        );
                                        lartv_w(
                                            kit, nr, &mut ab, ox, inca, oy, inca, &rwork, oc,
                                            &work, os, ka1,
                                        );
                                    }
                                    l += st_;
                                }
                            }
                            {
                                let (ox, oy, oz, oc, os) = (
                                    o2(&ab, ka1, j2),
                                    o2(&ab, ka1, (j2 + 1)),
                                    o2(&ab, ka, (j2 + 1)),
                                    o1(j2),
                                    o1(j2),
                                );
                                lar2v_w(
                                    kit, nr, &mut ab, ox, oy, oz, inca, &rwork, oc, &work, os, ka1,
                                );
                            }
                            {
                                let ox = o1(j2);
                                lacgv_w(nr, &mut work, ox, ka1);
                            }
                        }
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) = ((ka - 1), ((kb - k) + 1), -(1));
                            l = lo_;
                            while (st_ > 0 && l <= hi_) || (st_ < 0 && l >= hi_) {
                                nrt = (((n - j2) + l) / ka1);
                                if (nrt > 0) {
                                    {
                                        let (ox, oy, oc, os) = (
                                            o2(&ab, l, ((j2 + ka1) - l)),
                                            o2(&ab, (l + 1), ((j2 + ka1) - l)),
                                            o1(j2),
                                            o1(j2),
                                        );
                                        lartv_w(
                                            kit, nrt, &mut ab, ox, inca, oy, inca, &rwork, oc,
                                            &work, os, ka1,
                                        );
                                    }
                                }
                                l += st_;
                            }
                        }
                        if wantx {
                            {
                                let (lo_, hi_, st_): (i32, i32, i32) = (j2, j1, ka1);
                                j = lo_;
                                while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                                    {
                                        let (ox, oy) =
                                            (o2(&x, (m + 1), j), o2(&x, (m + 1), (j + 1)));
                                        let (c_, s_) = (rwork[j], (work[j]).conjugate());
                                        rot_w(kit, (n - m), &mut x, ox, 1, oy, 1, c_, s_);
                                    }
                                    j += st_;
                                }
                            }
                        }
                        k += st_;
                    }
                }
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, (kb - 1), 1);
                    k = lo_;
                    while (st_ > 0 && k <= hi_) || (st_ < 0 && k >= hi_) {
                        j2 = (((i - k) - 1) + (imax(1, ((k - i0) + 2)) * ka1));
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) = ((kb - k), 1, -(1));
                            l = lo_;
                            while (st_ > 0 && l <= hi_) || (st_ < 0 && l >= hi_) {
                                nrt = (((n - j2) + l) / ka1);
                                if (nrt > 0) {
                                    {
                                        let (ox, oy, oc, os) = (
                                            o2(&ab, l, ((j2 + ka1) - l)),
                                            o2(&ab, (l + 1), ((j2 + ka1) - l)),
                                            o1((j2 - m)),
                                            o1((j2 - m)),
                                        );
                                        lartv_w(
                                            kit, nrt, &mut ab, ox, inca, oy, inca, &rwork, oc,
                                            &work, os, ka1,
                                        );
                                    }
                                }
                                l += st_;
                            }
                        }
                        k += st_;
                    }
                }
                if (kb > 1) {
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = ((n - 1), (j2 + ka), -(1));
                        j = lo_;
                        while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                            rwork[(j - m)] = rwork[((j - ka) - m)];
                            work[(j - m)] = work[((j - ka) - m)];
                            j += st_;
                        }
                    }
                }
            } else {
                if update {
                    bii = (bb[(1, i)]).real_part();
                    ab[(1, i)] = T::from_real((((ab[(1, i)]).real_part() / bii) / bii));
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = ((i + 1), i1, 1);
                        j = lo_;
                        while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                            ab[(((j - i) + 1), i)] =
                                ab[(((j - i) + 1), i)].fortran_div(T::from_real(bii));
                            j += st_;
                        }
                    }
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (imax(1, (i - ka)), (i - 1), 1);
                        j = lo_;
                        while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                            ab[(((i - j) + 1), j)] =
                                ab[(((i - j) + 1), j)].fortran_div(T::from_real(bii));
                            j += st_;
                        }
                    }
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = ((i - kbt), (i - 1), 1);
                        k = lo_;
                        while (st_ > 0 && k <= hi_) || (st_ < 0 && k >= hi_) {
                            {
                                let (lo_, hi_, st_): (i32, i32, i32) = ((i - kbt), k, 1);
                                j = lo_;
                                while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                                    ab[(((k - j) + 1), j)] = (((ab[(((k - j) + 1), j)]
                                        - (bb[(((i - j) + 1), j)]
                                            * (ab[(((i - k) + 1), k)]).conjugate()))
                                        - ((bb[(((i - k) + 1), k)]).conjugate()
                                            * ab[(((i - j) + 1), j)]))
                                        + ((T::from_real((ab[(1, i)]).real_part())
                                            * bb[(((i - j) + 1), j)])
                                            * (bb[(((i - k) + 1), k)]).conjugate()));
                                    j += st_;
                                }
                            }
                            {
                                let (lo_, hi_, st_): (i32, i32, i32) =
                                    (imax(1, (i - ka)), ((i - kbt) - 1), 1);
                                j = lo_;
                                while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                                    ab[(((k - j) + 1), j)] = (ab[(((k - j) + 1), j)]
                                        - ((bb[(((i - k) + 1), k)]).conjugate()
                                            * ab[(((i - j) + 1), j)]));
                                    j += st_;
                                }
                            }
                            k += st_;
                        }
                    }
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (i, i1, 1);
                        j = lo_;
                        while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                            {
                                let (lo_, hi_, st_): (i32, i32, i32) =
                                    (imax((j - ka), (i - kbt)), (i - 1), 1);
                                k = lo_;
                                while (st_ > 0 && k <= hi_) || (st_ < 0 && k >= hi_) {
                                    ab[(((j - k) + 1), k)] = (ab[(((j - k) + 1), k)]
                                        - (bb[(((i - k) + 1), k)] * ab[(((j - i) + 1), i)]));
                                    k += st_;
                                }
                            }
                            j += st_;
                        }
                    }
                    if wantx {
                        {
                            let ox = o2(&x, (m + 1), i);
                            let al_ = (one / bii);
                            scal_w((n - m), al_, &mut x, ox, 1);
                        }
                        if (kbt > 0) {
                            {
                                let (ox, oy, oa) = (
                                    o2(&x, (m + 1), i),
                                    o2(&bb, (kbt + 1), (i - kbt)),
                                    o2(&x, (m + 1), (i - kbt)),
                                );
                                let al_ = neg(cone);
                                ger_w(
                                    false,
                                    (n - m),
                                    kbt,
                                    al_,
                                    &mut x,
                                    ox,
                                    1,
                                    &bb,
                                    oy,
                                    (ldbb - 1),
                                    oa,
                                    ldx,
                                );
                            }
                        }
                    }
                    ra1 = ab[(((i1 - i) + 1), i)];
                }
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, (kb - 1), 1);
                    k = lo_;
                    while (st_ > 0 && k <= hi_) || (st_ < 0 && k >= hi_) {
                        if update {
                            if ((((i - k) + ka) < n) && ((i - k) > 1)) {
                                {
                                    let (mut c_, mut s_, mut r_) = (zero, T::zero(), T::zero());
                                    let (f_, g_) = (ab[((ka1 - k), i)], ra1);
                                    (kit.lartg)(f_, g_, &mut c_, &mut s_, &mut r_);
                                    rwork[(((i - k) + ka) - m)] = c_;
                                    work[(((i - k) + ka) - m)] = s_;
                                    ra = r_;
                                }
                                t_ = neg((bb[((k + 1), (i - k))] * ra1));
                                work[(i - k)] = ((T::from_real(rwork[(((i - k) + ka) - m)]) * t_)
                                    - ((work[(((i - k) + ka) - m)]).conjugate()
                                        * ab[(ka1, (i - k))]));
                                ab[(ka1, (i - k))] = ((work[(((i - k) + ka) - m)] * t_)
                                    + (T::from_real(rwork[(((i - k) + ka) - m)])
                                        * ab[(ka1, (i - k))]));
                                ra1 = ra;
                            }
                        }
                        j2 = (((i - k) - 1) + (imax(1, ((k - i0) + 2)) * ka1));
                        nr = (((n - j2) + ka) / ka1);
                        j1 = (j2 + ((nr - 1) * ka1));
                        if update {
                            j2t = imax(j2, (((i + (2 * ka)) - k) + 1));
                        } else {
                            j2t = j2;
                        }
                        nrt = (((n - j2t) + ka) / ka1);
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) = (j2t, j1, ka1);
                            j = lo_;
                            while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                                work[(j - m)] = (work[(j - m)] * ab[(ka1, ((j - ka) + 1))]);
                                ab[(ka1, ((j - ka) + 1))] =
                                    (T::from_real(rwork[(j - m)]) * ab[(ka1, ((j - ka) + 1))]);
                                j += st_;
                            }
                        }
                        if (nrt > 0) {
                            {
                                let (ox, oy, oc) =
                                    (o2(&ab, ka1, (j2t - ka)), o1((j2t - m)), o1((j2t - m)));
                                largv_w2(
                                    kit, nrt, &mut ab, ox, inca, &mut work, oy, ka1, &mut rwork,
                                    oc, ka1,
                                );
                            }
                        }
                        if (nr > 0) {
                            {
                                let (lo_, hi_, st_): (i32, i32, i32) = (1, (ka - 1), 1);
                                l = lo_;
                                while (st_ > 0 && l <= hi_) || (st_ < 0 && l >= hi_) {
                                    {
                                        let (ox, oy, oc, os) = (
                                            o2(&ab, (l + 1), (j2 - l)),
                                            o2(&ab, (l + 2), (j2 - l)),
                                            o1((j2 - m)),
                                            o1((j2 - m)),
                                        );
                                        lartv_w(
                                            kit, nr, &mut ab, ox, inca, oy, inca, &rwork, oc,
                                            &work, os, ka1,
                                        );
                                    }
                                    l += st_;
                                }
                            }
                            {
                                let (ox, oy, oz, oc, os) = (
                                    o2(&ab, 1, j2),
                                    o2(&ab, 1, (j2 + 1)),
                                    o2(&ab, 2, j2),
                                    o1((j2 - m)),
                                    o1((j2 - m)),
                                );
                                lar2v_w(
                                    kit, nr, &mut ab, ox, oy, oz, inca, &rwork, oc, &work, os, ka1,
                                );
                            }
                            {
                                let ox = o1((j2 - m));
                                lacgv_w(nr, &mut work, ox, ka1);
                            }
                        }
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) = ((ka - 1), ((kb - k) + 1), -(1));
                            l = lo_;
                            while (st_ > 0 && l <= hi_) || (st_ < 0 && l >= hi_) {
                                nrt = (((n - j2) + l) / ka1);
                                if (nrt > 0) {
                                    {
                                        let (ox, oy, oc, os) = (
                                            o2(&ab, ((ka1 - l) + 1), j2),
                                            o2(&ab, (ka1 - l), (j2 + 1)),
                                            o1((j2 - m)),
                                            o1((j2 - m)),
                                        );
                                        lartv_w(
                                            kit, nrt, &mut ab, ox, inca, oy, inca, &rwork, oc,
                                            &work, os, ka1,
                                        );
                                    }
                                }
                                l += st_;
                            }
                        }
                        if wantx {
                            {
                                let (lo_, hi_, st_): (i32, i32, i32) = (j2, j1, ka1);
                                j = lo_;
                                while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                                    {
                                        let (ox, oy) =
                                            (o2(&x, (m + 1), j), o2(&x, (m + 1), (j + 1)));
                                        let (c_, s_) = (rwork[(j - m)], work[(j - m)]);
                                        rot_w(kit, (n - m), &mut x, ox, 1, oy, 1, c_, s_);
                                    }
                                    j += st_;
                                }
                            }
                        }
                        k += st_;
                    }
                }
                if update {
                    if ((i2 <= n) && (kbt > 0)) {
                        work[(i - kbt)] = neg((bb[((kbt + 1), (i - kbt))] * ra1));
                    }
                }
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (kb, 1, -(1));
                    k = lo_;
                    while (st_ > 0 && k <= hi_) || (st_ < 0 && k >= hi_) {
                        if update {
                            j2 = (((i - k) - 1) + (imax(2, ((k - i0) + 1)) * ka1));
                        } else {
                            j2 = (((i - k) - 1) + (imax(1, ((k - i0) + 1)) * ka1));
                        }
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) = ((kb - k), 1, -(1));
                            l = lo_;
                            while (st_ > 0 && l <= hi_) || (st_ < 0 && l >= hi_) {
                                nrt = ((((n - j2) + ka) + l) / ka1);
                                if (nrt > 0) {
                                    {
                                        let (ox, oy, oc, os) = (
                                            o2(&ab, ((ka1 - l) + 1), (j2 - ka)),
                                            o2(&ab, (ka1 - l), ((j2 - ka) + 1)),
                                            o1((j2 - ka)),
                                            o1((j2 - ka)),
                                        );
                                        lartv_w(
                                            kit, nrt, &mut ab, ox, inca, oy, inca, &rwork, oc,
                                            &work, os, ka1,
                                        );
                                    }
                                }
                                l += st_;
                            }
                        }
                        nr = (((n - j2) + ka) / ka1);
                        j1 = (j2 + ((nr - 1) * ka1));
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) = (j1, j2, -(ka1));
                            j = lo_;
                            while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                                work[j] = work[(j - ka)];
                                rwork[j] = rwork[(j - ka)];
                                j += st_;
                            }
                        }
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) = (j2, j1, ka1);
                            j = lo_;
                            while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                                work[j] = (work[j] * ab[(ka1, ((j - ka) + 1))]);
                                ab[(ka1, ((j - ka) + 1))] =
                                    (T::from_real(rwork[j]) * ab[(ka1, ((j - ka) + 1))]);
                                j += st_;
                            }
                        }
                        if update {
                            if (((i - k) < (n - ka)) && (k <= kbt)) {
                                work[((i - k) + ka)] = work[(i - k)];
                            }
                        }
                        k += st_;
                    }
                }
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (kb, 1, -(1));
                    k = lo_;
                    while (st_ > 0 && k <= hi_) || (st_ < 0 && k >= hi_) {
                        j2 = (((i - k) - 1) + (imax(1, ((k - i0) + 1)) * ka1));
                        nr = (((n - j2) + ka) / ka1);
                        j1 = (j2 + ((nr - 1) * ka1));
                        if (nr > 0) {
                            {
                                let (ox, oy, oc) = (o2(&ab, ka1, (j2 - ka)), o1(j2), o1(j2));
                                largv_w2(
                                    kit, nr, &mut ab, ox, inca, &mut work, oy, ka1, &mut rwork, oc,
                                    ka1,
                                );
                            }
                            {
                                let (lo_, hi_, st_): (i32, i32, i32) = (1, (ka - 1), 1);
                                l = lo_;
                                while (st_ > 0 && l <= hi_) || (st_ < 0 && l >= hi_) {
                                    {
                                        let (ox, oy, oc, os) = (
                                            o2(&ab, (l + 1), (j2 - l)),
                                            o2(&ab, (l + 2), (j2 - l)),
                                            o1(j2),
                                            o1(j2),
                                        );
                                        lartv_w(
                                            kit, nr, &mut ab, ox, inca, oy, inca, &rwork, oc,
                                            &work, os, ka1,
                                        );
                                    }
                                    l += st_;
                                }
                            }
                            {
                                let (ox, oy, oz, oc, os) = (
                                    o2(&ab, 1, j2),
                                    o2(&ab, 1, (j2 + 1)),
                                    o2(&ab, 2, j2),
                                    o1(j2),
                                    o1(j2),
                                );
                                lar2v_w(
                                    kit, nr, &mut ab, ox, oy, oz, inca, &rwork, oc, &work, os, ka1,
                                );
                            }
                            {
                                let ox = o1(j2);
                                lacgv_w(nr, &mut work, ox, ka1);
                            }
                        }
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) = ((ka - 1), ((kb - k) + 1), -(1));
                            l = lo_;
                            while (st_ > 0 && l <= hi_) || (st_ < 0 && l >= hi_) {
                                nrt = (((n - j2) + l) / ka1);
                                if (nrt > 0) {
                                    {
                                        let (ox, oy, oc, os) = (
                                            o2(&ab, ((ka1 - l) + 1), j2),
                                            o2(&ab, (ka1 - l), (j2 + 1)),
                                            o1(j2),
                                            o1(j2),
                                        );
                                        lartv_w(
                                            kit, nrt, &mut ab, ox, inca, oy, inca, &rwork, oc,
                                            &work, os, ka1,
                                        );
                                    }
                                }
                                l += st_;
                            }
                        }
                        if wantx {
                            {
                                let (lo_, hi_, st_): (i32, i32, i32) = (j2, j1, ka1);
                                j = lo_;
                                while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                                    {
                                        let (ox, oy) =
                                            (o2(&x, (m + 1), j), o2(&x, (m + 1), (j + 1)));
                                        let (c_, s_) = (rwork[j], work[j]);
                                        rot_w(kit, (n - m), &mut x, ox, 1, oy, 1, c_, s_);
                                    }
                                    j += st_;
                                }
                            }
                        }
                        k += st_;
                    }
                }
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, (kb - 1), 1);
                    k = lo_;
                    while (st_ > 0 && k <= hi_) || (st_ < 0 && k >= hi_) {
                        j2 = (((i - k) - 1) + (imax(1, ((k - i0) + 2)) * ka1));
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) = ((kb - k), 1, -(1));
                            l = lo_;
                            while (st_ > 0 && l <= hi_) || (st_ < 0 && l >= hi_) {
                                nrt = (((n - j2) + l) / ka1);
                                if (nrt > 0) {
                                    {
                                        let (ox, oy, oc, os) = (
                                            o2(&ab, ((ka1 - l) + 1), j2),
                                            o2(&ab, (ka1 - l), (j2 + 1)),
                                            o1((j2 - m)),
                                            o1((j2 - m)),
                                        );
                                        lartv_w(
                                            kit, nrt, &mut ab, ox, inca, oy, inca, &rwork, oc,
                                            &work, os, ka1,
                                        );
                                    }
                                }
                                l += st_;
                            }
                        }
                        k += st_;
                    }
                }
                if (kb > 1) {
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = ((n - 1), (j2 + ka), -(1));
                        j = lo_;
                        while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                            rwork[(j - m)] = rwork[((j - ka) - m)];
                            work[(j - m)] = work[((j - ka) - m)];
                            j += st_;
                        }
                    }
                }
            }
            continue 'l10;
        }
        break 'l10;
    }

    update = true;
    i = 0;
    'l490: loop {
        if update {
            i = (i + 1);
            kbt = imin(kb, (m - i));
            i0 = (i + 1);
            i1 = imax(1, (i - ka));
            i2 = ((i + kbt) - ka1);
            if (i > m) {
                update = false;
                i = (i - 1);
                i0 = (m + 1);
                if (ka == 0) {
                    return;
                }
                continue 'l490;
            }
        } else {
            i = (i - ka);
            if (i < 2) {
                return;
            }
        }
        if (i < (m - kbt)) {
            nx = m;
        } else {
            nx = n;
        }
        if upper {
            if update {
                bii = (bb[(kb1, i)]).real_part();
                ab[(ka1, i)] = T::from_real((((ab[(ka1, i)]).real_part() / bii) / bii));
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (i1, (i - 1), 1);
                    j = lo_;
                    while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                        ab[(((j - i) + ka1), i)] =
                            ab[(((j - i) + ka1), i)].fortran_div(T::from_real(bii));
                        j += st_;
                    }
                }
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = ((i + 1), imin(n, (i + ka)), 1);
                    j = lo_;
                    while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                        ab[(((i - j) + ka1), j)] =
                            ab[(((i - j) + ka1), j)].fortran_div(T::from_real(bii));
                        j += st_;
                    }
                }
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = ((i + 1), (i + kbt), 1);
                    k = lo_;
                    while (st_ > 0 && k <= hi_) || (st_ < 0 && k >= hi_) {
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) = (k, (i + kbt), 1);
                            j = lo_;
                            while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                                ab[(((k - j) + ka1), j)] = (((ab[(((k - j) + ka1), j)]
                                    - (bb[(((i - j) + kb1), j)]
                                        * (ab[(((i - k) + ka1), k)]).conjugate()))
                                    - ((bb[(((i - k) + kb1), k)]).conjugate()
                                        * ab[(((i - j) + ka1), j)]))
                                    + ((T::from_real((ab[(ka1, i)]).real_part())
                                        * bb[(((i - j) + kb1), j)])
                                        * (bb[(((i - k) + kb1), k)]).conjugate()));
                                j += st_;
                            }
                        }
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) =
                                (((i + kbt) + 1), imin(n, (i + ka)), 1);
                            j = lo_;
                            while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                                ab[(((k - j) + ka1), j)] = (ab[(((k - j) + ka1), j)]
                                    - ((bb[(((i - k) + kb1), k)]).conjugate()
                                        * ab[(((i - j) + ka1), j)]));
                                j += st_;
                            }
                        }
                        k += st_;
                    }
                }
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (i1, i, 1);
                    j = lo_;
                    while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) =
                                ((i + 1), imin((j + ka), (i + kbt)), 1);
                            k = lo_;
                            while (st_ > 0 && k <= hi_) || (st_ < 0 && k >= hi_) {
                                ab[(((j - k) + ka1), k)] = (ab[(((j - k) + ka1), k)]
                                    - (bb[(((i - k) + kb1), k)] * ab[(((j - i) + ka1), i)]));
                                k += st_;
                            }
                        }
                        j += st_;
                    }
                }
                if wantx {
                    {
                        let ox = o2(&x, 1, i);
                        let al_ = (one / bii);
                        scal_w(nx, al_, &mut x, ox, 1);
                    }
                    if (kbt > 0) {
                        {
                            let (ox, oy, oa) =
                                (o2(&x, 1, i), o2(&bb, kb, (i + 1)), o2(&x, 1, (i + 1)));
                            let al_ = neg(cone);
                            ger_w(
                                false,
                                nx,
                                kbt,
                                al_,
                                &mut x,
                                ox,
                                1,
                                &bb,
                                oy,
                                (ldbb - 1),
                                oa,
                                ldx,
                            );
                        }
                    }
                }
                ra1 = ab[(((i1 - i) + ka1), i)];
            }
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, (kb - 1), 1);
                k = lo_;
                while (st_ > 0 && k <= hi_) || (st_ < 0 && k >= hi_) {
                    if update {
                        if ((((i + k) - ka1) > 0) && ((i + k) < m)) {
                            {
                                let (mut c_, mut s_, mut r_) = (zero, T::zero(), T::zero());
                                let (f_, g_) = (ab[((k + 1), i)], ra1);
                                (kit.lartg)(f_, g_, &mut c_, &mut s_, &mut r_);
                                rwork[((i + k) - ka)] = c_;
                                work[((i + k) - ka)] = s_;
                                ra = r_;
                            }
                            t_ = neg((bb[((kb1 - k), (i + k))] * ra1));
                            work[(((m - kb) + i) + k)] = ((T::from_real(rwork[((i + k) - ka)])
                                * t_)
                                - ((work[((i + k) - ka)]).conjugate() * ab[(1, (i + k))]));
                            ab[(1, (i + k))] = ((work[((i + k) - ka)] * t_)
                                + (T::from_real(rwork[((i + k) - ka)]) * ab[(1, (i + k))]));
                            ra1 = ra;
                        }
                    }
                    j2 = (((i + k) + 1) - (imax(1, (((k + i0) - m) + 1)) * ka1));
                    nr = (((j2 + ka) - 1) / ka1);
                    j1 = (j2 - ((nr - 1) * ka1));
                    if update {
                        j2t = imin(j2, (((i - (2 * ka)) + k) - 1));
                    } else {
                        j2t = j2;
                    }
                    nrt = (((j2t + ka) - 1) / ka1);
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (j1, j2t, ka1);
                        j = lo_;
                        while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                            work[j] = (work[j] * ab[(1, ((j + ka) - 1))]);
                            ab[(1, ((j + ka) - 1))] =
                                (T::from_real(rwork[j]) * ab[(1, ((j + ka) - 1))]);
                            j += st_;
                        }
                    }
                    if (nrt > 0) {
                        {
                            let (ox, oy, oc) = (o2(&ab, 1, (j1 + ka)), o1(j1), o1(j1));
                            largv_w2(
                                kit, nrt, &mut ab, ox, inca, &mut work, oy, ka1, &mut rwork, oc,
                                ka1,
                            );
                        }
                    }
                    if (nr > 0) {
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) = (1, (ka - 1), 1);
                            l = lo_;
                            while (st_ > 0 && l <= hi_) || (st_ < 0 && l >= hi_) {
                                {
                                    let (ox, oy, oc, os) = (
                                        o2(&ab, (ka1 - l), (j1 + l)),
                                        o2(&ab, (ka - l), (j1 + l)),
                                        o1(j1),
                                        o1(j1),
                                    );
                                    lartv_w(
                                        kit, nr, &mut ab, ox, inca, oy, inca, &rwork, oc, &work,
                                        os, ka1,
                                    );
                                }
                                l += st_;
                            }
                        }
                        {
                            let (ox, oy, oz, oc, os) = (
                                o2(&ab, ka1, j1),
                                o2(&ab, ka1, (j1 - 1)),
                                o2(&ab, ka, j1),
                                o1(j1),
                                o1(j1),
                            );
                            lar2v_w(
                                kit, nr, &mut ab, ox, oy, oz, inca, &rwork, oc, &work, os, ka1,
                            );
                        }
                        {
                            let ox = o1(j1);
                            lacgv_w(nr, &mut work, ox, ka1);
                        }
                    }
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = ((ka - 1), ((kb - k) + 1), -(1));
                        l = lo_;
                        while (st_ > 0 && l <= hi_) || (st_ < 0 && l >= hi_) {
                            nrt = (((j2 + l) - 1) / ka1);
                            j1t = (j2 - ((nrt - 1) * ka1));
                            if (nrt > 0) {
                                {
                                    let (ox, oy, oc, os) = (
                                        o2(&ab, l, j1t),
                                        o2(&ab, (l + 1), (j1t - 1)),
                                        o1(j1t),
                                        o1(j1t),
                                    );
                                    lartv_w(
                                        kit, nrt, &mut ab, ox, inca, oy, inca, &rwork, oc, &work,
                                        os, ka1,
                                    );
                                }
                            }
                            l += st_;
                        }
                    }
                    if wantx {
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) = (j1, j2, ka1);
                            j = lo_;
                            while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                                {
                                    let (ox, oy) = (o2(&x, 1, j), o2(&x, 1, (j - 1)));
                                    let (c_, s_) = (rwork[j], work[j]);
                                    rot_w(kit, nx, &mut x, ox, 1, oy, 1, c_, s_);
                                }
                                j += st_;
                            }
                        }
                    }
                    k += st_;
                }
            }
            if update {
                if ((i2 > 0) && (kbt > 0)) {
                    work[(((m - kb) + i) + kbt)] = neg((bb[((kb1 - kbt), (i + kbt))] * ra1));
                }
            }
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (kb, 1, -(1));
                k = lo_;
                while (st_ > 0 && k <= hi_) || (st_ < 0 && k >= hi_) {
                    if update {
                        j2 = (((i + k) + 1) - (imax(2, ((k + i0) - m)) * ka1));
                    } else {
                        j2 = (((i + k) + 1) - (imax(1, ((k + i0) - m)) * ka1));
                    }
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = ((kb - k), 1, -(1));
                        l = lo_;
                        while (st_ > 0 && l <= hi_) || (st_ < 0 && l >= hi_) {
                            nrt = ((((j2 + ka) + l) - 1) / ka1);
                            j1t = (j2 - ((nrt - 1) * ka1));
                            if (nrt > 0) {
                                {
                                    let (ox, oy, oc, os) = (
                                        o2(&ab, l, (j1t + ka)),
                                        o2(&ab, (l + 1), ((j1t + ka) - 1)),
                                        o1((((m - kb) + j1t) + ka)),
                                        o1((((m - kb) + j1t) + ka)),
                                    );
                                    lartv_w(
                                        kit, nrt, &mut ab, ox, inca, oy, inca, &rwork, oc, &work,
                                        os, ka1,
                                    );
                                }
                            }
                            l += st_;
                        }
                    }
                    nr = (((j2 + ka) - 1) / ka1);
                    j1 = (j2 - ((nr - 1) * ka1));
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (j1, j2, ka1);
                        j = lo_;
                        while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                            work[((m - kb) + j)] = work[(((m - kb) + j) + ka)];
                            rwork[((m - kb) + j)] = rwork[(((m - kb) + j) + ka)];
                            j += st_;
                        }
                    }
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (j1, j2, ka1);
                        j = lo_;
                        while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                            work[((m - kb) + j)] = (work[((m - kb) + j)] * ab[(1, ((j + ka) - 1))]);
                            ab[(1, ((j + ka) - 1))] =
                                (T::from_real(rwork[((m - kb) + j)]) * ab[(1, ((j + ka) - 1))]);
                            j += st_;
                        }
                    }
                    if update {
                        if (((i + k) > ka1) && (k <= kbt)) {
                            work[((((m - kb) + i) + k) - ka)] = work[(((m - kb) + i) + k)];
                        }
                    }
                    k += st_;
                }
            }
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (kb, 1, -(1));
                k = lo_;
                while (st_ > 0 && k <= hi_) || (st_ < 0 && k >= hi_) {
                    j2 = (((i + k) + 1) - (imax(1, ((k + i0) - m)) * ka1));
                    nr = (((j2 + ka) - 1) / ka1);
                    j1 = (j2 - ((nr - 1) * ka1));
                    if (nr > 0) {
                        {
                            let (ox, oy, oc) = (
                                o2(&ab, 1, (j1 + ka)),
                                o1(((m - kb) + j1)),
                                o1(((m - kb) + j1)),
                            );
                            largv_w2(
                                kit, nr, &mut ab, ox, inca, &mut work, oy, ka1, &mut rwork, oc, ka1,
                            );
                        }
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) = (1, (ka - 1), 1);
                            l = lo_;
                            while (st_ > 0 && l <= hi_) || (st_ < 0 && l >= hi_) {
                                {
                                    let (ox, oy, oc, os) = (
                                        o2(&ab, (ka1 - l), (j1 + l)),
                                        o2(&ab, (ka - l), (j1 + l)),
                                        o1(((m - kb) + j1)),
                                        o1(((m - kb) + j1)),
                                    );
                                    lartv_w(
                                        kit, nr, &mut ab, ox, inca, oy, inca, &rwork, oc, &work,
                                        os, ka1,
                                    );
                                }
                                l += st_;
                            }
                        }
                        {
                            let (ox, oy, oz, oc, os) = (
                                o2(&ab, ka1, j1),
                                o2(&ab, ka1, (j1 - 1)),
                                o2(&ab, ka, j1),
                                o1(((m - kb) + j1)),
                                o1(((m - kb) + j1)),
                            );
                            lar2v_w(
                                kit, nr, &mut ab, ox, oy, oz, inca, &rwork, oc, &work, os, ka1,
                            );
                        }
                        {
                            let ox = o1(((m - kb) + j1));
                            lacgv_w(nr, &mut work, ox, ka1);
                        }
                    }
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = ((ka - 1), ((kb - k) + 1), -(1));
                        l = lo_;
                        while (st_ > 0 && l <= hi_) || (st_ < 0 && l >= hi_) {
                            nrt = (((j2 + l) - 1) / ka1);
                            j1t = (j2 - ((nrt - 1) * ka1));
                            if (nrt > 0) {
                                {
                                    let (ox, oy, oc, os) = (
                                        o2(&ab, l, j1t),
                                        o2(&ab, (l + 1), (j1t - 1)),
                                        o1(((m - kb) + j1t)),
                                        o1(((m - kb) + j1t)),
                                    );
                                    lartv_w(
                                        kit, nrt, &mut ab, ox, inca, oy, inca, &rwork, oc, &work,
                                        os, ka1,
                                    );
                                }
                            }
                            l += st_;
                        }
                    }
                    if wantx {
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) = (j1, j2, ka1);
                            j = lo_;
                            while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                                {
                                    let (ox, oy) = (o2(&x, 1, j), o2(&x, 1, (j - 1)));
                                    let (c_, s_) = (rwork[((m - kb) + j)], work[((m - kb) + j)]);
                                    rot_w(kit, nx, &mut x, ox, 1, oy, 1, c_, s_);
                                }
                                j += st_;
                            }
                        }
                    }
                    k += st_;
                }
            }
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, (kb - 1), 1);
                k = lo_;
                while (st_ > 0 && k <= hi_) || (st_ < 0 && k >= hi_) {
                    j2 = (((i + k) + 1) - (imax(1, (((k + i0) - m) + 1)) * ka1));
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = ((kb - k), 1, -(1));
                        l = lo_;
                        while (st_ > 0 && l <= hi_) || (st_ < 0 && l >= hi_) {
                            nrt = (((j2 + l) - 1) / ka1);
                            j1t = (j2 - ((nrt - 1) * ka1));
                            if (nrt > 0) {
                                {
                                    let (ox, oy, oc, os) = (
                                        o2(&ab, l, j1t),
                                        o2(&ab, (l + 1), (j1t - 1)),
                                        o1(j1t),
                                        o1(j1t),
                                    );
                                    lartv_w(
                                        kit, nrt, &mut ab, ox, inca, oy, inca, &rwork, oc, &work,
                                        os, ka1,
                                    );
                                }
                            }
                            l += st_;
                        }
                    }
                    k += st_;
                }
            }
            if (kb > 1) {
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (2, (i2 - ka), 1);
                    j = lo_;
                    while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                        rwork[j] = rwork[(j + ka)];
                        work[j] = work[(j + ka)];
                        j += st_;
                    }
                }
            }
        } else {
            if update {
                bii = (bb[(1, i)]).real_part();
                ab[(1, i)] = T::from_real((((ab[(1, i)]).real_part() / bii) / bii));
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (i1, (i - 1), 1);
                    j = lo_;
                    while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                        ab[(((i - j) + 1), j)] =
                            ab[(((i - j) + 1), j)].fortran_div(T::from_real(bii));
                        j += st_;
                    }
                }
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = ((i + 1), imin(n, (i + ka)), 1);
                    j = lo_;
                    while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                        ab[(((j - i) + 1), i)] =
                            ab[(((j - i) + 1), i)].fortran_div(T::from_real(bii));
                        j += st_;
                    }
                }
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = ((i + 1), (i + kbt), 1);
                    k = lo_;
                    while (st_ > 0 && k <= hi_) || (st_ < 0 && k >= hi_) {
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) = (k, (i + kbt), 1);
                            j = lo_;
                            while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                                ab[(((j - k) + 1), k)] = (((ab[(((j - k) + 1), k)]
                                    - (bb[(((j - i) + 1), i)]
                                        * (ab[(((k - i) + 1), i)]).conjugate()))
                                    - ((bb[(((k - i) + 1), i)]).conjugate()
                                        * ab[(((j - i) + 1), i)]))
                                    + ((T::from_real((ab[(1, i)]).real_part())
                                        * bb[(((j - i) + 1), i)])
                                        * (bb[(((k - i) + 1), i)]).conjugate()));
                                j += st_;
                            }
                        }
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) =
                                (((i + kbt) + 1), imin(n, (i + ka)), 1);
                            j = lo_;
                            while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                                ab[(((j - k) + 1), k)] = (ab[(((j - k) + 1), k)]
                                    - ((bb[(((k - i) + 1), i)]).conjugate()
                                        * ab[(((j - i) + 1), i)]));
                                j += st_;
                            }
                        }
                        k += st_;
                    }
                }
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (i1, i, 1);
                    j = lo_;
                    while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) =
                                ((i + 1), imin((j + ka), (i + kbt)), 1);
                            k = lo_;
                            while (st_ > 0 && k <= hi_) || (st_ < 0 && k >= hi_) {
                                ab[(((k - j) + 1), j)] = (ab[(((k - j) + 1), j)]
                                    - (bb[(((k - i) + 1), i)] * ab[(((i - j) + 1), j)]));
                                k += st_;
                            }
                        }
                        j += st_;
                    }
                }
                if wantx {
                    {
                        let ox = o2(&x, 1, i);
                        let al_ = (one / bii);
                        scal_w(nx, al_, &mut x, ox, 1);
                    }
                    if (kbt > 0) {
                        {
                            let (ox, oy, oa) = (o2(&x, 1, i), o2(&bb, 2, i), o2(&x, 1, (i + 1)));
                            let al_ = neg(cone);
                            ger_w(true, nx, kbt, al_, &mut x, ox, 1, &bb, oy, 1, oa, ldx);
                        }
                    }
                }
                ra1 = ab[(((i - i1) + 1), i1)];
            }
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, (kb - 1), 1);
                k = lo_;
                while (st_ > 0 && k <= hi_) || (st_ < 0 && k >= hi_) {
                    if update {
                        if ((((i + k) - ka1) > 0) && ((i + k) < m)) {
                            {
                                let (mut c_, mut s_, mut r_) = (zero, T::zero(), T::zero());
                                let (f_, g_) = (ab[((ka1 - k), ((i + k) - ka))], ra1);
                                (kit.lartg)(f_, g_, &mut c_, &mut s_, &mut r_);
                                rwork[((i + k) - ka)] = c_;
                                work[((i + k) - ka)] = s_;
                                ra = r_;
                            }
                            t_ = neg((bb[((k + 1), i)] * ra1));
                            work[(((m - kb) + i) + k)] = ((T::from_real(rwork[((i + k) - ka)])
                                * t_)
                                - ((work[((i + k) - ka)]).conjugate() * ab[(ka1, ((i + k) - ka))]));
                            ab[(ka1, ((i + k) - ka))] = ((work[((i + k) - ka)] * t_)
                                + (T::from_real(rwork[((i + k) - ka)])
                                    * ab[(ka1, ((i + k) - ka))]));
                            ra1 = ra;
                        }
                    }
                    j2 = (((i + k) + 1) - (imax(1, (((k + i0) - m) + 1)) * ka1));
                    nr = (((j2 + ka) - 1) / ka1);
                    j1 = (j2 - ((nr - 1) * ka1));
                    if update {
                        j2t = imin(j2, (((i - (2 * ka)) + k) - 1));
                    } else {
                        j2t = j2;
                    }
                    nrt = (((j2t + ka) - 1) / ka1);
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (j1, j2t, ka1);
                        j = lo_;
                        while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                            work[j] = (work[j] * ab[(ka1, (j - 1))]);
                            ab[(ka1, (j - 1))] = (T::from_real(rwork[j]) * ab[(ka1, (j - 1))]);
                            j += st_;
                        }
                    }
                    if (nrt > 0) {
                        {
                            let (ox, oy, oc) = (o2(&ab, ka1, j1), o1(j1), o1(j1));
                            largv_w2(
                                kit, nrt, &mut ab, ox, inca, &mut work, oy, ka1, &mut rwork, oc,
                                ka1,
                            );
                        }
                    }
                    if (nr > 0) {
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) = (1, (ka - 1), 1);
                            l = lo_;
                            while (st_ > 0 && l <= hi_) || (st_ < 0 && l >= hi_) {
                                {
                                    let (ox, oy, oc, os) = (
                                        o2(&ab, (l + 1), j1),
                                        o2(&ab, (l + 2), (j1 - 1)),
                                        o1(j1),
                                        o1(j1),
                                    );
                                    lartv_w(
                                        kit, nr, &mut ab, ox, inca, oy, inca, &rwork, oc, &work,
                                        os, ka1,
                                    );
                                }
                                l += st_;
                            }
                        }
                        {
                            let (ox, oy, oz, oc, os) = (
                                o2(&ab, 1, j1),
                                o2(&ab, 1, (j1 - 1)),
                                o2(&ab, 2, (j1 - 1)),
                                o1(j1),
                                o1(j1),
                            );
                            lar2v_w(
                                kit, nr, &mut ab, ox, oy, oz, inca, &rwork, oc, &work, os, ka1,
                            );
                        }
                        {
                            let ox = o1(j1);
                            lacgv_w(nr, &mut work, ox, ka1);
                        }
                    }
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = ((ka - 1), ((kb - k) + 1), -(1));
                        l = lo_;
                        while (st_ > 0 && l <= hi_) || (st_ < 0 && l >= hi_) {
                            nrt = (((j2 + l) - 1) / ka1);
                            j1t = (j2 - ((nrt - 1) * ka1));
                            if (nrt > 0) {
                                {
                                    let (ox, oy, oc, os) = (
                                        o2(&ab, ((ka1 - l) + 1), ((j1t - ka1) + l)),
                                        o2(&ab, (ka1 - l), ((j1t - ka1) + l)),
                                        o1(j1t),
                                        o1(j1t),
                                    );
                                    lartv_w(
                                        kit, nrt, &mut ab, ox, inca, oy, inca, &rwork, oc, &work,
                                        os, ka1,
                                    );
                                }
                            }
                            l += st_;
                        }
                    }
                    if wantx {
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) = (j1, j2, ka1);
                            j = lo_;
                            while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                                {
                                    let (ox, oy) = (o2(&x, 1, j), o2(&x, 1, (j - 1)));
                                    let (c_, s_) = (rwork[j], (work[j]).conjugate());
                                    rot_w(kit, nx, &mut x, ox, 1, oy, 1, c_, s_);
                                }
                                j += st_;
                            }
                        }
                    }
                    k += st_;
                }
            }
            if update {
                if ((i2 > 0) && (kbt > 0)) {
                    work[(((m - kb) + i) + kbt)] = neg((bb[((kbt + 1), i)] * ra1));
                }
            }
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (kb, 1, -(1));
                k = lo_;
                while (st_ > 0 && k <= hi_) || (st_ < 0 && k >= hi_) {
                    if update {
                        j2 = (((i + k) + 1) - (imax(2, ((k + i0) - m)) * ka1));
                    } else {
                        j2 = (((i + k) + 1) - (imax(1, ((k + i0) - m)) * ka1));
                    }
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = ((kb - k), 1, -(1));
                        l = lo_;
                        while (st_ > 0 && l <= hi_) || (st_ < 0 && l >= hi_) {
                            nrt = ((((j2 + ka) + l) - 1) / ka1);
                            j1t = (j2 - ((nrt - 1) * ka1));
                            if (nrt > 0) {
                                {
                                    let (ox, oy, oc, os) = (
                                        o2(&ab, ((ka1 - l) + 1), ((j1t + l) - 1)),
                                        o2(&ab, (ka1 - l), ((j1t + l) - 1)),
                                        o1((((m - kb) + j1t) + ka)),
                                        o1((((m - kb) + j1t) + ka)),
                                    );
                                    lartv_w(
                                        kit, nrt, &mut ab, ox, inca, oy, inca, &rwork, oc, &work,
                                        os, ka1,
                                    );
                                }
                            }
                            l += st_;
                        }
                    }
                    nr = (((j2 + ka) - 1) / ka1);
                    j1 = (j2 - ((nr - 1) * ka1));
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (j1, j2, ka1);
                        j = lo_;
                        while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                            work[((m - kb) + j)] = work[(((m - kb) + j) + ka)];
                            rwork[((m - kb) + j)] = rwork[(((m - kb) + j) + ka)];
                            j += st_;
                        }
                    }
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (j1, j2, ka1);
                        j = lo_;
                        while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                            work[((m - kb) + j)] = (work[((m - kb) + j)] * ab[(ka1, (j - 1))]);
                            ab[(ka1, (j - 1))] =
                                (T::from_real(rwork[((m - kb) + j)]) * ab[(ka1, (j - 1))]);
                            j += st_;
                        }
                    }
                    if update {
                        if (((i + k) > ka1) && (k <= kbt)) {
                            work[((((m - kb) + i) + k) - ka)] = work[(((m - kb) + i) + k)];
                        }
                    }
                    k += st_;
                }
            }
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (kb, 1, -(1));
                k = lo_;
                while (st_ > 0 && k <= hi_) || (st_ < 0 && k >= hi_) {
                    j2 = (((i + k) + 1) - (imax(1, ((k + i0) - m)) * ka1));
                    nr = (((j2 + ka) - 1) / ka1);
                    j1 = (j2 - ((nr - 1) * ka1));
                    if (nr > 0) {
                        {
                            let (ox, oy, oc) =
                                (o2(&ab, ka1, j1), o1(((m - kb) + j1)), o1(((m - kb) + j1)));
                            largv_w2(
                                kit, nr, &mut ab, ox, inca, &mut work, oy, ka1, &mut rwork, oc, ka1,
                            );
                        }
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) = (1, (ka - 1), 1);
                            l = lo_;
                            while (st_ > 0 && l <= hi_) || (st_ < 0 && l >= hi_) {
                                {
                                    let (ox, oy, oc, os) = (
                                        o2(&ab, (l + 1), j1),
                                        o2(&ab, (l + 2), (j1 - 1)),
                                        o1(((m - kb) + j1)),
                                        o1(((m - kb) + j1)),
                                    );
                                    lartv_w(
                                        kit, nr, &mut ab, ox, inca, oy, inca, &rwork, oc, &work,
                                        os, ka1,
                                    );
                                }
                                l += st_;
                            }
                        }
                        {
                            let (ox, oy, oz, oc, os) = (
                                o2(&ab, 1, j1),
                                o2(&ab, 1, (j1 - 1)),
                                o2(&ab, 2, (j1 - 1)),
                                o1(((m - kb) + j1)),
                                o1(((m - kb) + j1)),
                            );
                            lar2v_w(
                                kit, nr, &mut ab, ox, oy, oz, inca, &rwork, oc, &work, os, ka1,
                            );
                        }
                        {
                            let ox = o1(((m - kb) + j1));
                            lacgv_w(nr, &mut work, ox, ka1);
                        }
                    }
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = ((ka - 1), ((kb - k) + 1), -(1));
                        l = lo_;
                        while (st_ > 0 && l <= hi_) || (st_ < 0 && l >= hi_) {
                            nrt = (((j2 + l) - 1) / ka1);
                            j1t = (j2 - ((nrt - 1) * ka1));
                            if (nrt > 0) {
                                {
                                    let (ox, oy, oc, os) = (
                                        o2(&ab, ((ka1 - l) + 1), ((j1t - ka1) + l)),
                                        o2(&ab, (ka1 - l), ((j1t - ka1) + l)),
                                        o1(((m - kb) + j1t)),
                                        o1(((m - kb) + j1t)),
                                    );
                                    lartv_w(
                                        kit, nrt, &mut ab, ox, inca, oy, inca, &rwork, oc, &work,
                                        os, ka1,
                                    );
                                }
                            }
                            l += st_;
                        }
                    }
                    if wantx {
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) = (j1, j2, ka1);
                            j = lo_;
                            while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                                {
                                    let (ox, oy) = (o2(&x, 1, j), o2(&x, 1, (j - 1)));
                                    let (c_, s_) =
                                        (rwork[((m - kb) + j)], (work[((m - kb) + j)]).conjugate());
                                    rot_w(kit, nx, &mut x, ox, 1, oy, 1, c_, s_);
                                }
                                j += st_;
                            }
                        }
                    }
                    k += st_;
                }
            }
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, (kb - 1), 1);
                k = lo_;
                while (st_ > 0 && k <= hi_) || (st_ < 0 && k >= hi_) {
                    j2 = (((i + k) + 1) - (imax(1, (((k + i0) - m) + 1)) * ka1));
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = ((kb - k), 1, -(1));
                        l = lo_;
                        while (st_ > 0 && l <= hi_) || (st_ < 0 && l >= hi_) {
                            nrt = (((j2 + l) - 1) / ka1);
                            j1t = (j2 - ((nrt - 1) * ka1));
                            if (nrt > 0) {
                                {
                                    let (ox, oy, oc, os) = (
                                        o2(&ab, ((ka1 - l) + 1), ((j1t - ka1) + l)),
                                        o2(&ab, (ka1 - l), ((j1t - ka1) + l)),
                                        o1(j1t),
                                        o1(j1t),
                                    );
                                    lartv_w(
                                        kit, nrt, &mut ab, ox, inca, oy, inca, &rwork, oc, &work,
                                        os, ka1,
                                    );
                                }
                            }
                            l += st_;
                        }
                    }
                    k += st_;
                }
            }
            if (kb > 1) {
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (2, (i2 - ka), 1);
                    j = lo_;
                    while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                        rwork[j] = rwork[(j + ka)];
                        work[j] = work[(j + ka)];
                        j += st_;
                    }
                }
            }
        }
        continue 'l490;
        break 'l490;
    }
}

fn check(vect: BandVect, n: i32, ka: i32, kb: i32, ldab: i32, ldbb: i32, ldx: i32) -> Result<bool> {
    let wantx = vect == BandVect::Form;
    if vect == BandVect::Update {
        return Err(LapackError::invalid_argument(1, "VECT must be N or V"));
    } else if n < 0 {
        return Err(LapackError::invalid_argument(3, "N must be non-negative"));
    } else if ka < 0 {
        return Err(LapackError::invalid_argument(4, "KA must be non-negative"));
    } else if kb < 0 || kb > ka {
        return Err(LapackError::invalid_argument(5, "KB must be in 0..=KA"));
    } else if ldab < ka + 1 {
        return Err(LapackError::invalid_argument(
            7,
            "LDAB must be at least KA + 1",
        ));
    } else if ldbb < kb + 1 {
        return Err(LapackError::invalid_argument(
            9,
            "LDBB must be at least KB + 1",
        ));
    } else if ldx < 1 || (wantx && ldx < 1.max(n)) {
        return Err(LapackError::invalid_argument(11, "LDX is too small"));
    }
    Ok(wantx)
}

macro_rules! sbgst_real {
    ($(#[$doc:meta])* $name:ident, $t:ty, $lartg:ident, $largv:ident, $lartv:ident, $lar2v:ident, $rot:ident) => {
        $(#[$doc])*
        ///
        /// # Errors
        ///
        /// See the module docs.
        pub fn $name(
            vect: BandVect, uplo: Uplo, n: i32, ka: i32, kb: i32, ab: &mut FortranArray<$t>,
            ldab: i32, bb: &FortranArray<$t>, ldbb: i32, x: &mut FortranArray<$t>, ldx: i32,
            work: &mut FortranArray<$t>,
        ) -> Result<()> {
            let wantx = check(vect, n, ka, kb, ldab, ldbb, ldx)?;
            if n == 0 {
                return Ok(());
            }
            let kit = Kit::<$t, $t> { lartg: $lartg, largv: $largv, lartv: $lartv, lar2v: $lar2v, rot: $rot };
            sbgst_real(&kit, wantx, uplo == Uplo::Upper, n, ka, kb, ab, bb, ldbb, x, ldx, work, ldab);
            Ok(())
        }
    };
}

sbgst_real!(
    /// Real Single Precision implementation of `sbgst`
    ssbgst, f32, slartg, slargv, slartv, slar2v, srot
);
sbgst_real!(
    /// Real Double Precision implementation of `sbgst`
    dsbgst, f64, dlartg, dlargv, dlartv, dlar2v, drot
);

macro_rules! hbgst_wrapper {
    ($(#[$doc:meta])* $name:ident, $t:ty, $r:ty, $lartg:ident, $largv:ident, $lartv:ident, $lar2v:ident, $rot:ident) => {
        $(#[$doc])*
        ///
        /// # Errors
        ///
        /// See the module docs.
        pub fn $name(
            vect: BandVect, uplo: Uplo, n: i32, ka: i32, kb: i32, ab: &mut FortranArray<$t>,
            ldab: i32, bb: &FortranArray<$t>, ldbb: i32, x: &mut FortranArray<$t>, ldx: i32,
            work: &mut FortranArray<$t>, rwork: &mut FortranArray<$r>,
        ) -> Result<()> {
            let wantx = check(vect, n, ka, kb, ldab, ldbb, ldx)?;
            if n == 0 {
                return Ok(());
            }
            let kit = Kit::<$t, $r> { lartg: $lartg, largv: $largv, lartv: $lartv, lar2v: $lar2v, rot: $rot };
            hbgst_cplx(&kit, wantx, uplo == Uplo::Upper, n, ka, kb, ab, bb, ldbb, x, ldx, work, rwork, ldab);
            Ok(())
        }
    };
}

hbgst_wrapper!(
    /// Complex Single Precision implementation of `hbgst`
    chbgst, Complex<f32>, f32, clartg, clargv, clartv, clar2v, crot
);
hbgst_wrapper!(
    /// Complex Double Precision implementation of `hbgst`
    zhbgst, Complex<f64>, f64, zlartg, zlargv, zlartv, zlar2v, zrot
);
