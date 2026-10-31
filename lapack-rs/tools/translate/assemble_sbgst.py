import subprocess, sys
real = open('/tmp/lapack-rs-translate/sbgst_real.rs').read()
cplx = open('/tmp/lapack-rs-translate/hbgst_cplx.rs').read()
allow = open('/tmp/lapack-rs-translate/ALLOW.txt').read()
head = '''//! Reduces a generalized symmetric-definite band eigenproblem: `sbgst`, `hbgst`.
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

'''
prelude = '''
use fortran_array::prelude::*;
use num::complex::Complex;

use crate::blas::ger::ger;
use crate::error::{LapackError, Result};
use crate::helpers::blocks::{block, put_block, vget, vput};
use crate::largv::{
    clar2v, clargv, clartv, dlar2v, dlargv, dlartv, slar2v, slargv, slartv, zlar2v, zlargv,
    zlartv,
};
use crate::lartg::{clartg, dlartg, slartg, zlartg};
use crate::options::{BandVect, Uplo};
use crate::blas::rot::{crot, drot, srot, zrot};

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

fn lartv_w<T: Number, R: Number>(kit: &Kit<T, R>, n: i32, ab: &mut Fa<T>, ox: usize, incx: i32, oy: usize, incy: i32, c: &Fa<R>, oc: usize, s: &Fa<T>, os: usize, incc: i32) {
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
fn largv_w<T: Number, R: Number>(kit: &Kit<T, R>, n: i32, x: &mut Fa<T>, ox: usize, incx: i32, y: &mut Fa<R>, oy: usize, incy: i32, oc: usize, incc: i32) where T: Same<R> {
    if n <= 0 {
        return;
    }
    let nu = n as usize;
    let mut xa = vget(x.get_data(), ox, incx as usize, nu);
    let mut ya = T::lift(vget(y.get_data(), oy, incy as usize, nu));
    let mut ca = vget(y.get_data(), oc, incc as usize, nu);
    (kit.largv)(n, &mut xa, 1, &mut ya, 1, &mut ca, 1);
    vput(x.get_data_mut(), ox, incx as usize, nu, &xa);
    vput(y.get_data_mut(), oy, incy as usize, nu, &T::lower(ya));
    vput(y.get_data_mut(), oc, incc as usize, nu, &ca);
}

/// `y` and `c` in different arrays (the complex routines).
fn largv_w2<T: Number, R: Number>(kit: &Kit<T, R>, n: i32, x: &mut Fa<T>, ox: usize, incx: i32, y: &mut Fa<T>, oy: usize, incy: i32, c: &mut Fa<R>, oc: usize, incc: i32) {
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

fn lar2v_w<T: Number, R: Number>(kit: &Kit<T, R>, n: i32, ab: &mut Fa<T>, ox: usize, oy: usize, oz: usize, inc: i32, c: &Fa<R>, oc: usize, s: &Fa<T>, os: usize, incc: i32) {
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

fn rot_w<T: Number, R: Number>(kit: &Kit<T, R>, n: i32, x: &mut Fa<T>, ox: usize, incx: i32, oy: usize, incy: i32, c: R, s: T) {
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

fn scal_w<T: Scalar<Real = R> + Number, R: RealScalar>(n: i32, alpha: R, x: &mut Fa<T>, ox: usize, inc: i32) {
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
fn ger_w<T: Scalar + Number>(conj: bool, m: i32, n: i32, alpha: T, xa: &mut Fa<T>, ox: usize, incx: i32, y: &Fa<T>, oy: usize, incy: i32, oa: usize, lda: i32) {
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
'''
print("assembled prelude", len(prelude))
open('/tmp/lapack-rs-translate/sbgst_prelude.rs','w').write(head + allow + prelude)
