//! Window helpers for the LU / triangular / Cholesky solver family: the
//! Level 3 BLAS and `laswp` calls those routines make on sub-blocks of one
//! backing buffer, through compact copies.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    clippy::redundant_pub_crate,
    clippy::too_many_arguments
)]

use fortran_array::prelude::*;

use crate::blas::gemm::gemm;
use crate::blas::trsm::trsm;
use crate::helpers::blocks::{block, put_block};
use crate::options::{Diag, Side, Trans, Uplo};

/// `xLASWP(n, A(off), lda, k1, k2, ipiv, incx)` with the rows exchanged in
/// the reference's order (`incx < 0` runs the pivots backwards).
pub(crate) fn laswp<T: Copy>(
    n: usize,
    a: &mut [T],
    off: usize,
    lda: usize,
    k1: usize,
    k2: usize,
    ipiv: &[i32],
    forward: bool,
) {
    if n == 0 || k2 < k1 {
        return;
    }
    let order: Vec<usize> = if forward {
        (k1..=k2).collect()
    } else {
        (k1..=k2).rev().collect()
    };
    for i in order {
        let ip = ipiv[i - 1] as usize;
        if ip != i {
            for c in 0..n {
                a.swap(off + (i - 1) + c * lda, off + (ip - 1) + c * lda);
            }
        }
    }
}

/// `xTRSM` with `A` at `ao` and `B` at `bo` of the same buffer.
pub(crate) fn trsm_buf<T: Scalar + Number>(
    side: Side,
    uplo: Uplo,
    trans: Trans,
    diag: Diag,
    m: usize,
    n: usize,
    alpha: T,
    buf: &mut [T],
    ao: usize,
    lda: usize,
    bo: usize,
    ldb: usize,
) {
    let k = if side == Side::Left { m } else { n };
    let am = block(buf, ao, lda, k, k);
    let mut bm = block(buf, bo, ldb, m, n);
    let _ = trsm(
        side,
        uplo,
        trans,
        diag,
        m as i32,
        n as i32,
        alpha,
        &am,
        k.max(1) as i32,
        &mut bm,
        m.max(1) as i32,
    );
    put_block(buf, bo, ldb, m, n, &bm);
}

/// `xTRSM` with `A` and `B` in different buffers.
pub(crate) fn trsm_two<T: Scalar + Number>(
    side: Side,
    uplo: Uplo,
    trans: Trans,
    diag: Diag,
    m: usize,
    n: usize,
    alpha: T,
    a: &[T],
    ao: usize,
    lda: usize,
    b: &mut [T],
    bo: usize,
    ldb: usize,
) {
    let k = if side == Side::Left { m } else { n };
    let am = block(a, ao, lda, k, k);
    let mut bm = block(b, bo, ldb, m, n);
    let _ = trsm(
        side,
        uplo,
        trans,
        diag,
        m as i32,
        n as i32,
        alpha,
        &am,
        k.max(1) as i32,
        &mut bm,
        m.max(1) as i32,
    );
    put_block(b, bo, ldb, m, n, &bm);
}

/// `xGEMM` with `A`, `B`, `C` all in the same buffer.
pub(crate) fn gemm_buf<T: Scalar + Number>(
    ta: Trans,
    tb: Trans,
    m: usize,
    n: usize,
    k: usize,
    alpha: T,
    buf: &mut [T],
    ao: usize,
    lda: usize,
    bo: usize,
    ldb: usize,
    beta: T,
    co: usize,
    ldc: usize,
) {
    let (ar, ac) = if ta == Trans::NoTranspose {
        (m, k)
    } else {
        (k, m)
    };
    let (br, bc) = if tb == Trans::NoTranspose {
        (k, n)
    } else {
        (n, k)
    };
    let am = block(buf, ao, lda, ar, ac);
    let bm = block(buf, bo, ldb, br, bc);
    let mut cm = block(buf, co, ldc, m, n);
    let _ = gemm(
        ta,
        tb,
        m as i32,
        n as i32,
        k as i32,
        alpha,
        &am,
        ar.max(1) as i32,
        &bm,
        br.max(1) as i32,
        beta,
        &mut cm,
        m.max(1) as i32,
    );
    put_block(buf, co, ldc, m, n, &cm);
}
/// `xSCAL(n, alpha, A(off), 1)` on a window of `buf` (a scalar of exactly
/// one returns early, as in the reference).
pub(crate) fn scal_window<T: Scalar + Number>(n: usize, alpha: T, buf: &mut [T], off: usize) {
    if n == 0 || alpha == T::one() {
        return;
    }
    for x in &mut buf[off..off + n] {
        *x = alpha * *x;
    }
}

fn gather<T: Copy>(n: usize, x: &[T], xo: usize, inc: usize) -> Vec<T> {
    (0..n).map(|i| x[xo + i * inc]).collect()
}

fn scatter<T: Copy>(x: &mut [T], xo: usize, inc: usize, v: &[T]) {
    for (i, &e) in v.iter().enumerate() {
        x[xo + i * inc] = e;
    }
}

fn fa_vec<T: Number>(v: &[T]) -> FortranArray<T> {
    crate::helpers::blocks::vector(v)
}

/// `xTRMV(uplo, trans, diag, n, A(ao), lda, X(xo), incx)` with `A` and `X` in
/// the same buffer.
pub(crate) fn trmv_buf<T: Scalar + Number>(
    uplo: Uplo,
    trans: Trans,
    diag: Diag,
    n: usize,
    buf: &mut [T],
    ao: usize,
    lda: usize,
    xo: usize,
    incx: usize,
) {
    if n == 0 {
        return;
    }
    let am = block(buf, ao, lda, n, n);
    let mut xv = fa_vec(&gather(n, buf, xo, incx));
    let _ = crate::blas::trmv::trmv(
        uplo,
        trans,
        diag,
        n as i32,
        &am,
        n.max(1) as i32,
        &mut xv,
        1,
    );
    scatter(buf, xo, incx, &xv.get_data()[..n]);
}

/// `xTRMM` with `A` at `ao` and `B` at `bo` of one buffer.
pub(crate) fn trmm_buf<T: Scalar + Number>(
    side: Side,
    uplo: Uplo,
    trans: Trans,
    diag: Diag,
    m: usize,
    n: usize,
    alpha: T,
    buf: &mut [T],
    ao: usize,
    lda: usize,
    bo: usize,
    ldb: usize,
) {
    if m == 0 || n == 0 {
        return;
    }
    let k = if side == Side::Left { m } else { n };
    let am = block(buf, ao, lda, k, k);
    let mut bm = block(buf, bo, ldb, m, n);
    let _ = crate::blas::trmm::trmm(
        side,
        uplo,
        trans,
        diag,
        m as i32,
        n as i32,
        alpha,
        &am,
        k.max(1) as i32,
        &mut bm,
        m.max(1) as i32,
    );
    put_block(buf, bo, ldb, m, n, &bm);
}

/// `xGEMV(trans, m, n, alpha, A(ao), lda, X(xo), incx, beta, Y(yo), incy)` all
/// in one buffer.
pub(crate) fn gemv_buf<T: Scalar + Number>(
    trans: Trans,
    m: usize,
    n: usize,
    alpha: T,
    buf: &mut [T],
    ao: usize,
    lda: usize,
    xo: usize,
    incx: usize,
    beta: T,
    yo: usize,
    incy: usize,
) {
    let (xl, yl) = if trans == Trans::NoTranspose {
        (n, m)
    } else {
        (m, n)
    };
    let am = block(buf, ao, lda, m, n);
    let xv = fa_vec(&gather(xl, buf, xo, incx));
    let mut yv = fa_vec(&gather(yl, buf, yo, incy));
    let _ = crate::blas::gemv::gemv(
        trans,
        m as i32,
        n as i32,
        alpha,
        &am,
        m.max(1) as i32,
        &xv,
        1,
        beta,
        &mut yv,
        1,
    );
    scatter(buf, yo, incy, &yv.get_data()[..yl]);
}
/// `xSYRK` / `xHERK` with `A` and `C` in one buffer (`herk` takes a real
/// `alpha`/`beta`, passed here as elements).
pub(crate) fn rk_buf<T: Scalar + Number>(
    hermitian: bool,
    nota: bool,
    upper: bool,
    n: usize,
    k: usize,
    alpha: T,
    buf: &mut [T],
    ao: usize,
    lda: usize,
    beta: T,
    co: usize,
    ldc: usize,
) {
    if n == 0 {
        return;
    }
    let (ar, ac) = if nota { (n, k) } else { (k, n) };
    let am = block(buf, ao, lda, ar, ac);
    let mut cm = block(buf, co, ldc, n, n);
    if hermitian {
        let _ = crate::blas::herk::herk(
            nota,
            upper,
            n as i32,
            k as i32,
            alpha.real_part(),
            &am,
            ar.max(1) as i32,
            beta.real_part(),
            &mut cm,
            n.max(1) as i32,
        );
    } else {
        let _ = crate::blas::syrk::syrk(
            nota,
            upper,
            n as i32,
            k as i32,
            alpha,
            &am,
            ar.max(1) as i32,
            beta,
            &mut cm,
            n.max(1) as i32,
        );
    }
    put_block(buf, co, ldc, n, n, &cm);
}

/// `xDOT` / `xDOTC` of two strided vectors in one buffer.
pub(crate) fn dot_buf<T: Scalar + Number>(
    n: usize,
    buf: &[T],
    xo: usize,
    incx: usize,
    yo: usize,
    incy: usize,
    conj: bool,
) -> T {
    let xv = fa_vec(&gather(n, buf, xo, incx));
    let yv = fa_vec(&gather(n, buf, yo, incy));
    crate::blas::dot::dot(n as i32, &xv, 1, &yv, 1, conj)
}

/// `xSCAL(n, alpha, X(xo), inc)` with a stride.
pub(crate) fn scal_inc<T: Scalar + Number>(
    n: usize,
    alpha: T,
    buf: &mut [T],
    xo: usize,
    inc: usize,
) {
    if alpha == T::one() {
        return;
    }
    for i in 0..n {
        buf[xo + i * inc] = alpha * buf[xo + i * inc];
    }
}

/// `ZDSCAL`/`DSCAL` by a real factor with a stride.
pub(crate) fn rscal_inc<T: Scalar + Number>(
    n: usize,
    alpha: T::Real,
    buf: &mut [T],
    xo: usize,
    inc: usize,
) {
    if alpha == <T::Real as num_core::One>::one() {
        return;
    }
    for i in 0..n {
        buf[xo + i * inc] = buf[xo + i * inc].scale_real(alpha);
    }
}

/// `xLACGV(n, X(xo), inc)`.
pub(crate) fn lacgv_inc<T: Scalar + Number>(n: usize, buf: &mut [T], xo: usize, inc: usize) {
    for i in 0..n {
        buf[xo + i * inc] = buf[xo + i * inc].conjugate();
    }
}
