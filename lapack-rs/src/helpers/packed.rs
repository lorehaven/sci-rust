//! Windowed calls to the packed-storage BLAS kernels on slices.

#![allow(
    clippy::too_many_arguments,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::redundant_pub_crate,
    clippy::assign_op_pattern,
    clippy::missing_const_for_fn
)]

use fortran_array::prelude::*;

use crate::blas::spr::spr;
use crate::blas::tpmv::tpmv;
use crate::blas::tpsv::tpsv;
use crate::options::{Diag, Trans, Uplo};

/// Number of entries of a packed triangle of order `n`.
pub(crate) const fn plen(n: usize) -> usize {
    n * (n + 1) / 2
}

/// A packed triangle as a read-only vector view, without a copy.
fn vec_view<T: Number>(s: &[T]) -> MatRef<'_, T> {
    MatRef::new(s, s.len().max(1), s.len().max(1), 1)
}

fn fa<T: Number>(s: &[T]) -> FortranArray<T> {
    FortranArray::new(s, &[s.len().max(1)])
}

/// `xTPSV(uplo, trans, diag, n, A(ao), x(xo), 1)` with matrix and vector in one buffer.
pub(crate) fn tpsv_s<T: Scalar + Number>(
    uplo: Uplo,
    trans: Trans,
    diag: Diag,
    n: usize,
    buf: &mut [T],
    ao: usize,
    xo: usize,
) {
    if n == 0 {
        return;
    }
    let ap = vec_view(&buf[ao..ao + plen(n)]);
    let mut x = fa(&buf[xo..xo + n]);
    let _ = tpsv(uplo, trans, diag, n as i32, &ap, &mut x, 1);
    buf[xo..xo + n].copy_from_slice(x.get_data());
}

/// `xTPSV` with the matrix in `a` and a strided vector in `x`.
pub(crate) fn tpsv_x<T: Scalar + Number>(
    uplo: Uplo,
    trans: Trans,
    diag: Diag,
    n: usize,
    a: &[T],
    ao: usize,
    x: &mut [T],
    xo: usize,
    incx: usize,
) {
    if n == 0 {
        return;
    }
    let ap = vec_view(&a[ao..ao + plen(n)]);
    let mut xv = FortranArray::new(&(0..n).map(|i| x[xo + i * incx]).collect::<Vec<_>>(), &[n]);
    let _ = tpsv(uplo, trans, diag, n as i32, &ap, &mut xv, 1);
    for i in 0..n {
        x[xo + i * incx] = xv.get_data()[i];
    }
}

/// `xTPMV(uplo, trans, diag, n, A(ao), x(xo), 1)` with matrix and vector in one buffer.
pub(crate) fn tpmv_s<T: Scalar + Number>(
    uplo: Uplo,
    trans: Trans,
    diag: Diag,
    n: usize,
    buf: &mut [T],
    ao: usize,
    xo: usize,
) {
    if n == 0 {
        return;
    }
    let ap = vec_view(&buf[ao..ao + plen(n)]);
    let mut x = fa(&buf[xo..xo + n]);
    let _ = tpmv(uplo, trans, diag, n as i32, &ap, &mut x, 1);
    buf[xo..xo + n].copy_from_slice(x.get_data());
}

/// `xSPR` / `xHPR(uplo, n, alpha, buf(xo), 1, buf(apo))` in one buffer.
pub(crate) fn spr_s<T: Scalar + Number>(
    cx: bool,
    uplo: Uplo,
    n: usize,
    alpha: T,
    buf: &mut [T],
    xo: usize,
    apo: usize,
) {
    if n == 0 {
        return;
    }
    let x = fa(&buf[xo..xo + n]);
    let len = plen(n);
    let mut ap = MatMut::new(&mut buf[apo..apo + len], len, len, 1);
    let _ = spr(cx, uplo, n as i32, alpha, &x, 1, &mut ap);
}

/// `xSCAL`/`xDSCAL` by a real factor on `buf[off..off+n]` (no-op for a factor of exactly one).
pub(crate) fn scal_real<T: Scalar + Number>(buf: &mut [T], off: usize, n: usize, alpha: T::Real) {
    if n == 0 || alpha == <T::Real as num_core::One>::one() {
        return;
    }
    for v in &mut buf[off..off + n] {
        *v = v.scale_real(alpha);
    }
}

/// `xSCAL` by a scalar of the element type (no-op for exactly one).
pub(crate) fn scal_t<T: Scalar + Number>(buf: &mut [T], off: usize, n: usize, alpha: T) {
    if n == 0 || alpha == T::one() {
        return;
    }
    for v in &mut buf[off..off + n] {
        *v = *v * alpha;
    }
}
