//! Complex column kernels for the Jacobi SVD routines (`cgsvj0`, `zgsvj0`,
//! `cgsvj1`, `zgsvj1`, `cgesvj`, `zgesvj`): the same exact arithmetic as the
//! reference BLAS calls they replace.

#![allow(
    clippy::assign_op_pattern,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::float_cmp,
    clippy::many_single_char_names,
    clippy::missing_const_for_fn,
    clippy::redundant_pub_crate,
    clippy::suboptimal_flops,
    clippy::too_many_arguments
)]

use fortran_array::prelude::*;
use num_core::complex::Complex;

use crate::helpers::blocks::{block, put_block, vector};
use crate::helpers::jacobi::Ops;
use crate::lascl::lascl;
use crate::lassq::lassq as lassq_parts;
use crate::options::MatrixType;

/// A complex element type with its real counterpart's [`Ops`].
pub(crate) trait CJ: Scalar + Number {
    /// `DZNRM2`/`SCNRM2` of a dense vector.
    fn nrm2(x: &[Self]) -> Self::Real;
    /// `ZLASSQ`/`CLASSQ` of a dense vector.
    fn lassq(x: &[Self], scale: &mut Self::Real, sumsq: &mut Self::Real);
    /// `ZLASCL('G', 0, 0, cfrom, cto, m, n, A, ...)` on a compact block.
    fn lascl_g(cfrom: Self::Real, cto: Self::Real, m: usize, n: usize, a: &mut [Self]);
    /// `ZLASCL(kind, 0, 0, cfrom, cto, m, n, A, lda)` on the leading block.
    fn lascl_kind(
        kind: MatrixType,
        cfrom: Self::Real,
        cto: Self::Real,
        m: usize,
        n: usize,
        a: &mut [Self],
        lda: usize,
    );
}

macro_rules! impl_cj {
    ($r:ty) => {
        impl CJ for Complex<$r> {
            fn nrm2(x: &[Self]) -> $r {
                let v = vector(x);
                crate::blas::nrm2::nrm2_complex(x.len() as i32, &v, 1)
            }
            fn lassq(x: &[Self], scale: &mut $r, sumsq: &mut $r) {
                let v = vector(x);
                lassq_parts(
                    x.len() as i32,
                    &v,
                    1,
                    scale,
                    sumsq,
                    |z: Complex<$r>| [z.re.abs(), z.im.abs()],
                    2,
                );
            }
            fn lascl_g(cfrom: $r, cto: $r, m: usize, n: usize, a: &mut [Self]) {
                Self::lascl_kind(MatrixType::General, cfrom, cto, m, n, a, m.max(1));
            }
            fn lascl_kind(
                kind: MatrixType,
                cfrom: $r,
                cto: $r,
                m: usize,
                n: usize,
                a: &mut [Self],
                lda: usize,
            ) {
                let mut b = block(a, 0, lda, m, n);
                let _ = lascl(
                    kind,
                    0,
                    0,
                    cfrom,
                    cto,
                    m as i32,
                    n as i32,
                    &mut b,
                    m.max(1) as i32,
                    <$r as Ops>::safe_min(),
                );
                put_block(a, 0, lda, m, n, &b);
            }
        }
    };
}
impl_cj!(f32);
impl_cj!(f64);

/// `ZDOTC(m, A(1,p), 1, A(1,q), 1)`.
pub(crate) fn dotc_cols<T: Scalar + Number>(a: &[T], m: usize, po: usize, qo: usize) -> T {
    let mut t = T::zero();
    for i in 0..m {
        t = t + a[po + i].conjugate() * a[qo + i];
    }
    t
}

/// `ZDOTC(m, WORK, 1, A(1,q), 1)`.
pub(crate) fn dotc_work_a<T: Scalar + Number>(w: &[T], a: &[T], m: usize, qo: usize) -> T {
    let mut t = T::zero();
    for i in 0..m {
        t = t + w[i].conjugate() * a[qo + i];
    }
    t
}

/// `ZDOTC(m, A(1,p), 1, WORK, 1)`.
pub(crate) fn dotc_a_work<T: Scalar + Number>(a: &[T], w: &[T], m: usize, po: usize) -> T {
    let mut t = T::zero();
    for i in 0..m {
        t = t + a[po + i].conjugate() * w[i];
    }
    t
}

/// `ZAXPY(m, alpha, WORK, 1, A(1,y), 1)` (a zero `CABS1(alpha)` returns early).
pub(crate) fn axpy_work_c<T: Scalar + Number>(alpha: T, w: &[T], a: &mut [T], m: usize, yo: usize) {
    if alpha.abs1() == <T::Real as num_core::Zero>::zero() {
        return;
    }
    for i in 0..m {
        a[yo + i] = a[yo + i] + alpha * w[i];
    }
}

/// `ZROT(m, A(1,p), 1, A(1,q), 1, c, s)` with real `c`.
pub(crate) fn rot_cols<T: Scalar + Number>(
    a: &mut [T],
    m: usize,
    po: usize,
    qo: usize,
    c: T::Real,
    s: T,
) {
    let cc = T::from_real(c);
    let sconj = s.conjugate();
    for i in 0..m {
        let (x0, y0) = (a[po + i], a[qo + i]);
        let temp = cc * x0 + s * y0;
        a[qo + i] = cc * y0 - sconj * x0;
        a[po + i] = temp;
    }
}

/// `ZSWAP` of two columns.
pub(crate) fn swap_cols_c<T: Copy>(a: &mut [T], m: usize, po: usize, qo: usize) {
    for i in 0..m {
        a.swap(po + i, qo + i);
    }
}

/// `ZCOPY(m, A(1,p), 1, WORK, 1)`.
pub(crate) fn copy_col_c<T: Copy>(a: &[T], m: usize, po: usize, work: &mut [T]) {
    work[..m].copy_from_slice(&a[po..po + m]);
}

/// `DZNRM2(m, A(1,p), 1)`.
pub(crate) fn nrm2_col_c<T: CJ>(a: &[T], m: usize, po: usize) -> T::Real {
    T::nrm2(&a[po..po + m])
}

/// `T*SQRT(AAPP)` after `ZLASSQ(m, A(1,p), 1, T=0, AAPP=1)`.
pub(crate) fn sva_norm_c<T: CJ>(a: &[T], m: usize, po: usize) -> T::Real {
    let (mut t, mut aapp) = (
        <T::Real as num_core::Zero>::zero(),
        <T::Real as num_core::One>::one(),
    );
    T::lassq(&a[po..po + m], &mut t, &mut aapp);
    t * num_core::Float::sqrt(aapp)
}

/// `ZDSCAL(m, sa, A(1,p), 1)` with a real scalar (one returns early).
pub(crate) fn dscal_col_c<T: Scalar + Number>(a: &mut [T], m: usize, sa: T::Real, po: usize) {
    if sa == <T::Real as num_core::One>::one() {
        return;
    }
    for x in &mut a[po..po + m] {
        *x = x.scale_real(sa);
    }
}
