//! Column-level kernels shared by the Jacobi SVD routines (`gsvj0`, `gsvj1`,
//! `gesvj`), operating on flat column-major slices with the exact arithmetic
//! of the reference BLAS calls they replace.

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

use crate::helpers::blocks::{block, vector};
use crate::helpers::sum_squares::SumSqScale;
use crate::lamch::{MachineParam, dlamch, slamch};
use crate::lascl::lascl;
use crate::lassq::lassq_slice;
use crate::options::MatrixType;

/// Per-precision constants the Jacobi kernels need.
pub(crate) trait Ops: RealScalar + SumSqScale {
    fn safe_min() -> Self;
    fn eps() -> Self;
    fn overflow() -> Self;
}
impl Ops for f32 {
    fn safe_min() -> Self {
        slamch(MachineParam::SafeMin)
    }
    fn eps() -> Self {
        slamch(MachineParam::Eps)
    }
    fn overflow() -> Self {
        slamch(MachineParam::OverflowThreshold)
    }
}
impl Ops for f64 {
    fn safe_min() -> Self {
        dlamch(MachineParam::SafeMin)
    }
    fn eps() -> Self {
        dlamch(MachineParam::Eps)
    }
    fn overflow() -> Self {
        dlamch(MachineParam::OverflowThreshold)
    }
}

/// `DDOT(m, A(1,p), 1, A(1,q), 1)`.
pub(crate) fn dot_cols<R: RealScalar>(a: &[R], m: usize, po: usize, qo: usize) -> R {
    let mut t = R::zero();
    for i in 0..m {
        t = t + a[po + i] * a[qo + i];
    }
    t
}

/// `DDOT(m, WORK, 1, A(1,q), 1)`.
pub(crate) fn dot_work<R: RealScalar>(w: &[R], a: &[R], m: usize, qo: usize) -> R {
    let mut t = R::zero();
    for i in 0..m {
        t = t + w[i] * a[qo + i];
    }
    t
}

/// `DNRM2(m, A(1,p), 1)`.
pub(crate) fn nrm2_col<R: RealScalar + SumSqScale>(a: &[R], m: usize, po: usize) -> R {
    let v = vector(&a[po..po + m]);
    crate::blas::nrm2::nrm2_real(m as i32, &v, 1)
}

/// `T*SQRT(AAPP)*D` after `DLASSQ(m, A(1,p), 1, T=0, AAPP=1)`.
pub(crate) fn sva_norm<R: RealScalar + SumSqScale>(a: &[R], m: usize, po: usize, d: R) -> R {
    let (mut t, mut aapp) = (R::zero(), R::one());
    lassq_slice(&a[po..po + m], &mut t, &mut aapp);
    t * aapp.sqrt() * d
}

/// `DSWAP(m, A(1,p), 1, A(1,q), 1)`.
pub(crate) fn swap_cols<R: RealScalar>(a: &mut [R], m: usize, po: usize, qo: usize) {
    for i in 0..m {
        a.swap(po + i, qo + i);
    }
}

/// `DAXPY(m, alpha, A(1,x), 1, A(1,y), 1)` (a zero `alpha` returns early).
pub(crate) fn axpy_cols<R: RealScalar>(a: &mut [R], m: usize, alpha: R, xo: usize, yo: usize) {
    if alpha == R::zero() {
        return;
    }
    for i in 0..m {
        let x = a[xo + i];
        a[yo + i] = a[yo + i] + alpha * x;
    }
}

/// `DAXPY(m, alpha, WORK, 1, A(1,y), 1)`.
pub(crate) fn axpy_work<R: RealScalar>(alpha: R, w: &[R], a: &mut [R], m: usize, yo: usize) {
    if alpha == R::zero() {
        return;
    }
    for i in 0..m {
        a[yo + i] = a[yo + i] + alpha * w[i];
    }
}

/// `DROTM` with `DPARAM(1) = 0` (the `H11 = H22 = 1` form), `h21 = DPARAM(3)`,
/// `h12 = DPARAM(4)`, on columns `p` and `q`.
pub(crate) fn rotm_cols<R: RealScalar>(
    a: &mut [R],
    m: usize,
    po: usize,
    qo: usize,
    h21: R,
    h12: R,
) {
    for i in 0..m {
        let w = a[po + i];
        let z = a[qo + i];
        a[po + i] = w + z * h12;
        a[qo + i] = w * h21 + z;
    }
}

/// `DCOPY(m, A(1,p), 1, WORK, 1)`.
pub(crate) fn copy_col<R: RealScalar>(a: &[R], m: usize, po: usize, work: &mut [R]) {
    work[..m].copy_from_slice(&a[po..po + m]);
}

/// `DLASCL('G', 0, 0, cfrom, cto, m, 1, WORK, lda)`.
pub(crate) fn lascl_g<R: Ops>(cfrom: R, cto: R, m: usize, work: &mut [R], _lda: i32) {
    let ldm = m.max(1);
    let mut v = block(&work[..m], 0, ldm, m, 1);
    let _ = lascl(
        MatrixType::General,
        0,
        0,
        cfrom,
        cto,
        m as i32,
        1,
        &mut v,
        ldm as i32,
        R::safe_min(),
    );
    work[..m].copy_from_slice(&v.get_data()[..m]);
}

/// `DLASCL('G', 0, 0, cfrom, cto, m, 1, A(1,p), lda)`.
pub(crate) fn lascl_g_col<R: Ops>(cfrom: R, cto: R, m: usize, a: &mut [R], po: usize, lda: i32) {
    lascl_g(cfrom, cto, m, &mut a[po..po + m], lda);
}

/// `DCOPY` then `DLASCL(aapp -> d)` of column `p` into `WORK`.
pub(crate) fn scaled_col<R: Ops>(a: &[R], m: usize, po: usize, cfrom: R, cto: R, work: &mut [R]) {
    copy_col(a, m, po, work);
    lascl_g(cfrom, cto, m, work, m as i32);
}

/// `DSCAL(m, sa, A(1,p), 1)` (a scalar of exactly one returns early).
pub(crate) fn scal_col<R: RealScalar>(a: &mut [R], m: usize, sa: R, po: usize) {
    if sa == R::one() {
        return;
    }
    for x in &mut a[po..po + m] {
        *x = *x * sa;
    }
}

/// `DLASCL(kind, 0, 0, cfrom, cto, m, n, A, lda)` on the leading `m`-by-`n`
/// block.
pub(crate) fn lascl_block<R: Ops>(
    kind: MatrixType,
    cfrom: R,
    cto: R,
    m: usize,
    n: usize,
    a: &mut [R],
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
        R::safe_min(),
    );
    crate::helpers::blocks::put_block(a, 0, lda, m, n, &b);
}
