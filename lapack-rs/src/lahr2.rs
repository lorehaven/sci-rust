//! Reduces the first `nb` columns of a general matrix so that elements below
//! the `k`-th subdiagonal are zero, returning the matrices needed to apply
//! the reduction to the rest of the matrix.
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! `lahr2` reduces the first `nb` columns of `A` (`n` by `n - k + 1`) so that
//! the elements below the `k`-th subdiagonal are zero. The reduction is
//! performed by an orthogonal (unitary) similarity transformation
//! `Q**H * A * Q`. It returns the matrices `V` and `T` which determine
//! `Q = I - V*T*V**H`, and `Y = A*V*T`. Used by [`crate::gehrd`].
//!
//! # Arguments
//! - `n`: The order of `A`.
//! - `k`: The offset for the reduction; elements below the `k`-th
//!   subdiagonal in the first `nb` columns are reduced to zero (`k < n`).
//! - `nb`: The number of columns to be reduced.
//! - `a`: `[in,out]` - `n` by `n - k + 1`. On exit the elements on and above
//!   the `k`-th subdiagonal of the first `nb` columns are overwritten with
//!   the corresponding elements of the reduced matrix; the elements below
//!   the `k`-th subdiagonal, with `tau`, are the reflectors.
//! - `lda`: Leading dimension of `A`.
//! - `tau`: The scalar factors of the reflectors, dimension `nb`.
//! - `t`, `ldt`: The `nb` by `nb` upper triangular factor `T`.
//! - `y`, `ldy`: The `n` by `nb` matrix `Y`.
//!
//! # Note
//! There are no argument checks in the reference. One generic kernel serves
//! all four precisions: the complex reference conjugates the row
//! `A(k+i-1, 1:i-1)` around one `gemv` and uses the conjugate-transpose
//! operations where the real one uses the transpose, which
//! `Scalar::conjugate` and `Trans::ConjugateTranspose` (identical to
//! `Transpose` for real types) reproduce.

use fortran_array::prelude::*;

use crate::blas::axpy::{caxpy, daxpy, saxpy, zaxpy};
use crate::blas::gemm::{cgemm, dgemm, sgemm, zgemm};
use crate::blas::gemv::{cgemv, dgemv, sgemv, zgemv};
use crate::blas::scal::{cscal, dscal, sscal, zscal};
use crate::blas::trmm::{ctrmm, dtrmm, strmm, ztrmm};
use crate::blas::trmv::{ctrmv, dtrmv, strmv, ztrmv};
use crate::error::Result;
use crate::gebd2::{Larfg, larfg_strided};
use crate::helpers::blocks::{blk, put_block, vget, vput};
use crate::lacpy::{clacpy, dlacpy, slacpy, zlacpy};
use crate::larfg::{clarfg, dlarfg, slarfg, zlarfg};
use crate::options::{Diag, Side, Trans, Uplo};

pub(crate) type Gemv<T> = fn(
    Trans,
    i32,
    i32,
    T,
    &FortranArray<T>,
    i32,
    &FortranArray<T>,
    i32,
    T,
    &mut FortranArray<T>,
    i32,
) -> Result<()>;
pub(crate) type Trmv<T> =
    fn(Uplo, Trans, Diag, i32, &FortranArray<T>, i32, &mut FortranArray<T>, i32) -> Result<()>;
pub(crate) type Axpy<T> = fn(i32, T, &FortranArray<T>, i32, &mut FortranArray<T>, i32);
pub(crate) type Scal<T> = fn(i32, T, &mut FortranArray<T>, i32);
pub(crate) type Trmm<T> = fn(
    Side,
    Uplo,
    Trans,
    Diag,
    i32,
    i32,
    T,
    &FortranArray<T>,
    i32,
    &mut FortranArray<T>,
    i32,
) -> Result<()>;
pub(crate) type Gemm<T> = fn(
    Trans,
    Trans,
    i32,
    i32,
    i32,
    T,
    &FortranArray<T>,
    i32,
    &FortranArray<T>,
    i32,
    T,
    &mut FortranArray<T>,
    i32,
) -> Result<()>;
pub(crate) type Lacpy<T> =
    fn(Option<Uplo>, i32, i32, &FortranArray<T>, i32, &mut FortranArray<T>, i32);

/// The building blocks for one precision.
#[derive(Clone, Copy)]
pub(crate) struct Kit<T: Number> {
    pub trans: Trans,
    pub gemv: Gemv<T>,
    pub trmv: Trmv<T>,
    pub axpy: Axpy<T>,
    pub scal: Scal<T>,
    pub trmm: Trmm<T>,
    pub gemm: Gemm<T>,
    pub lacpy: Lacpy<T>,
    pub larfg: Larfg<T>,
}

macro_rules! lahr2_wrapper {
    ($(#[$doc:meta])* $name:ident, $t:ty, $ct:expr, $gemv:ident, $trmv:ident, $axpy:ident,
     $scal:ident, $trmm:ident, $gemm:ident, $lacpy:ident, $larfg:ident) => {
        $(#[$doc])*
        ///
        /// # Errors
        ///
        /// See the module docs.
        pub fn $name(
            n: i32,
            k: i32,
            nb: i32,
            a: &mut FortranArray<$t>,
            lda: i32,
            tau: &mut FortranArray<$t>,
            t: &mut FortranArray<$t>,
            ldt: i32,
            y: &mut FortranArray<$t>,
            ldy: i32,
        ) -> Result<()> {
            let kit = Kit {
                trans: $ct,
                gemv: $gemv,
                trmv: $trmv,
                axpy: $axpy,
                scal: $scal,
                trmm: $trmm,
                gemm: $gemm,
                lacpy: $lacpy,
                larfg: $larfg,
            };
            lahr2(n, k, nb, a, lda, tau, t, ldt, y, ldy, &kit)
        }
    };
}

lahr2_wrapper!(
    /// Real Single Precision implementation of `lahr2`
    slahr2,
    f32,
    Trans::Transpose,
    sgemv,
    strmv,
    saxpy,
    sscal,
    strmm,
    sgemm,
    slacpy,
    slarfg
);
lahr2_wrapper!(
    /// Real Double Precision implementation of `lahr2`
    dlahr2,
    f64,
    Trans::Transpose,
    dgemv,
    dtrmv,
    daxpy,
    dscal,
    dtrmm,
    dgemm,
    dlacpy,
    dlarfg
);
lahr2_wrapper!(
    /// Complex Single Precision implementation of `lahr2`
    clahr2,
    num_core::complex::Complex<f32>,
    Trans::ConjugateTranspose,
    cgemv,
    ctrmv,
    caxpy,
    cscal,
    ctrmm,
    cgemm,
    clacpy,
    clarfg
);
lahr2_wrapper!(
    /// Complex Double Precision implementation of `lahr2`
    zlahr2,
    num_core::complex::Complex<f64>,
    Trans::ConjugateTranspose,
    zgemv,
    ztrmv,
    zaxpy,
    zscal,
    ztrmm,
    zgemm,
    zlacpy,
    zlarfg
);

#[allow(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::many_single_char_names,
    clippy::cast_sign_loss,
    clippy::cast_possible_wrap,
    clippy::cast_possible_truncation
)]
pub(crate) fn lahr2<T: Scalar<Real = R> + Number + std::ops::Neg<Output = T>, R: RealScalar>(
    n: i32,
    k: i32,
    nb: i32,
    a: &mut FortranArray<T>,
    lda: i32,
    tau: &mut FortranArray<T>,
    t: &mut FortranArray<T>,
    ldt: i32,
    y: &mut FortranArray<T>,
    ldy: i32,
    kit: &Kit<T>,
) -> Result<()> {
    if n <= 1 {
        return Ok(());
    }
    let (zero, one) = (T::zero(), T::one());
    let (lda_u, ldt_u, ldy_u) = (lda as usize, ldt as usize, ldy as usize);
    let ia = |r: i32, c: i32| (r - 1) as usize + (c - 1) as usize * lda_u;
    let it = |r: i32, c: i32| (r - 1) as usize + (c - 1) as usize * ldt_u;
    let iy = |r: i32, c: i32| (r - 1) as usize + (c - 1) as usize * ldy_u;
    let ad = a.get_data_mut();
    let td = t.get_data_mut();
    let yd = y.get_data_mut();
    let taud = tau.get_data_mut();
    let ct = kit.trans;
    let mut ei = zero;

    for i in 1..=nb {
        if i > 1 {
            // Update A(K+1:N,I): A(:,I) -= Y(K+1:N,1:I-1) * conj(A(K+I-1,1:I-1))'
            let row = ia(k + i - 1, 1);
            for c in 0..(i - 1) as usize {
                ad[row + c * lda_u] = ad[row + c * lda_u].conjugate();
            }
            let xv = vget(ad, row, lda_u, (i - 1) as usize);
            let mut yv = vget(ad, ia(k + 1, i), 1, (n - k) as usize);
            crate::blas::gemv::gemv_s(
                Trans::NoTranspose,
                n - k,
                i - 1,
                -one,
                yd,
                iy(k + 1, 1),
                ldy,
                xv.get_data(),
                0,
                1,
                one,
                yv.get_data_mut(),
                0,
                1,
            )?;
            vput(ad, ia(k + 1, i), 1, (n - k) as usize, &yv);
            for c in 0..(i - 1) as usize {
                ad[row + c * lda_u] = ad[row + c * lda_u].conjugate();
            }

            // Apply I - V * T**H * V**H to this column (call it b) from the
            // left, using the last column of T as workspace.
            // w := V1**H * b1
            let src = vget(ad, ia(k + 1, i), 1, (i - 1) as usize);
            vput(td, it(1, nb), 1, (i - 1) as usize, &src);
            let (v1, ldv1) = blk(ad, ia(k + 1, 1), lda_u, (i - 1) as usize, (i - 1) as usize);
            let mut w = vget(td, it(1, nb), 1, (i - 1) as usize);
            (kit.trmv)(Uplo::Lower, ct, Diag::Unit, i - 1, &v1, ldv1, &mut w, 1)?;
            vput(td, it(1, nb), 1, (i - 1) as usize, &w);

            // w := w + V2**H * b2
            let b2 = vget(ad, ia(k + i, i), 1, (n - k - i + 1) as usize);
            crate::blas::gemv::gemv_s(
                ct,
                n - k - i + 1,
                i - 1,
                one,
                ad,
                ia(k + i, 1),
                lda,
                b2.get_data(),
                0,
                1,
                one,
                w.get_data_mut(),
                0,
                1,
            )?;
            vput(td, it(1, nb), 1, (i - 1) as usize, &w);

            // w := T**H * w
            let (tm, ldtm) = blk(td, 0, ldt_u, (i - 1) as usize, (i - 1) as usize);
            (kit.trmv)(Uplo::Upper, ct, Diag::NonUnit, i - 1, &tm, ldtm, &mut w, 1)?;
            vput(td, it(1, nb), 1, (i - 1) as usize, &w);

            // b2 := b2 - V2 * w
            let mut b2 = vget(ad, ia(k + i, i), 1, (n - k - i + 1) as usize);
            crate::blas::gemv::gemv_s(
                Trans::NoTranspose,
                n - k - i + 1,
                i - 1,
                -one,
                ad,
                ia(k + i, 1),
                lda,
                w.get_data(),
                0,
                1,
                one,
                b2.get_data_mut(),
                0,
                1,
            )?;
            vput(ad, ia(k + i, i), 1, (n - k - i + 1) as usize, &b2);

            // w := V1 * w
            (kit.trmv)(
                Uplo::Lower,
                Trans::NoTranspose,
                Diag::Unit,
                i - 1,
                &v1,
                ldv1,
                &mut w,
                1,
            )?;
            vput(td, it(1, nb), 1, (i - 1) as usize, &w);

            // b1 := b1 - w
            let mut b1 = vget(ad, ia(k + 1, i), 1, (i - 1) as usize);
            (kit.axpy)(i - 1, -one, &w, 1, &mut b1, 1);
            vput(ad, ia(k + 1, i), 1, (i - 1) as usize, &b1);

            ad[ia(k + i - 1, i - 1)] = ei;
        }

        // Generate the elementary reflector H(I) to annihilate A(K+I+1:N,I).
        let mut alpha = ad[ia(k + i, i)];
        let mut tau_i = zero;
        larfg_strided(
            ad,
            ia((k + i + 1).min(n), i),
            (n - k - i) as usize,
            1,
            n - k - i + 1,
            &mut alpha,
            &mut tau_i,
            kit.larfg,
        )?;
        taud[(i - 1) as usize] = tau_i;
        ei = alpha;
        ad[ia(k + i, i)] = one;

        // Compute Y(K+1:N,I).
        let (am, ldam) = blk(
            ad,
            ia(k + 1, i + 1),
            lda_u,
            (n - k) as usize,
            (n - k - i + 1) as usize,
        );
        let v = vget(ad, ia(k + i, i), 1, (n - k - i + 1) as usize);
        let mut yv = vget(yd, iy(k + 1, i), 1, (n - k) as usize);
        (kit.gemv)(
            Trans::NoTranspose,
            n - k,
            n - k - i + 1,
            one,
            &am,
            ldam,
            &v,
            1,
            zero,
            &mut yv,
            1,
        )?;

        let (v2, ldv2) = blk(
            ad,
            ia(k + i, 1),
            lda_u,
            (n - k - i + 1) as usize,
            (i - 1) as usize,
        );
        let mut tv = vget(td, it(1, i), 1, (i - 1) as usize);
        (kit.gemv)(
            ct,
            n - k - i + 1,
            i - 1,
            one,
            &v2,
            ldv2,
            &v,
            1,
            zero,
            &mut tv,
            1,
        )?;
        let (ym, ldm) = blk(yd, iy(k + 1, 1), ldy_u, (n - k) as usize, (i - 1) as usize);
        (kit.gemv)(
            Trans::NoTranspose,
            n - k,
            i - 1,
            -one,
            &ym,
            ldm,
            &tv,
            1,
            one,
            &mut yv,
            1,
        )?;
        (kit.scal)(n - k, tau_i, &mut yv, 1);
        vput(yd, iy(k + 1, i), 1, (n - k) as usize, &yv);

        // Compute T(1:I,I).
        (kit.scal)(i - 1, -tau_i, &mut tv, 1);
        let (tm, ldtm) = blk(td, 0, ldt_u, (i - 1) as usize, (i - 1) as usize);
        (kit.trmv)(
            Uplo::Upper,
            Trans::NoTranspose,
            Diag::NonUnit,
            i - 1,
            &tm,
            ldtm,
            &mut tv,
            1,
        )?;
        vput(td, it(1, i), 1, (i - 1) as usize, &tv);
        td[it(i, i)] = tau_i;
    }
    ad[ia(k + nb, nb)] = ei;

    // Compute Y(1:K,1:NB).
    let (ku, nbu) = (k as usize, nb as usize);
    let (src, ldsrc) = blk(ad, ia(1, 2), lda_u, ku, nbu);
    let (mut ym, ldm) = blk(yd, 0, ldy_u, ku, nbu);
    (kit.lacpy)(None, k, nb, &src, ldsrc, &mut ym, ldm);
    let (v1, ldv1) = blk(ad, ia(k + 1, 1), lda_u, nbu, nbu);
    (kit.trmm)(
        Side::Right,
        Uplo::Lower,
        Trans::NoTranspose,
        Diag::Unit,
        k,
        nb,
        one,
        &v1,
        ldv1,
        &mut ym,
        ldm,
    )?;
    if n > k + nb {
        let (am, ldam) = blk(ad, ia(1, 2 + nb), lda_u, ku, (n - k - nb) as usize);
        let (bm, ldbm) = blk(ad, ia(k + 1 + nb, 1), lda_u, (n - k - nb) as usize, nbu);
        (kit.gemm)(
            Trans::NoTranspose,
            Trans::NoTranspose,
            k,
            nb,
            n - k - nb,
            one,
            &am,
            ldam,
            &bm,
            ldbm,
            one,
            &mut ym,
            ldm,
        )?;
    }
    let (tm, ldtm) = blk(td, 0, ldt_u, nbu, nbu);
    (kit.trmm)(
        Side::Right,
        Uplo::Upper,
        Trans::NoTranspose,
        Diag::NonUnit,
        k,
        nb,
        one,
        &tm,
        ldtm,
        &mut ym,
        ldm,
    )?;
    put_block(yd, 0, ldy_u, ku, nbu, &ym);
    Ok(())
}
