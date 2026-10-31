//! Reduces a general matrix to upper Hessenberg form.
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! `gehrd` reduces a general `n` by `n` matrix `A` to upper Hessenberg form
//! `H` by an orthogonal (unitary) similarity transformation
//! `Qᴴ * A * Q = H`, using a blocked algorithm ([`crate::lahr2`] and
//! [`crate::larfb`]) for the leading part and [`crate::gehd2`] for the rest.
//!
//! # Arguments
//! - `n`: The order of `A`.
//! - `ilo`, `ihi`: `A` is assumed already upper triangular in rows and
//!   columns `1:ilo-1` and `ihi+1:n` (see [`crate::gebal`]); otherwise
//!   `ilo = 1`, `ihi = n`.
//! - `a`: `[in,out]` - the `n` by `n` matrix. On exit the upper triangle and
//!   the first subdiagonal hold `H`; the elements below the first
//!   subdiagonal, with `tau`, hold the reflectors of `Q`.
//! - `lda`: Leading dimension of `A`, `>= max(1, n)`.
//! - `tau`: The scalar factors of the reflectors, dimension `n - 1`.
//! - `work`: Workspace; its *length* plays the reference's `LWORK` (at least
//!   `max(1, n)`; [`dgehrd_work_size`] and friends give the optimum, which
//!   enables the blocked code), and `work(1)` returns the optimum.
//!
//! # Errors
//! Validates `n` (1), `ilo` (2), `ihi` (3), `lda` (5) and the length of
//! `work` (7).
//!
//! # Note
//! One generic kernel serves all four precisions; the complex reference
//! differs only by using the conjugate transpose where the real one uses the
//! transpose.

use fortran_array::prelude::*;

use crate::blas::axpy::{caxpy, daxpy, saxpy, zaxpy};
use crate::blas::gemm::{cgemm, dgemm, sgemm, zgemm};
use crate::blas::trmm::{ctrmm, dtrmm, strmm, ztrmm};
use crate::error::{LapackError, Result};
use crate::gehd2::{cgehd2, check_ilo_ihi, dgehd2, sgehd2, zgehd2};
use crate::helpers::blocks::{blk, put_block, vget, vput};
use crate::ilaenv::ilaenv;
use crate::lahr2::{Axpy, Gemm, Trmm, clahr2, dlahr2, slahr2, zlahr2};
use crate::larfb::{clarfb, dlarfb, slarfb, zlarfb};
use crate::options::{Diag, Direct, Side, Storev, Trans, Uplo};

const NBMAX: i32 = 64;
const LDT: i32 = NBMAX + 1;
const TSIZE: i32 = LDT * NBMAX;

type Lahr2<T> = fn(
    i32,
    i32,
    i32,
    &mut FortranArray<T>,
    i32,
    &mut FortranArray<T>,
    &mut FortranArray<T>,
    i32,
    &mut FortranArray<T>,
    i32,
) -> Result<()>;
type Gehd2<T> = fn(
    i32,
    i32,
    i32,
    &mut FortranArray<T>,
    i32,
    &mut FortranArray<T>,
    &mut FortranArray<T>,
) -> Result<()>;
type Larfb<T> = fn(
    Side,
    Trans,
    Direct,
    Storev,
    i32,
    i32,
    i32,
    &FortranArray<T>,
    i32,
    &FortranArray<T>,
    i32,
    &mut FortranArray<T>,
    i32,
    &mut FortranArray<T>,
    i32,
) -> Result<()>;

#[derive(Clone, Copy)]
struct Kit<T: Number> {
    name: &'static str,
    trans: Trans,
    gemm: Gemm<T>,
    trmm: Trmm<T>,
    axpy: Axpy<T>,
    lahr2: Lahr2<T>,
    gehd2: Gehd2<T>,
    larfb: Larfb<T>,
}

macro_rules! gehrd_api {
    ($(#[$doc:meta])* $name:ident, $size:ident, $t:ty, $nm:literal, $ct:expr, $gemm:ident,
     $trmm:ident, $axpy:ident, $lahr2:ident, $gehd2:ident, $larfb:ident) => {
        $(#[$doc])*
        ///
        /// # Errors
        ///
        /// See the module docs.
        pub fn $name(
            n: i32,
            ilo: i32,
            ihi: i32,
            a: &mut FortranArray<$t>,
            lda: i32,
            tau: &mut FortranArray<$t>,
            work: &mut FortranArray<$t>,
        ) -> Result<()> {
            let kit = Kit {
                name: $nm,
                trans: $ct,
                gemm: $gemm,
                trmm: $trmm,
                axpy: $axpy,
                lahr2: $lahr2,
                gehd2: $gehd2,
                larfb: $larfb,
            };
            gehrd(n, ilo, ihi, a, lda, tau, work, &kit)
        }

        /// The workspace length (`LWORK`) this routine performs best with:
        /// the reference's optimal `WORK( 1 )`.
        #[must_use]
        pub fn $size(n: i32, ilo: i32, ihi: i32) -> i32 {
            lwkopt($nm, n, ilo, ihi)
        }
    };
}

gehrd_api!(
    /// Real Single Precision implementation of `gehrd`
    sgehrd,
    sgehrd_work_size,
    f32,
    "SGEHRD",
    Trans::Transpose,
    sgemm,
    strmm,
    saxpy,
    slahr2,
    sgehd2,
    slarfb
);
gehrd_api!(
    /// Real Double Precision implementation of `gehrd`
    dgehrd,
    dgehrd_work_size,
    f64,
    "DGEHRD",
    Trans::Transpose,
    dgemm,
    dtrmm,
    daxpy,
    dlahr2,
    dgehd2,
    dlarfb
);
gehrd_api!(
    /// Complex Single Precision implementation of `gehrd`
    cgehrd,
    cgehrd_work_size,
    num_core::complex::Complex<f32>,
    "CGEHRD",
    Trans::ConjugateTranspose,
    cgemm,
    ctrmm,
    caxpy,
    clahr2,
    cgehd2,
    clarfb
);
gehrd_api!(
    /// Complex Double Precision implementation of `gehrd`
    zgehrd,
    zgehrd_work_size,
    num_core::complex::Complex<f64>,
    "ZGEHRD",
    Trans::ConjugateTranspose,
    zgemm,
    ztrmm,
    zaxpy,
    zlahr2,
    zgehd2,
    zlarfb
);

fn lwkopt(name: &str, n: i32, ilo: i32, ihi: i32) -> i32 {
    let nh = ihi - ilo + 1;
    if nh <= 1 {
        1
    } else {
        let nb = NBMAX.min(ilaenv(1, name, " ", n, ilo, ihi, -1));
        n * nb + TSIZE
    }
}

#[allow(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::many_single_char_names,
    clippy::cast_sign_loss,
    clippy::cast_possible_wrap,
    clippy::cast_possible_truncation
)]
fn gehrd<T: Scalar<Real = R> + Number + std::ops::Neg<Output = T>, R: RealScalar>(
    n: i32,
    ilo: i32,
    ihi: i32,
    a: &mut FortranArray<T>,
    lda: i32,
    tau: &mut FortranArray<T>,
    work: &mut FortranArray<T>,
    kit: &Kit<T>,
) -> Result<()> {
    check_ilo_ihi(n, ilo, ihi)?;
    if lda < 1.max(n) {
        return Err(LapackError::invalid_argument(
            5,
            "LDA must be at least max(1, N)",
        ));
    }
    let lwork = i32::try_from(work.get_data().len()).unwrap_or(i32::MAX);
    if lwork < 1.max(n) {
        return Err(LapackError::invalid_argument(
            7,
            "WORK must have at least max(1, N) elements",
        ));
    }
    let (zero, one) = (T::zero(), T::one());
    let nh = ihi - ilo + 1;
    let lwkopt = lwkopt(kit.name, n, ilo, ihi);
    let as_t = |x: i32| T::from_real(R::from(f64::from(x)).expect("an i32 fits every Float"));
    work.get_data_mut()[0] = as_t(lwkopt);

    {
        let td = tau.get_data_mut();
        for i in 1..ilo {
            td[(i - 1) as usize] = zero;
        }
        for i in 1.max(ihi)..n {
            td[(i - 1) as usize] = zero;
        }
    }
    if nh <= 1 {
        work.get_data_mut()[0] = as_t(1);
        return Ok(());
    }

    let mut nb = NBMAX.min(ilaenv(1, kit.name, " ", n, ilo, ihi, -1));
    let mut nbmin = 2;
    let mut nx = 0;
    if nb > 1 && nb < nh {
        nx = nb.max(ilaenv(3, kit.name, " ", n, ilo, ihi, -1));
        if nx < nh && lwork < lwkopt {
            nbmin = 2.max(ilaenv(2, kit.name, " ", n, ilo, ihi, -1));
            nb = if lwork >= n * nbmin + TSIZE {
                (lwork - TSIZE) / n
            } else {
                1
            };
        }
    }
    let ldwork = n;
    let mut i = ilo;
    if nb >= nbmin && nb < nh {
        let iwt = 1 + n * nb;
        let (lda_u, ldwork_u, ldt_u) = (lda as usize, ldwork as usize, LDT as usize);
        let ia = |r: i32, c: i32| (r - 1) as usize + (c - 1) as usize * lda_u;
        let ct = kit.trans;
        i = ilo;
        while i <= ihi - 1 - nx {
            let ib = nb.min(ihi - i);
            let (ibu, ihiu) = (ib as usize, ihi as usize);
            let ad = a.get_data_mut();
            let wd = work.get_data_mut();
            let td = tau.get_data_mut();

            // Reduce columns i:i+ib-1 to Hessenberg form, returning V, T, Y.
            {
                let cols = (ihi - i + 1) as usize;
                let (mut am, ldam) = blk(ad, ia(1, i), lda_u, ihiu, cols);
                let mut tw = vget(td, (i - 1) as usize, 1, ibu);
                let (mut tm, _) = blk(wd, (iwt - 1) as usize, ldt_u, ldt_u, ibu);
                let (mut ym, _) = blk(wd, 0, ldwork_u, ldwork_u, ibu);
                (kit.lahr2)(
                    ihi, i, ib, &mut am, ldam, &mut tw, &mut tm, LDT, &mut ym, ldwork,
                )?;
                put_block(ad, ia(1, i), lda_u, ihiu, cols, &am);
                vput(td, (i - 1) as usize, 1, ibu, &tw);
                put_block(wd, (iwt - 1) as usize, ldt_u, ldt_u, ibu, &tm);
                put_block(wd, 0, ldwork_u, ldwork_u, ibu, &ym);
            }

            // Apply the block reflector from the right to A(1:ihi, i+ib:ihi).
            let ei = ad[ia(i + ib, i + ib - 1)];
            ad[ia(i + ib, i + ib - 1)] = one;
            {
                let ncol = (ihi - i - ib + 1) as usize;
                let (ym, ldym) = blk(wd, 0, ldwork_u, ihiu, ibu);
                let (bm, ldbm) = blk(ad, ia(i + ib, i), lda_u, ncol, ibu);
                let (mut cm, ldcm) = blk(ad, ia(1, i + ib), lda_u, ihiu, ncol);
                (kit.gemm)(
                    Trans::NoTranspose,
                    ct,
                    ihi,
                    ihi - i - ib + 1,
                    ib,
                    -one,
                    &ym,
                    ldym,
                    &bm,
                    ldbm,
                    one,
                    &mut cm,
                    ldcm,
                )?;
                if ncol > 0 {
                    put_block(ad, ia(1, i + ib), lda_u, ihiu, ncol, &cm);
                }
            }
            ad[ia(i + ib, i + ib - 1)] = ei;

            // Apply the block reflector from the right to A(1:i, i+1:i+ib-1).
            {
                let (iu, ibm1) = (i as usize, (ib - 1) as usize);
                let (vm, ldvm) = blk(ad, ia(i + 1, i), lda_u, ibm1, ibm1);
                let (mut ym, ldym) = blk(wd, 0, ldwork_u, iu, ibm1);
                (kit.trmm)(
                    Side::Right,
                    Uplo::Lower,
                    ct,
                    Diag::Unit,
                    i,
                    ib - 1,
                    one,
                    &vm,
                    ldvm,
                    &mut ym,
                    ldym,
                )?;
                if ibm1 > 0 {
                    put_block(wd, 0, ldwork_u, iu, ibm1, &ym);
                }
            }
            for j in 0..=(ib - 2) {
                let x = vget(wd, (ldwork * j) as usize, 1, i as usize);
                let mut y = vget(ad, ia(1, i + j + 1), 1, i as usize);
                (kit.axpy)(i, -one, &x, 1, &mut y, 1);
                vput(ad, ia(1, i + j + 1), 1, i as usize, &y);
            }

            // Apply the block reflector from the left to A(i+1:ihi, i+ib:n).
            {
                let ncol = (n - i - ib + 1) as usize;
                let nrow = (ihi - i) as usize;
                let (vm, ldvm) = blk(ad, ia(i + 1, i), lda_u, nrow, ibu);
                let (tm, ldtm) = blk(wd, (iwt - 1) as usize, ldt_u, ibu, ibu);
                let (mut cm, ldcm) = blk(ad, ia(i + 1, i + ib), lda_u, nrow, ncol);
                let (mut wm, ldwm) = blk(wd, 0, ldwork_u, ldwork_u, ibu);
                (kit.larfb)(
                    Side::Left,
                    ct,
                    Direct::Forward,
                    Storev::Columnwise,
                    ihi - i,
                    n - i - ib + 1,
                    ib,
                    &vm,
                    ldvm,
                    &tm,
                    ldtm,
                    &mut cm,
                    ldcm,
                    &mut wm,
                    ldwm,
                )?;
                if ncol > 0 {
                    put_block(ad, ia(i + 1, i + ib), lda_u, nrow, ncol, &cm);
                }
                put_block(wd, 0, ldwork_u, ldwork_u, ibu, &wm);
            }
            i += nb;
        }
    }

    // Use unblocked code to reduce the rest of the matrix.
    (kit.gehd2)(n, i, ihi, a, lda, tau, work)?;
    work.get_data_mut()[0] = as_t(lwkopt);
    Ok(())
}
