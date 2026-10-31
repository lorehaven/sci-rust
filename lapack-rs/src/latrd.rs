//! Reduces `nb` rows and columns of a symmetric (Hermitian) matrix to
//! tridiagonal form, returning the matrix `W` needed to update the rest.
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! `latrd` reduces `nb` rows and columns of a real symmetric (complex
//! Hermitian) matrix `A` to symmetric (real) tridiagonal form by an
//! orthogonal (unitary) similarity transformation `Qᴴ * A * Q`, and returns
//! the matrices `V` and `W` which are needed to apply the transformation to
//! the unreduced part of `A`. It is the panel kernel of [`crate::sytrd`].
//!
//! If `uplo` is `Upper`, the *last* `nb` columns are reduced and the leading
//! `n - nb` block is left for the caller to update; if `Lower`, the *first*
//! `nb` columns are reduced.
//!
//! # Arguments
//! - `uplo`: Whether the upper or lower triangle of `A` is stored.
//! - `n`: The order of `A`.
//! - `nb`: The number of rows and columns to reduce.
//! - `a`: `[in,out]` - the matrix. On exit the reduced part holds the
//!   tridiagonal elements (returned in `e`) and the reflectors, as in
//!   [`crate::sytd2`].
//! - `lda`: Leading dimension of `A`, `>= max(1, n)`.
//! - `e`: The off-diagonal elements of the reduced part, dimension `n - 1`
//!   (out, real).
//! - `tau`: The reflectors' scalar factors, dimension `n - 1` (out).
//! - `w`: The `n` by `nb` matrix `W` (out).
//! - `ldw`: Leading dimension of `W`, `>= max(1, n)`.
//!
//! # Errors
//! Returns [`LapackError`] if `lda` or `ldw` is too small (the reference does
//! not validate; this keeps the index arithmetic in bounds).
//!
//! # Note
//! The reference's real and complex versions differ only in conjugations and
//! in forcing diagonal elements real, which are identities for real data; one
//! kernel serves all four precisions. The Level 2 calls use the same
//! window-and-copy strategy as [`crate::labrd`]. This function is part of the
//! LAPACK library.

use fortran_array::prelude::*;

use crate::blas::axpy::axpy_loop;
use crate::error::{LapackError, Result};
use crate::gebd2::{Larfg, larfg_strided};
use crate::helpers::blocks::symv_blk;
use crate::labrd::{conj, gemv, get, put, scal};
use crate::larfg::{clarfg, dlarfg, slarfg, zlarfg};
use crate::options::Uplo;
use crate::sytd2::dotc_loop;

macro_rules! latrd_wrapper {
    ($(#[$doc:meta])* $name:ident, $t:ty, $r:ty, $herm:expr, $larfg:ident) => {
        $(#[$doc])*
        ///
        /// # Errors
        ///
        /// See the module docs.
        pub fn $name(
            uplo: Uplo,
            n: i32,
            nb: i32,
            a: &mut FortranArray<$t>,
            lda: i32,
            e: &mut FortranArray<$r>,
            tau: &mut FortranArray<$t>,
            w: &mut FortranArray<$t>,
            ldw: i32,
        ) -> Result<()> {
            if lda < 1.max(n) {
                return Err(LapackError::invalid_argument(5, "LDA must be at least max(1, N)"));
            }
            if ldw < 1.max(n) {
                return Err(LapackError::invalid_argument(9, "LDW must be at least max(1, N)"));
            }
            latrd(
                uplo, n, nb, a.get_data_mut(), 0, lda, e.get_data_mut(), 0, tau.get_data_mut(), 0,
                w.get_data_mut(), 0, ldw, $herm, $larfg,
            )
        }
    };
}

latrd_wrapper!(
    /// Real Single Precision implementation of `latrd`
    slatrd,
    f32,
    f32,
    false,
    slarfg
);
latrd_wrapper!(
    /// Real Double Precision implementation of `latrd`
    dlatrd,
    f64,
    f64,
    false,
    dlarfg
);
latrd_wrapper!(
    /// Complex Single Precision implementation of `latrd`
    clatrd,
    num_core::complex::Complex<f32>,
    f32,
    true,
    clarfg
);
latrd_wrapper!(
    /// Complex Double Precision implementation of `latrd`
    zlatrd,
    num_core::complex::Complex<f64>,
    f64,
    true,
    zlarfg
);

/// The panel kernel, on raw buffers whose `(1,1)` elements sit at the given
/// 0-based offsets (`sytrd` calls the reference's `DLATRD( ..., A( I, I ),
/// LDA, E( I ), TAU( I ), WORK, LDWORK )`).
#[allow(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::many_single_char_names,
    clippy::cast_sign_loss,
    clippy::cast_possible_wrap,
    clippy::cast_possible_truncation
)]
pub(crate) fn latrd<T: Scalar<Real = R> + Number, R: RealScalar>(
    uplo: Uplo,
    n: i32,
    nb: i32,
    a: &mut [T],
    a0: usize,
    lda: i32,
    e: &mut [R],
    e0: usize,
    tau: &mut [T],
    t0: usize,
    w: &mut [T],
    w0: usize,
    ldw: i32,
    herm: bool,
    larfg: Larfg<T>,
) -> Result<()> {
    if n <= 0 {
        return Ok(());
    }
    let (n, nb) = (n as usize, nb as usize);
    let (lda, ldw) = (lda as usize, ldw as usize);
    let (zero, one) = (T::zero(), T::one());
    let neg_one = one.scale_real(-R::one());
    let neg_half = T::from_real(R::from(0.5).expect("0.5 fits every Float")).scale_real(-R::one());
    let ao = |i: usize, j: usize| a0 + (j - 1) * lda + (i - 1);
    let wo = |i: usize, j: usize| w0 + (j - 1) * ldw + (i - 1);
    let to = |i: usize| t0 + i - 1;
    let re = |x: T| T::from_real(x.real_part());

    // `gemv!(trans, m, n, alpha, MAT, moff, mld, XB, xoff, xinc, beta, YB, yoff, yinc)`
    macro_rules! gemv {
        ($tr:expr, $mm:expr, $nn:expr, $alpha:expr, $mat:ident, $moff:expr, $mld:expr,
         $xb:ident, $xoff:expr, $xinc:expr, $beta:expr, $yb:ident, $yoff:expr, $yinc:expr) => {{
            let (mm, nn) = ($mm, $nn);
            if mm > 0 && nn > 0 {
                let (lx, ly) = if $tr { (mm, nn) } else { (nn, mm) };
                let xv = get(&*$xb, $xoff, $xinc, lx);
                let mut yv = get(&*$yb, $yoff, $yinc, ly);
                gemv(
                    $tr, mm, nn, $alpha, &*$mat, $moff, $mld, &xv, $beta, &mut yv,
                );
                put($yb, $yoff, $yinc, &yv);
            }
        }};
    }

    if uplo == Uplo::Upper {
        // Reduce last NB columns of upper triangle.
        for i in ((n - nb + 1)..=n).rev() {
            let iw = i + nb - n;
            if i < n {
                // Update A(1:i,i).
                a[ao(i, i)] = re(a[ao(i, i)]);
                conj(w, wo(i, iw + 1), ldw, n - i);
                gemv!(
                    false,
                    i,
                    n - i,
                    neg_one,
                    a,
                    ao(1, i + 1),
                    lda,
                    w,
                    wo(i, iw + 1),
                    ldw,
                    one,
                    a,
                    ao(1, i),
                    1
                );
                conj(w, wo(i, iw + 1), ldw, n - i);
                conj(a, ao(i, i + 1), lda, n - i);
                gemv!(
                    false,
                    i,
                    n - i,
                    neg_one,
                    w,
                    wo(1, iw + 1),
                    ldw,
                    a,
                    ao(i, i + 1),
                    lda,
                    one,
                    a,
                    ao(1, i),
                    1
                );
                conj(a, ao(i, i + 1), lda, n - i);
                a[ao(i, i)] = re(a[ao(i, i)]);
            }
            if i > 1 {
                // Generate elementary reflector H(i) to annihilate A(1:i-2,i).
                let mut alpha = a[ao(i - 1, i)];
                let mut taui = zero;
                larfg_strided(
                    a,
                    ao(1, i),
                    i - 2,
                    1,
                    (i - 1) as i32,
                    &mut alpha,
                    &mut taui,
                    larfg,
                )?;
                tau[to(i - 1)] = taui;
                e[e0 + i - 2] = alpha.real_part();
                a[ao(i - 1, i)] = one;

                // Compute W(1:i-1,i).
                let mut y = vec![zero; i - 1];
                let x = get(a, ao(1, i), 1, i - 1);
                symv_blk(herm, uplo, i - 1, one, a, ao(1, 1), lda, &x, zero, &mut y)?;
                put(w, wo(1, iw), 1, &y);
                if i < n {
                    gemv!(
                        true,
                        i - 1,
                        n - i,
                        one,
                        w,
                        wo(1, iw + 1),
                        ldw,
                        a,
                        ao(1, i),
                        1,
                        zero,
                        w,
                        wo(i + 1, iw),
                        1
                    );
                    gemv!(
                        false,
                        i - 1,
                        n - i,
                        neg_one,
                        a,
                        ao(1, i + 1),
                        lda,
                        w,
                        wo(i + 1, iw),
                        1,
                        one,
                        w,
                        wo(1, iw),
                        1
                    );
                    gemv!(
                        true,
                        i - 1,
                        n - i,
                        one,
                        a,
                        ao(1, i + 1),
                        lda,
                        a,
                        ao(1, i),
                        1,
                        zero,
                        w,
                        wo(i + 1, iw),
                        1
                    );
                    gemv!(
                        false,
                        i - 1,
                        n - i,
                        neg_one,
                        w,
                        wo(1, iw + 1),
                        ldw,
                        w,
                        wo(i + 1, iw),
                        1,
                        one,
                        w,
                        wo(1, iw),
                        1
                    );
                }
                scal(w, wo(1, iw), i - 1, taui);
                let wv = get(w, wo(1, iw), 1, i - 1);
                let av = get(a, ao(1, i), 1, i - 1);
                let alpha2 = neg_half * taui * dotc_loop(&wv, &av);
                let mut wv = wv;
                axpy_loop(alpha2, &av, &mut wv);
                put(w, wo(1, iw), 1, &wv);
            }
        }
    } else {
        // Reduce first NB columns of lower triangle.
        for i in 1..=nb {
            // Update A(i:n,i).
            a[ao(i, i)] = re(a[ao(i, i)]);
            conj(w, wo(i, 1), ldw, i - 1);
            gemv!(
                false,
                n - i + 1,
                i - 1,
                neg_one,
                a,
                ao(i, 1),
                lda,
                w,
                wo(i, 1),
                ldw,
                one,
                a,
                ao(i, i),
                1
            );
            conj(w, wo(i, 1), ldw, i - 1);
            conj(a, ao(i, 1), lda, i - 1);
            gemv!(
                false,
                n - i + 1,
                i - 1,
                neg_one,
                w,
                wo(i, 1),
                ldw,
                a,
                ao(i, 1),
                lda,
                one,
                a,
                ao(i, i),
                1
            );
            conj(a, ao(i, 1), lda, i - 1);
            a[ao(i, i)] = re(a[ao(i, i)]);
            if i < n {
                // Generate elementary reflector H(i) to annihilate A(i+2:n,i).
                let mut alpha = a[ao(i + 1, i)];
                let mut taui = zero;
                larfg_strided(
                    a,
                    ao((i + 2).min(n), i),
                    n - i - 1,
                    1,
                    (n - i) as i32,
                    &mut alpha,
                    &mut taui,
                    larfg,
                )?;
                tau[to(i)] = taui;
                e[e0 + i - 1] = alpha.real_part();
                a[ao(i + 1, i)] = one;

                // Compute W(i+1:n,i).
                let mut y = vec![zero; n - i];
                let x = get(a, ao(i + 1, i), 1, n - i);
                symv_blk(
                    herm,
                    uplo,
                    n - i,
                    one,
                    a,
                    ao(i + 1, i + 1),
                    lda,
                    &x,
                    zero,
                    &mut y,
                )?;
                put(w, wo(i + 1, i), 1, &y);
                gemv!(
                    true,
                    n - i,
                    i - 1,
                    one,
                    w,
                    wo(i + 1, 1),
                    ldw,
                    a,
                    ao(i + 1, i),
                    1,
                    zero,
                    w,
                    wo(1, i),
                    1
                );
                gemv!(
                    false,
                    n - i,
                    i - 1,
                    neg_one,
                    a,
                    ao(i + 1, 1),
                    lda,
                    w,
                    wo(1, i),
                    1,
                    one,
                    w,
                    wo(i + 1, i),
                    1
                );
                gemv!(
                    true,
                    n - i,
                    i - 1,
                    one,
                    a,
                    ao(i + 1, 1),
                    lda,
                    a,
                    ao(i + 1, i),
                    1,
                    zero,
                    w,
                    wo(1, i),
                    1
                );
                gemv!(
                    false,
                    n - i,
                    i - 1,
                    neg_one,
                    w,
                    wo(i + 1, 1),
                    ldw,
                    w,
                    wo(1, i),
                    1,
                    one,
                    w,
                    wo(i + 1, i),
                    1
                );
                scal(w, wo(i + 1, i), n - i, taui);
                let wv = get(w, wo(i + 1, i), 1, n - i);
                let av = get(a, ao(i + 1, i), 1, n - i);
                let alpha2 = neg_half * taui * dotc_loop(&wv, &av);
                let mut wv = wv;
                axpy_loop(alpha2, &av, &mut wv);
                put(w, wo(i + 1, i), 1, &wv);
            }
        }
    }
    Ok(())
}
