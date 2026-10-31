//! Reduces a symmetric (Hermitian) matrix to real symmetric tridiagonal
//! form by an orthogonal (unitary) similarity transformation, unblocked.
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! `sytd2` reduces a real symmetric matrix `A` to symmetric tridiagonal form
//! `T` by an orthogonal similarity transformation: `Qᵀ * A * Q = T`. The
//! complex counterpart (`hetd2`) reduces a Hermitian matrix to *real*
//! symmetric tridiagonal form by a unitary similarity transformation.
//!
//! The real forms are named `ssytd2`/`dsytd2`, the complex ones `chetd2`/
//! `zhetd2`.
//!
//! # Arguments
//! - `uplo`: Whether the upper or lower triangle of `A` is stored.
//! - `n`: The order of `A`.
//! - `a`: `[in,out]` - the matrix. On exit the diagonal and first
//!   super-/sub-diagonal hold `T`; the elements above (`Upper`) or below
//!   (`Lower`) the off-diagonal, with `tau`, hold the reflectors of `Q`.
//! - `lda`: Leading dimension of `A`, `>= max(1, n)`.
//! - `d`: The diagonal of `T`, dimension `n` (out, real).
//! - `e`: The off-diagonal of `T`, dimension `n - 1` (out, real).
//! - `tau`: The scalar factors of the reflectors, dimension `n - 1` (out).
//!
//! # Errors
//! Validates `n` (2) and `lda` (4).
//!
//! # Note
//! `Q = H(n-1) . . . H(2) H(1)` for `Upper`, `Q = H(1) H(2) . . . H(n-1)`
//! for `Lower`, with `H(i) = I - tau * v * vᴴ`. The reference's real and
//! complex routines differ only in conjugations and in forcing the diagonal
//! real; both are identities for real data, so one generic kernel serves all
//! four precisions. The matrix-vector and rank-2 updates act on windows of
//! `A`, which [`crate::helpers::blocks`] runs through the crate's own BLAS.
//! This function is part of the LAPACK library.

use fortran_array::prelude::*;

use crate::blas::axpy::axpy_loop;
use crate::error::{LapackError, Result};
use crate::gebd2::{Larfg, larfg_strided};
use crate::helpers::blocks::{symv_blk, syr2_blk};
use crate::labrd::{get, put};
use crate::larfg::{clarfg, dlarfg, slarfg, zlarfg};
use crate::options::Uplo;

macro_rules! sytd2_wrapper {
    ($(#[$doc:meta])* $name:ident, $t:ty, $r:ty, $herm:expr, $larfg:ident) => {
        $(#[$doc])*
        ///
        /// # Errors
        ///
        /// See the module docs.
        pub fn $name(
            uplo: Uplo,
            n: i32,
            a: &mut FortranArray<$t>,
            lda: i32,
            d: &mut FortranArray<$r>,
            e: &mut FortranArray<$r>,
            tau: &mut FortranArray<$t>,
        ) -> Result<()> {
            sytd2(uplo, n, a, lda, d, e, tau, $herm, $larfg)
        }
    };
}

sytd2_wrapper!(
    /// Real Single Precision implementation of `sytd2`
    ssytd2,
    f32,
    f32,
    false,
    slarfg
);
sytd2_wrapper!(
    /// Real Double Precision implementation of `sytd2`
    dsytd2,
    f64,
    f64,
    false,
    dlarfg
);
sytd2_wrapper!(
    /// Complex Single Precision implementation of `hetd2`
    chetd2,
    num_core::complex::Complex<f32>,
    f32,
    true,
    clarfg
);
sytd2_wrapper!(
    /// Complex Double Precision implementation of `hetd2`
    zhetd2,
    num_core::complex::Complex<f64>,
    f64,
    true,
    zlarfg
);

/// `sum conj(x_k) * y_k` accumulated left to right, as the reference `DOT`.
pub(crate) fn dotc_loop<T: Scalar + Number>(x: &[T], y: &[T]) -> T {
    let mut s = T::zero();
    for (a, b) in x.iter().zip(y) {
        s += a.conjugate() * *b;
    }
    s
}

#[allow(
    clippy::too_many_arguments,
    clippy::if_not_else,
    clippy::cast_sign_loss,
    clippy::cast_possible_wrap,
    clippy::cast_possible_truncation
)]
fn sytd2<T: Scalar<Real = R> + Number, R: RealScalar>(
    uplo: Uplo,
    n: i32,
    a: &mut FortranArray<T>,
    lda: i32,
    d: &mut FortranArray<R>,
    e: &mut FortranArray<R>,
    tau: &mut FortranArray<T>,
    herm: bool,
    larfg: Larfg<T>,
) -> Result<()> {
    if n < 0 {
        return Err(LapackError::invalid_argument(2, "N must be non-negative"));
    }
    if lda < 1.max(n) {
        return Err(LapackError::invalid_argument(
            4,
            "LDA must be at least max(1, N)",
        ));
    }
    if n <= 0 {
        return Ok(());
    }
    let (zero, one) = (T::zero(), T::one());
    // `-ONE` of the reference: for complex data this is (-1, -0).
    let neg_one = one.scale_real(-R::one());
    let neg_half = T::from_real(R::from(0.5).expect("0.5 fits every Float")).scale_real(-R::one());
    let ldau = lda as usize;
    let idx = |i: i32, j: i32| (j as usize - 1) * ldau + (i as usize - 1);
    let ad = a.get_data_mut();
    let td = tau.get_data_mut();
    let re = |x: T| T::from_real(x.real_part());

    if uplo == Uplo::Upper {
        // Reduce the upper triangle of A.
        ad[idx(n, n)] = re(ad[idx(n, n)]);
        for i in (1..n).rev() {
            // Generate elementary reflector H(i) = I - tau * v * v**H to
            // annihilate A(1:i-1,i+1).
            let mut alpha = ad[idx(i, i + 1)];
            let mut taui = zero;
            larfg_strided(
                ad,
                idx(1, i + 1),
                (i - 1) as usize,
                1,
                i,
                &mut alpha,
                &mut taui,
                larfg,
            )?;
            e[i] = alpha.real_part();
            if taui != zero {
                // Apply H(i) from both sides to A(1:i,1:i).
                ad[idx(i, i + 1)] = one;

                // Compute x := tau * A * v, storing x in TAU(1:i).
                let x = get(ad, idx(1, i + 1), 1, i as usize);
                let mut y = vec![zero; i as usize];
                symv_blk(
                    herm,
                    uplo,
                    i as usize,
                    taui,
                    ad,
                    idx(1, 1),
                    ldau,
                    &x,
                    zero,
                    &mut y,
                )?;

                // Compute w := x - 1/2 tau * (x**H * v) * v.
                let alpha2 = neg_half * taui * dotc_loop(&y, &x);
                axpy_loop(alpha2, &x, &mut y);

                // Apply the transformation as a rank-2 update.
                syr2_blk(herm, uplo, i as usize, neg_one, &x, &y, ad, idx(1, 1), ldau)?;
                put(td, 0, 1, &y);
            } else {
                ad[idx(i, i)] = re(ad[idx(i, i)]);
            }
            ad[idx(i, i + 1)] = T::from_real(e[i]);
            d[i + 1] = ad[idx(i + 1, i + 1)].real_part();
            td[(i - 1) as usize] = taui;
        }
        d[1] = ad[idx(1, 1)].real_part();
    } else {
        // Reduce the lower triangle of A.
        ad[idx(1, 1)] = re(ad[idx(1, 1)]);
        for i in 1..n {
            // Generate elementary reflector H(i) = I - tau * v * v**H to
            // annihilate A(i+2:n,i).
            let mut alpha = ad[idx(i + 1, i)];
            let mut taui = zero;
            let first = (i + 2).min(n);
            larfg_strided(
                ad,
                idx(first, i),
                (n - i - 1) as usize,
                1,
                n - i,
                &mut alpha,
                &mut taui,
                larfg,
            )?;
            e[i] = alpha.real_part();
            if taui != zero {
                // Apply H(i) from both sides to A(i+1:n,i+1:n).
                ad[idx(i + 1, i)] = one;
                let len = (n - i) as usize;

                // Compute x := tau * A * v, storing x in TAU(i:n-1).
                let x = get(ad, idx(i + 1, i), 1, len);
                let mut y = vec![zero; len];
                symv_blk(
                    herm,
                    uplo,
                    len,
                    taui,
                    ad,
                    idx(i + 1, i + 1),
                    ldau,
                    &x,
                    zero,
                    &mut y,
                )?;

                // Compute w := x - 1/2 tau * (x**H * v) * v.
                let alpha2 = neg_half * taui * dotc_loop(&y, &x);
                axpy_loop(alpha2, &x, &mut y);

                // Apply the transformation as a rank-2 update.
                syr2_blk(
                    herm,
                    uplo,
                    len,
                    neg_one,
                    &x,
                    &y,
                    ad,
                    idx(i + 1, i + 1),
                    ldau,
                )?;
                put(td, (i - 1) as usize, 1, &y);
            } else {
                ad[idx(i + 1, i + 1)] = re(ad[idx(i + 1, i + 1)]);
            }
            ad[idx(i + 1, i)] = T::from_real(e[i]);
            d[i] = ad[idx(i, i)].real_part();
            td[(i - 1) as usize] = taui;
        }
        d[n] = ad[idx(n, n)].real_part();
    }
    Ok(())
}
