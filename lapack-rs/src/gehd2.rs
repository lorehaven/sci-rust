//! Reduces a general matrix to upper Hessenberg form, unblocked.
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! `gehd2` reduces a general `n` by `n` matrix `A` to upper Hessenberg form
//! `H` by an orthogonal (unitary) similarity transformation:
//! `Qᴴ * A * Q = H`.
//!
//! # Arguments
//! - `n`: The order of `A`.
//! - `ilo`, `ihi`: It is assumed that `A` is already upper triangular in rows
//!   and columns `1:ilo-1` and `ihi+1:n` (as returned by [`crate::gebal`]);
//!   otherwise `ilo = 1`, `ihi = n`.
//! - `a`: `[in,out]` - the `n` by `n` matrix. On exit the upper triangle and
//!   the first sub-diagonal hold `H`; the elements below the first
//!   sub-diagonal, with `tau`, hold the reflectors of `Q`.
//! - `lda`: Leading dimension of `A`, `>= max(1, n)`.
//! - `tau`: The scalar factors of the reflectors, dimension `n - 1`.
//! - `work`: Scratch, dimension `n`.
//!
//! # Errors
//! Validates `n` (1), `ilo` (2), `ihi` (3) and `lda` (5).
//!
//! # Note
//! `Q = H(ilo) H(ilo+1) ... H(ihi-1)`, `H(i) = I - tau * v * vᴴ`. The complex
//! reference applies `H(i)ᴴ` from the left with `conj(tau)`; since
//! `Scalar::conjugate` is the identity for real types, one generic kernel
//! serves all four precisions.

use fortran_array::prelude::*;

use crate::error::{LapackError, Result};
use crate::gebd2::{Larf1f, Larfg, larfg_strided};
use crate::larf1f::{clarf1f, dlarf1f, larf1f_s, slarf1f, zlarf1f};
use crate::larfg::{clarfg, dlarfg, slarfg, zlarfg};
use crate::larft_lvl2::gather_strided;
use crate::options::{Side, Trans};

macro_rules! gehd2_wrapper {
    ($(#[$doc:meta])* $name:ident, $t:ty, $larfg:ident, $larf1f:ident) => {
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
            gehd2(n, ilo, ihi, a, lda, tau, work, $larfg, $larf1f)
        }
    };
}

gehd2_wrapper!(
    /// Real Single Precision implementation of `gehd2`
    sgehd2,
    f32,
    slarfg,
    slarf1f
);
gehd2_wrapper!(
    /// Real Double Precision implementation of `gehd2`
    dgehd2,
    f64,
    dlarfg,
    dlarf1f
);
gehd2_wrapper!(
    /// Complex Single Precision implementation of `gehd2`
    cgehd2,
    num_core::complex::Complex<f32>,
    clarfg,
    clarf1f
);
gehd2_wrapper!(
    /// Complex Double Precision implementation of `gehd2`
    zgehd2,
    num_core::complex::Complex<f64>,
    zlarfg,
    zlarf1f
);

/// Validates `n`, `ilo`, `ihi` (positions 1, 2, 3) like the reference.
pub(crate) fn check_ilo_ihi(n: i32, ilo: i32, ihi: i32) -> Result<()> {
    if n < 0 {
        return Err(LapackError::invalid_argument(1, "N must be non-negative"));
    }
    if ilo < 1 || ilo > 1.max(n) {
        return Err(LapackError::invalid_argument(
            2,
            "ILO must be in 1..=max(1, N)",
        ));
    }
    if ihi < ilo.min(n) || ihi > n {
        return Err(LapackError::invalid_argument(
            3,
            "IHI must be in min(ILO, N)..=N",
        ));
    }
    Ok(())
}

#[allow(
    clippy::too_many_arguments,
    clippy::cast_sign_loss,
    clippy::cast_possible_wrap,
    clippy::cast_possible_truncation
)]
pub(crate) fn gehd2<T: Scalar<Real = R> + Number, R: RealScalar>(
    n: i32,
    ilo: i32,
    ihi: i32,
    a: &mut FortranArray<T>,
    lda: i32,
    tau: &mut FortranArray<T>,
    work: &mut FortranArray<T>,
    larfg: Larfg<T>,
    _larf1f: Larf1f<T>,
) -> Result<()> {
    check_ilo_ihi(n, ilo, ihi)?;
    if lda < 1.max(n) {
        return Err(LapackError::invalid_argument(
            5,
            "LDA must be at least max(1, N)",
        ));
    }
    let ld = lda as usize;
    let idx = |r: i32, c: i32| (r - 1) as usize + (c - 1) as usize * ld;
    let a_data = a.get_data_mut();
    let tau_data = tau.get_data_mut();

    for i in ilo..ihi {
        // Compute the reflector H(i) to annihilate A(i+2:ihi, i).
        let mut alpha = a_data[idx(i + 1, i)];
        let mut t = T::zero();
        larfg_strided(
            a_data,
            idx((i + 2).min(n), i),
            (ihi - i - 1) as usize,
            1,
            ihi - i,
            &mut alpha,
            &mut t,
            larfg,
        )?;
        a_data[idx(i + 1, i)] = alpha;
        tau_data[(i - 1) as usize] = t;

        let v = gather_strided(a_data, idx(i + 1, i), (ihi - i) as usize, 1);
        let trans = if size_of::<T>() == size_of::<R>() {
            Trans::Transpose
        } else {
            Trans::ConjugateTranspose
        };
        // Apply H(i) to A(1:ihi, i+1:ihi) from the right.
        larf1f_s(
            Side::Right,
            ihi,
            ihi - i,
            v.get_data(),
            0,
            1,
            t,
            a_data,
            idx(1, i + 1),
            lda,
            work.get_data_mut(),
            trans,
        )?;
        // Apply H(i)ᴴ to A(i+1:ihi, i+1:n) from the left.
        larf1f_s(
            Side::Left,
            ihi - i,
            n - i,
            v.get_data(),
            0,
            1,
            t.conjugate(),
            a_data,
            idx(i + 1, i + 1),
            lda,
            work.get_data_mut(),
            trans,
        )?;
    }
    Ok(())
}
