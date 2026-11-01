//! Unblocked RQ factorization of a general matrix (`sgerq2`, `dgerq2`,
//! `cgerq2`, `zgerq2`).
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! `gerq2` computes `A = R·Q` of an `m`-by-`n` matrix with `Q` a product of
//! elementary reflectors `H(1)ᴴ H(2)ᴴ … H(k)ᴴ`, `k = min(m, n)`.
//!
//! # Arguments
//! - `m`, `n`, `a`, `lda`: The matrix; on exit the upper trapezoid holds `R`
//!   and the rest, with `tau`, the reflectors.
//! - `tau`: `[out]` the reflector scalar factors.
//! - `work`: Scratch of length `m`.
//!
//! # Errors
//! Validates `m` (1), `n` (2) and `lda` (4).

#![allow(
    clippy::assign_op_pattern,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::float_cmp,
    clippy::if_not_else,
    clippy::manual_memcpy,
    clippy::needless_range_loop,
    clippy::ptr_arg,
    clippy::suboptimal_flops,
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::type_complexity,
    clippy::unnecessary_cast,
    clippy::similar_names,
    clippy::many_single_char_names
)]

use fortran_array::prelude::*;
use num_core::complex::Complex;

use crate::error::{LapackError, Result};
use crate::geql2::Larfg;
use crate::helpers::blocks::{vget, vput};
use crate::larf1l::larf1l_s;
use crate::larfg::{clarfg, dlarfg, slarfg, zlarfg};
use crate::options::{Side, Trans};

macro_rules! gerq2_wrapper {
    ($(#[$doc:meta])* $name:ident, $t:ty, $larfg:ident) => {
        $(#[$doc])*
        ///
        /// # Errors
        ///
        /// See the module docs.
        pub fn $name(
            m: i32, n: i32, a: &mut FortranArray<$t>, lda: i32, tau: &mut FortranArray<$t>,
            work: &mut FortranArray<$t>,
        ) -> Result<()> {
            if m < 0 {
                return Err(LapackError::invalid_argument(1, "M must be non-negative"));
            } else if n < 0 {
                return Err(LapackError::invalid_argument(2, "N must be non-negative"));
            } else if lda < 1.max(m) {
                return Err(LapackError::invalid_argument(4, "LDA must be at least max(1, M)"));
            }
            gerq2(m, n, a.get_data_mut(), lda, tau.get_data_mut(), work, $larfg)
        }
    };
}

gerq2_wrapper!(
    /// Real Single Precision implementation of gerq2
    sgerq2,
    f32,
    slarfg
);
gerq2_wrapper!(
    /// Real Double Precision implementation of gerq2
    dgerq2,
    f64,
    dlarfg
);
gerq2_wrapper!(
    /// Complex Single Precision implementation of gerq2
    cgerq2,
    Complex<f32>,
    clarfg
);
gerq2_wrapper!(
    /// Complex Double Precision implementation of gerq2
    zgerq2,
    Complex<f64>,
    zlarfg
);

/// The kernel on raw slices (so the blocked driver can call it on a window).
pub(crate) fn gerq2<T: Scalar + Number>(
    m: i32,
    n: i32,
    a: &mut [T],
    lda: i32,
    tau: &mut [T],
    work: &mut FortranArray<T>,
    larfg: Larfg<T>,
) -> Result<()> {
    let (mu, nu, ld) = (m as usize, n as usize, lda as usize);
    let k = mu.min(nu);
    for i in (1..=k).rev() {
        let (row, col) = (mu - k + i, nu - k + i);
        let ro = row - 1; // offset of A(row, 1)
        for t in 0..col {
            a[ro + t * ld] = a[ro + t * ld].conjugate();
        }
        let mut alpha = a[ro + (col - 1) * ld];
        let mut x = vget(a, ro, ld, col - 1);
        let mut taui = T::zero();
        larfg(col as i32, &mut alpha, &mut x, 1, &mut taui);
        vput(a, ro, ld, col - 1, &x);
        a[ro + (col - 1) * ld] = alpha;
        tau[i - 1] = taui;
        if row > 1 {
            let v = vget(a, ro, ld, col);
            let trans = if size_of::<T>() == size_of::<<T as Scalar>::Real>() {
                Trans::Transpose
            } else {
                Trans::ConjugateTranspose
            };
            larf1l_s(
                Side::Right,
                (row - 1) as i32,
                col as i32,
                v.get_data(),
                0,
                1,
                taui,
                a,
                0,
                ld as i32,
                work.get_data_mut(),
                trans,
                true,
            )?;
        }
        for t in 0..col - 1 {
            a[ro + t * ld] = a[ro + t * ld].conjugate();
        }
    }
    Ok(())
}
