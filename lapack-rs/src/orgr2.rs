//! Generates the orthogonal (unitary) matrix of an RQ factorization,
//! unblocked (`sorgr2`, `dorgr2`, `cungr2`, `zungr2`).
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! `orgr2` generates the last `m` rows of the `n`-by-`n` matrix `Q` given as a
//! product of `k` reflectors from [`crate::gerqf`].
//!
//! # Arguments
//! - `m`, `n`, `k`, `a`, `lda`, `tau`: The reflectors; `a` is overwritten by
//!   the rows of `Q`.
//! - `work`: Scratch of length `m`.
//!
//! # Errors
//! Validates `m` (1), `n` (2), `k` (3) and `lda` (5).

#![allow(
    clippy::needless_late_init,
    clippy::useless_let_if_seq,
    clippy::missing_const_for_fn,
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
use crate::helpers::blocks::vget;
use crate::larf1l::larf1l_s;
use crate::options::{Side, Trans};

macro_rules! orgr2_wrapper {
    ($(#[$doc:meta])* $name:ident, $t:ty) => {
        $(#[$doc])*
        ///
        /// # Errors
        ///
        /// See the module docs.
        pub fn $name(
            m: i32, n: i32, k: i32, a: &mut FortranArray<$t>, lda: i32, tau: &FortranArray<$t>,
            work: &mut FortranArray<$t>,
        ) -> Result<()> {
            check(m, n, k, lda)?;
            orgr2(m, n, k, a.get_data_mut(), lda, tau.get_data(), work)
        }
    };
}

orgr2_wrapper!(
    /// Real Single Precision implementation of orgr2
    sorgr2,
    f32
);
orgr2_wrapper!(
    /// Real Double Precision implementation of orgr2
    dorgr2,
    f64
);
orgr2_wrapper!(
    /// Complex Single Precision implementation of ungr2
    cungr2,
    Complex<f32>
);
orgr2_wrapper!(
    /// Complex Double Precision implementation of ungr2
    zungr2,
    Complex<f64>
);

pub(crate) fn check(m: i32, n: i32, k: i32, lda: i32) -> Result<()> {
    if m < 0 {
        return Err(LapackError::invalid_argument(1, "M must be non-negative"));
    } else if n < m {
        return Err(LapackError::invalid_argument(2, "N must be at least M"));
    } else if k < 0 || k > m {
        return Err(LapackError::invalid_argument(3, "K must be in 0..=M"));
    } else if lda < 1.max(m) {
        return Err(LapackError::invalid_argument(
            5,
            "LDA must be at least max(1, M)",
        ));
    }
    Ok(())
}

/// The kernel on raw slices (so the blocked driver can call it on a window).
pub(crate) fn orgr2<T: Scalar + Number>(
    m: i32,
    n: i32,
    k: i32,
    a: &mut [T],
    lda: i32,
    tau: &[T],
    work: &mut FortranArray<T>,
) -> Result<()> {
    if m <= 0 {
        return Ok(());
    }
    let (mu, nu, ku, ld) = (m as usize, n as usize, k as usize, lda as usize);
    let (zero, one) = (T::zero(), T::one());
    let ix = |i: usize, j: usize| (i - 1) + (j - 1) * ld;
    if ku < mu {
        for j in 1..=nu {
            for l in 1..=mu - ku {
                a[ix(l, j)] = zero;
            }
            if j > nu - mu && j <= nu - ku {
                a[ix(j + mu - nu, j)] = one;
            }
        }
    }
    for i in 1..=ku {
        let ii = mu - ku + i;
        let cols = nu - mu + ii;
        let taui = tau[i - 1];
        for t in 0..cols - 1 {
            let p = ix(ii, 1) + t * ld;
            a[p] = a[p].conjugate();
        }
        if ii > 1 {
            let v = vget(a, ix(ii, 1), ld, cols);
            let trans = if size_of::<T>() == size_of::<<T as Scalar>::Real>() {
                Trans::Transpose
            } else {
                Trans::ConjugateTranspose
            };
            larf1l_s(
                Side::Right,
                (ii - 1) as i32,
                cols as i32,
                v.get_data(),
                0,
                1,
                taui.conjugate(),
                a,
                0,
                ld as i32,
                work.get_data_mut(),
                trans,
                true,
            )?;
        }
        let negtau = taui.scale_real(-<T::Real as num_core::One>::one());
        for t in 0..cols - 1 {
            let p = ix(ii, 1) + t * ld;
            a[p] = negtau * a[p];
        }
        for t in 0..cols - 1 {
            let p = ix(ii, 1) + t * ld;
            a[p] = a[p].conjugate();
        }
        a[ix(ii, cols)] = one - taui.conjugate();
        for l in cols + 1..=nu {
            a[ix(ii, l)] = zero;
        }
    }
    Ok(())
}
