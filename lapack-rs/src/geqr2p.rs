//! Unblocked QR factorization with non-negative diagonal of `R` (`sgeqr2p`,
//! `dgeqr2p`, `cgeqr2p`, `zgeqr2p`).
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! `geqr2p` computes `A = Q·R` like [`crate::geqr2`] but with reflectors
//! from [`crate::larfgp`], so the diagonal of `R` is real and non-negative.
//!
//! # Arguments
//! - `m`, `n`, `a`, `lda`, `tau`, `work`: As for `geqr2` (`work` has length `n`).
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
use crate::helpers::blocks::{block, put_block, vget, vput};
use crate::larf1f::{clarf1f, dlarf1f, slarf1f, zlarf1f};
use crate::larfgp::{clarfgp, dlarfgp, slarfgp, zlarfgp};
use crate::options::Side;

pub(crate) type Larf1f<T> = fn(
    Side,
    i32,
    i32,
    &FortranArray<T>,
    i32,
    T,
    &mut FortranArray<T>,
    i32,
    &mut FortranArray<T>,
) -> Result<()>;

macro_rules! geqr2p_wrapper {
    ($(#[$doc:meta])* $name:ident, $t:ty, $larfg:ident, $larf1f:ident) => {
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
            geqr2p(m, n, a.get_data_mut(), lda, tau.get_data_mut(), work, $larfg, $larf1f)
        }
    };
}

geqr2p_wrapper!(
    /// Real Single Precision implementation of geqr2p
    sgeqr2p,
    f32,
    slarfgp,
    slarf1f
);
geqr2p_wrapper!(
    /// Real Double Precision implementation of geqr2p
    dgeqr2p,
    f64,
    dlarfgp,
    dlarf1f
);
geqr2p_wrapper!(
    /// Complex Single Precision implementation of geqr2p
    cgeqr2p,
    Complex<f32>,
    clarfgp,
    clarf1f
);
geqr2p_wrapper!(
    /// Complex Double Precision implementation of geqr2p
    zgeqr2p,
    Complex<f64>,
    zlarfgp,
    zlarf1f
);

/// The kernel on raw slices (so the blocked driver can call it on a window).
pub(crate) fn geqr2p<T: Scalar + Number>(
    m: i32,
    n: i32,
    a: &mut [T],
    lda: i32,
    tau: &mut [T],
    work: &mut FortranArray<T>,
    larfgp: Larfg<T>,
    larf1f: Larf1f<T>,
) -> Result<()> {
    let (mu, nu, ld) = (m as usize, n as usize, lda as usize);
    let k = mu.min(nu);
    for i in 1..=k {
        let ia = (i - 1) + (i - 1) * ld;
        let mut alpha = a[ia];
        let xo = ((i + 1).min(mu) - 1) + (i - 1) * ld;
        let mut x = vget(a, xo, 1, mu - i);
        let mut taui = T::zero();
        larfgp((mu - i + 1) as i32, &mut alpha, &mut x, 1, &mut taui);
        vput(a, xo, 1, mu - i, &x);
        a[ia] = alpha;
        tau[i - 1] = taui;
        if i < nu {
            let v = vget(a, ia, 1, mu - i + 1);
            let off = (i - 1) + i * ld;
            let mut c = block(a, off, ld, mu - i + 1, nu - i);
            larf1f(
                Side::Left,
                (mu - i + 1) as i32,
                (nu - i) as i32,
                &v,
                1,
                taui.conjugate(),
                &mut c,
                (mu - i + 1) as i32,
                work,
            )?;
            put_block(a, off, ld, mu - i + 1, nu - i, &c);
        }
    }
    Ok(())
}
