//! Unblocked QL factorization of a general matrix (`sgeql2`, `dgeql2`,
//! `cgeql2`, `zgeql2`).
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! `geql2` computes `A = Q·L` of an `m`-by-`n` matrix with `Q` a product of
//! elementary reflectors `H(k) … H(2) H(1)`, `k = min(m, n)`.
//!
//! # Arguments
//! - `m`, `n`, `a`, `lda`: The matrix; on exit the lower trapezoid holds `L`
//!   and the rest, with `tau`, the reflectors.
//! - `tau`: `[out]` the reflector scalar factors.
//! - `work`: Scratch of length `n`.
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
use crate::helpers::blocks::{block, put_block, vget, vput};
use crate::larf1l::{clarf1l, dlarf1l, slarf1l, zlarf1l};
use crate::larfg::{clarfg, dlarfg, slarfg, zlarfg};
use crate::options::Side;

pub(crate) type Larfg<T> = fn(i32, &mut T, &mut FortranArray<T>, i32, &mut T);
pub(crate) type Larf1l<T> = fn(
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

macro_rules! geql2_wrapper {
    ($(#[$doc:meta])* $name:ident, $t:ty, $larfg:ident, $larf1l:ident) => {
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
            geql2(m, n, a.get_data_mut(), lda, tau.get_data_mut(), work, $larfg, $larf1l)
        }
    };
}

geql2_wrapper!(
    /// Real Single Precision implementation of geql2
    sgeql2,
    f32,
    slarfg,
    slarf1l
);
geql2_wrapper!(
    /// Real Double Precision implementation of geql2
    dgeql2,
    f64,
    dlarfg,
    dlarf1l
);
geql2_wrapper!(
    /// Complex Single Precision implementation of geql2
    cgeql2,
    Complex<f32>,
    clarfg,
    clarf1l
);
geql2_wrapper!(
    /// Complex Double Precision implementation of geql2
    zgeql2,
    Complex<f64>,
    zlarfg,
    zlarf1l
);

/// The kernel on raw slices (so the blocked driver can call it on a window).
pub(crate) fn geql2<T: Scalar + Number>(
    m: i32,
    n: i32,
    a: &mut [T],
    lda: i32,
    tau: &mut [T],
    work: &mut FortranArray<T>,
    larfg: Larfg<T>,
    larf1l: Larf1l<T>,
) -> Result<()> {
    let (mu, nu, ld) = (m as usize, n as usize, lda as usize);
    let k = mu.min(nu);
    for i in (1..=k).rev() {
        let (row, col) = (mu - k + i, nu - k + i);
        let ix = (col - 1) * ld;
        let mut alpha = a[ix + row - 1];
        let mut x = vget(a, ix, 1, row - 1);
        let mut taui = T::zero();
        larfg(row as i32, &mut alpha, &mut x, 1, &mut taui);
        vput(a, ix, 1, row - 1, &x);
        a[ix + row - 1] = alpha;
        tau[i - 1] = taui;
        if col > 1 {
            let v = vget(a, ix, 1, row);
            let mut c = block(a, 0, ld, row, col - 1);
            larf1l(
                Side::Left,
                row as i32,
                (col - 1) as i32,
                &v,
                1,
                taui.conjugate(),
                &mut c,
                row.max(1) as i32,
                work,
            )?;
            put_block(a, 0, ld, row, col - 1, &c);
        }
    }
    Ok(())
}
