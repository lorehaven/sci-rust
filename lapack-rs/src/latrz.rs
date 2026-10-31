//! Factors a trapezoidal matrix as `R·Z` (`slatrz`, `dlatrz`, `clatrz`,
//! `zlatrz`).
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! `latrz` reduces the `m`-by-`(m + l)` upper trapezoidal matrix `[A1 A2]` to
//! upper triangular form by unitary transformations from the right.
//!
//! # Arguments
//! - `m`, `n`, `l`, `a`, `lda`: The matrix and the number of columns of `A2`.
//! - `tau`: `[out]` the reflector scalar factors.
//! - `work`: Scratch of length `m`.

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

use crate::geqrt::Larfg;
use crate::helpers::blocks::{vget, vput};
use crate::larfg::{clarfg, dlarfg, slarfg, zlarfg};
use crate::larz::larz;
use crate::options::Side;

macro_rules! latrz_wrapper {
    ($(#[$doc:meta])* $name:ident, $t:ty, $larfg:ident) => {
        $(#[$doc])*
        pub fn $name(
            m: i32, n: i32, l: i32, a: &mut FortranArray<$t>, lda: i32, tau: &mut FortranArray<$t>,
            work: &mut FortranArray<$t>,
        ) {
            latrz::<$t>(m as usize, n as usize, l as usize, a.get_data_mut(), lda as usize, tau.get_data_mut(), work.get_data_mut(), $larfg);
        }
    };
}

latrz_wrapper!(
    /// Real Single Precision implementation of latrz
    slatrz,
    f32,
    slarfg
);
latrz_wrapper!(
    /// Real Double Precision implementation of latrz
    dlatrz,
    f64,
    dlarfg
);
latrz_wrapper!(
    /// Complex Single Precision implementation of latrz
    clatrz,
    Complex<f32>,
    clarfg
);
latrz_wrapper!(
    /// Complex Double Precision implementation of latrz
    zlatrz,
    Complex<f64>,
    zlarfg
);

/// The kernel on raw slices (so the blocked driver can call it on a window).
#[allow(clippy::too_many_arguments)]
pub(crate) fn latrz<T: Scalar + Number>(
    m: usize,
    n: usize,
    l: usize,
    a: &mut [T],
    lda: usize,
    tau: &mut [T],
    work: &mut [T],
    larfg: Larfg<T>,
) {
    if m == 0 {
        return;
    }
    if m == n {
        for t in tau.iter_mut().take(n) {
            *t = T::zero();
        }
        return;
    }
    let ia = |i: usize, j: usize| (i - 1) + (j - 1) * lda;
    for i in (1..=m).rev() {
        let xo = ia(i, n - l + 1);
        for t in 0..l {
            let p = xo + t * lda;
            a[p] = a[p].conjugate();
        }
        let mut alpha = a[ia(i, i)].conjugate();
        let mut x = vget(a, xo, lda, l);
        let mut taui = T::zero();
        larfg((l + 1) as i32, &mut alpha, &mut x, 1, &mut taui);
        vput(a, xo, lda, l, &x);
        let taui = taui.conjugate();
        tau[i - 1] = taui;
        let v: Vec<T> = (0..l).map(|t| a[xo + t * lda]).collect();
        larz(
            Side::Right,
            i - 1,
            n - i + 1,
            l,
            &v,
            1,
            taui.conjugate(),
            &mut a[ia(1, i)..],
            lda,
            work,
        );
        a[ia(i, i)] = alpha.conjugate();
    }
}
