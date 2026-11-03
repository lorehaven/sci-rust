//! Applies an elementary (Householder) reflector to a general rectangular
//! matrix, with loop unrolling when the reflector has order at most 10.
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! `larfx` applies an elementary reflector `H = I - tau*v*vᴴ` to an `m` by
//! `n` matrix `C`, from either the left (`H*C`, `H` of order `m`) or the
//! right (`C*H`, `H` of order `n`). If `tau = 0`, `H` is the identity and
//! `C` is left unchanged. Unlike [`crate::larf`], `v` is always taken with
//! stride 1 (the reference has no `INCV` argument).
//!
//! # Arguments
//! - `side`: Which side `H` multiplies from.
//! - `m`, `n`: The dimensions of `C`.
//! - `v`: The reflector vector, dimension `m` (`Left`) or `n` (`Right`).
//! - `tau`: The scalar `tau`.
//! - `c`: The `m` by `n` matrix (mutable). Overwritten by `H*C` or `C*H`.
//! - `ldc`: Leading dimension of `C`, `>= max(1, m)`.
//! - `work`: Scratch space, only referenced when `H` has order greater
//!   than 10 (length at least `n` for `Left`, `m` for `Right`).
//!
//! # Note
//! For a reflector of order `k` in `1..=10` this reproduces the reference's
//! hand-unrolled special cases rather than delegating to [`crate::larf`]:
//! `T(i) = tau*v(i)` and `SUM(j) = Σ conj(v(i))*C(i,j)` (`Left`) or
//! `SUM(j) = Σ v(i)*C(j,i)` (`Right`, `T(i) = tau*conj(v(i))`), then
//! `C(i,j) -= SUM(j)*T(i)`, both accumulated in the same left-to-right
//! order the reference's manually-unrolled sums use, so this is bit-exact
//! with the reference for every `k` in that range even though it is
//! written as one parameterised loop instead of ten literal blocks. `k = 1`
//! is genuinely a different formula in the reference, not merely that
//! general pattern degenerated to one term - `T1 = 1 - tau*v(1)*conj(v(1))`
//! is computed once and used to scale the single row/column directly - so
//! it keeps its own branch here rather than being folded into the `SUM`
//! loop. A reflector of order 0 or greater than 10 is delegated to
//! [`crate::larf`] (with `incv = 1`), exactly as the reference's own
//! fallen-through computed `GOTO` does. This function is part of the
//! LAPACK library.

use fortran_array::prelude::*;

use crate::larf::{clarf_m, dlarf_m, slarf_m, zlarf_m};
use crate::options::Side;

macro_rules! larfx_wrapper {
    ($(#[$doc:meta])* $name:ident, $shim:ident, $t:ty, $larf:ident) => {
        $(#[$doc])*
        #[allow(clippy::too_many_arguments)]
        pub fn $name(
            side: Side,
            m: i32,
            n: i32,
            v: &impl AsMat<$t>,
            tau: $t,
            c: &mut impl AsMatMut<$t>,
            ldc: i32,
            work: &mut impl AsMatMut<$t>,
        ) {
            larfx(side, m, n, &v.as_mat(), tau, &mut c.as_mat_mut(), ldc, &mut work.as_mat_mut(), $larf);
        }

        /// [`$name`] on views, as a plain function (for kits that hold function pointers).
        #[allow(clippy::too_many_arguments)]
        pub(crate) fn $shim(
            side: Side,
            m: i32,
            n: i32,
            v: &MatRef<'_, $t>,
            tau: $t,
            c: &mut MatMut<'_, $t>,
            ldc: i32,
            work: &mut MatMut<'_, $t>,
        ) {
            larfx(side, m, n, v, tau, c, ldc, work, $larf);
        }
    };
}

larfx_wrapper!(
    /// Real Single Precision implementation of `larfx`
    slarfx,
    slarfx_m,
    f32,
    slarf_m
);
larfx_wrapper!(
    /// Real Double Precision implementation of `larfx`
    dlarfx,
    dlarfx_m,
    f64,
    dlarf_m
);
larfx_wrapper!(
    /// Complex Single Precision implementation of `larfx`
    clarfx,
    clarfx_m,
    num_core::complex::Complex<f32>,
    clarf_m
);
larfx_wrapper!(
    /// Complex Double Precision implementation of `larfx`
    zlarfx,
    zlarfx_m,
    num_core::complex::Complex<f64>,
    zlarf_m
);

type LarfFn<N> = for<'a, 'b, 'c, 'd> fn(
    Side,
    i32,
    i32,
    &'a MatRef<'b, N>,
    i32,
    N,
    &'c mut MatMut<'d, N>,
    i32,
    &mut MatMut<'_, N>,
) -> crate::error::Result<()>;

#[allow(clippy::too_many_arguments)]
fn larfx<N: Number + Scalar>(
    side: Side,
    m: i32,
    n: i32,
    v: &MatRef<'_, N>,
    tau: N,
    c: &mut MatMut<'_, N>,
    ldc: i32,
    work: &mut MatMut<'_, N>,
    larf: LarfFn<N>,
) {
    if tau == N::zero() {
        return;
    }
    let order = if side == Side::Left { m } else { n };

    if !(1..=10).contains(&order) {
        larf(side, m, n, v, 1, tau, c, ldc, work)
            .expect("m, n and ldc are always consistent for a valid larfx call");
        return;
    }

    let one = N::one();
    if order == 1 {
        let t1 = one - (tau * v[1_i32]) * v[1_i32].conjugate();
        if side == Side::Left {
            for j in 1..=n {
                c[(1_i32, j)] = t1 * c[(1_i32, j)];
            }
        } else {
            for j in 1..=m {
                c[(j, 1_i32)] = t1 * c[(j, 1_i32)];
            }
        }
        return;
    }

    let ord = order.unsigned_abs() as usize;
    let ldu = ldc.unsigned_abs() as usize;
    let vd = &v.get_data()[..ord];
    let cd = c.get_data_mut();
    if side == Side::Left {
        // `tau * v(i)` is the same for every column.
        let tv: Vec<N> = vd.iter().map(|&x| tau * x).collect();
        for j in 0..n.unsigned_abs() as usize {
            let col = &mut cd[j * ldu..j * ldu + ord];
            let mut sum = N::zero();
            for (&vi, &ci) in vd.iter().zip(col.iter()) {
                sum += vi.conjugate() * ci;
            }
            for (ci, &t) in col.iter_mut().zip(&tv) {
                *ci -= sum * t;
            }
        }
    } else {
        // Row sums accumulate over the columns in order, so each row keeps the reference's order.
        let mu = m.unsigned_abs() as usize;
        let tv: Vec<N> = vd.iter().map(|&x| tau * x.conjugate()).collect();
        let mut sums = vec![N::zero(); mu];
        for (i, &vi) in vd.iter().enumerate() {
            for (sj, &cj) in sums.iter_mut().zip(&cd[i * ldu..i * ldu + mu]) {
                *sj += vi * cj;
            }
        }
        for (i, &t) in tv.iter().enumerate() {
            for (cj, &sj) in cd[i * ldu..i * ldu + mu].iter_mut().zip(&sums) {
                *cj -= sj * t;
            }
        }
    }
}
