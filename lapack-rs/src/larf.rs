//! Applies an elementary (Householder) reflector to a matrix.
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! `larf` applies an elementary reflector `H` to an `m` by `n` matrix `C`,
//! from either the left or the right:
//!
//! ```text
//! H = I - tau * v * v^H
//! ```
//!
//! forming `H * C` (`side = Left`) or `C * H` (`side = Right`). If `tau = 0`,
//! `H` is the identity and `C` is left unchanged.
//!
//! # Arguments
//! - `side`: Which side `H` multiplies from.
//! - `m`, `n`: The dimensions of `C`.
//! - `v`: The vector `v`, dimension `1 + (m-1)*|incv|` (`Left`) or
//!   `1 + (n-1)*|incv|` (`Right`). Not read when `tau = 0`.
//! - `incv`: The stride between successive elements of `v`. `incv != 0`.
//! - `tau`: The scalar `tau`.
//! - `c`: The `m` by `n` matrix (mutable). Overwritten by `H*C` or `C*H`.
//! - `ldc`: Leading dimension of `C`, `>= max(1, m)`.
//! - `work`: Scratch, length at least `n` (`Left`) or `m` (`Right`).
//!
//! # Errors
//! Forwards whatever [`crate::blas::gemv`]/[`crate::blas::ger`] would report
//! — see the module note.
//!
//! # Note
//! Unlike [`crate::getf2`]/[`crate::potf2`], `v`, `c` and `work` are always
//! three genuinely distinct arrays at this API's boundary (Rust's ownership
//! rules guarantee it, whatever a caller's *own* Fortran-shaped code might
//! alias them to before calling in), so — unlike those two — this routine
//! calls the public, validated `gemv`/`ger`/`gerc` directly rather than
//! reimplementing their kernels. The reference itself has no `INFO` (it
//! trusts its caller completely), so this is a small, deliberate widening of
//! the "only a validating routine returns `Result`" rule: forwarding
//! `gemv`/`ger`'s own validation is strictly safer than the reference's
//! undefined behaviour on a bad `ldc`/`incv`, and it means this file doesn't
//! carry a second, hand-rolled copy of kernels already verified bit-exact
//! elsewhere. Every one of `gemv`'s calls here passes `alpha = 1`,
//! `beta = 0` — a detail worth noting because it's what makes the reference's
//! interleaved `*GEMV('No transpose', ...)` accumulation (flagged as
//! non-substitutable in `crate::potf2`'s module docs, where `alpha = -1` and
//! `beta` was often nonzero) safe to route through `gemv` here instead:
//! with `beta = 0` there is no pre-existing `Y` for the interleaving to
//! round differently against, and `alpha = 1` makes every `TEMP = ALPHA*X(J)`
//! step an exact identity, so `gemv`'s own (already bit-exact) accumulation
//! is *the same computation*, not just an equivalent one. This function is
//! part of the LAPACK library.

use fortran_array::prelude::*;

use crate::blas::gemv::{cgemv, dgemv, sgemv, zgemv};
use crate::blas::ger::{cgerc, dger, sger, zgerc};
use crate::error::Result;
use crate::helpers::win::rview;
use crate::ilalc::ilalc_s;
use crate::ilalr::ilalr_s;
use crate::options::{Side, Trans};

macro_rules! larf_wrapper {
    ($(#[$doc:meta])* $name:ident, $shim:ident, $t:ty, $trans:expr, $gemv:ident, $ger:ident) => {
        $(#[$doc])*
        ///
        /// # Errors
        ///
        /// See the module docs.
        #[allow(clippy::too_many_arguments)]
        pub fn $name(
            side: Side,
            m: i32,
            n: i32,
            v: &impl AsMat<$t>,
            incv: i32,
            tau: $t,
            c: &mut impl AsMatMut<$t>,
            ldc: i32,
            work: &mut impl AsMatMut<$t>,
        ) -> Result<()> {
            $shim(side, m, n, &v.as_mat(), incv, tau, &mut c.as_mat_mut(), ldc, &mut work.as_mat_mut())
        }

        /// The same on views, as a plain function (for kits that hold function pointers).
        ///
        /// # Errors
        ///
        /// See the module docs.
        #[allow(clippy::too_many_arguments)]
        pub(crate) fn $shim(
            side: Side,
            m: i32,
            n: i32,
            v: &MatRef<'_, $t>,
            incv: i32,
            tau: $t,
            c: &mut MatMut<'_, $t>,
            ldc: i32,
            work: &mut MatMut<'_, $t>,
        ) -> Result<()> {
            larf(
                side,
                m,
                n,
                v,
                incv,
                tau,
                c,
                ldc,
                work,
                $trans,
                |t, m, n, al, a, lda, x, incx, be, y, incy| $gemv(t, m, n, al, a, lda, x, incx, be, y, incy),
                |m, n, al, x, incx, y, incy, a, lda| $ger(m, n, al, x, incx, y, incy, a, lda),
            )
        }
    };
}

larf_wrapper!(
    /// Real Single Precision implementation of larf
    slarf,
    slarf_m,
    f32,
    Trans::Transpose,
    sgemv,
    sger
);
larf_wrapper!(
    /// Real Double Precision implementation of larf
    dlarf,
    dlarf_m,
    f64,
    Trans::Transpose,
    dgemv,
    dger
);
larf_wrapper!(
    /// Complex Single Precision implementation of larf
    clarf,
    clarf_m,
    num_core::complex::Complex<f32>,
    Trans::ConjugateTranspose,
    cgemv,
    cgerc
);
larf_wrapper!(
    /// Complex Double Precision implementation of larf
    zlarf,
    zlarf_m,
    num_core::complex::Complex<f64>,
    Trans::ConjugateTranspose,
    zgemv,
    zgerc
);

#[allow(clippy::too_many_arguments, clippy::if_not_else)]
fn larf<T: Number + PartialEq + std::ops::Neg<Output = T>>(
    side: Side,
    m: i32,
    n: i32,
    v: &MatRef<'_, T>,
    incv: i32,
    tau: T,
    c: &mut MatMut<'_, T>,
    ldc: i32,
    work: &mut MatMut<'_, T>,
    trans: Trans,
    gemv: impl Fn(
        Trans,
        i32,
        i32,
        T,
        &MatMut<'_, T>,
        i32,
        &MatRef<'_, T>,
        i32,
        T,
        &mut MatMut<'_, T>,
        i32,
    ) -> Result<()>,
    ger: impl Fn(
        i32,
        i32,
        T,
        &MatRef<'_, T>,
        i32,
        &MatRef<'_, T>,
        i32,
        &mut MatMut<'_, T>,
        i32,
    ) -> Result<()>,
) -> Result<()> {
    let zero = T::zero();
    let one = T::one();
    let apply_left = side == Side::Left;
    let mut lastv;
    let mut lastc = 0;
    let mut i = 1;
    // the array's own leading dimension, as the indexing it replaces used
    let ld = i32::try_from(c.ld()).unwrap_or(i32::MAX);

    if tau != zero {
        lastv = if apply_left { m } else { n };
        i = if incv > 0 { 1 + (lastv - 1) * incv } else { 1 };
        while lastv > 0 && v.get_data()[(i - 1).unsigned_abs() as usize] == zero {
            lastv -= 1;
            i -= incv;
        }
        lastc = if apply_left {
            ilalc_s(lastv, n, c.get_data(), 0, ld)
        } else {
            ilalr_s(m, lastv, c.get_data(), 0, ld)
        };
        if incv > 0 {
            i = 1;
        }
    } else {
        lastv = 0;
    }

    if lastv == 0 {
        return Ok(());
    }

    // V(i), the sub-vector the reference's `V(I)` argument denotes: a read-only view.
    let v_i = rview(v.get_data(), i - 1);

    if apply_left {
        // w(1:lastc) := C(1:lastv,1:lastc)^H * v(1:lastv)
        gemv(trans, lastv, lastc, one, c, ldc, &v_i, incv, zero, work, 1)?;
        // C(1:lastv,1:lastc) -= tau * v(1:lastv) * w(1:lastc)^H
        ger(lastv, lastc, -tau, &v_i, incv, &work.as_ref(), 1, c, ldc)?;
    } else {
        // w(1:lastc) := C(1:lastc,1:lastv) * v(1:lastv)
        gemv(
            Trans::NoTranspose,
            lastc,
            lastv,
            one,
            c,
            ldc,
            &v_i,
            incv,
            zero,
            work,
            1,
        )?;
        // C(1:lastc,1:lastv) -= tau * w(1:lastc) * v(1:lastv)^H
        ger(lastc, lastv, -tau, &work.as_ref(), 1, &v_i, incv, c, ldc)?;
    }
    Ok(())
}
