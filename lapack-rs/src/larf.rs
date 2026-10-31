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
use crate::ilalc::{ilaclc, iladlc, ilaslc, ilazlc};
use crate::ilalr::{ilaclr, iladlr, ilaslr, ilazlr};
use crate::options::{Side, Trans};

/// Real Single Precision implementation of larf
///
/// # Errors
///
/// See the module docs.
#[allow(clippy::too_many_arguments)]
pub fn slarf(
    side: Side,
    m: i32,
    n: i32,
    v: &FortranArray<f32>,
    incv: i32,
    tau: f32,
    c: &mut FortranArray<f32>,
    ldc: i32,
    work: &mut FortranArray<f32>,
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
        ilaslc,
        ilaslr,
        Trans::Transpose,
        sgemv,
        sger,
    )
}

/// Real Double Precision implementation of larf
///
/// # Errors
///
/// See the module docs.
#[allow(clippy::too_many_arguments)]
pub fn dlarf(
    side: Side,
    m: i32,
    n: i32,
    v: &FortranArray<f64>,
    incv: i32,
    tau: f64,
    c: &mut FortranArray<f64>,
    ldc: i32,
    work: &mut FortranArray<f64>,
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
        iladlc,
        iladlr,
        Trans::Transpose,
        dgemv,
        dger,
    )
}

/// Complex Single Precision implementation of larf
///
/// # Errors
///
/// See the module docs.
#[allow(clippy::too_many_arguments)]
pub fn clarf(
    side: Side,
    m: i32,
    n: i32,
    v: &FortranArray<num_core::complex::Complex<f32>>,
    incv: i32,
    tau: num_core::complex::Complex<f32>,
    c: &mut FortranArray<num_core::complex::Complex<f32>>,
    ldc: i32,
    work: &mut FortranArray<num_core::complex::Complex<f32>>,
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
        ilaclc,
        ilaclr,
        Trans::ConjugateTranspose,
        cgemv,
        cgerc,
    )
}

/// Complex Double Precision implementation of larf
///
/// # Errors
///
/// See the module docs.
#[allow(clippy::too_many_arguments)]
pub fn zlarf(
    side: Side,
    m: i32,
    n: i32,
    v: &FortranArray<num_core::complex::Complex<f64>>,
    incv: i32,
    tau: num_core::complex::Complex<f64>,
    c: &mut FortranArray<num_core::complex::Complex<f64>>,
    ldc: i32,
    work: &mut FortranArray<num_core::complex::Complex<f64>>,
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
        ilazlc,
        ilazlr,
        Trans::ConjugateTranspose,
        zgemv,
        zgerc,
    )
}

/// A precision-specific `gemv`.
type Gemv<T> = fn(
    Trans,
    i32,
    i32,
    T,
    &FortranArray<T>,
    i32,
    &FortranArray<T>,
    i32,
    T,
    &mut FortranArray<T>,
    i32,
) -> Result<()>;
/// A precision-specific `ger`/`gerc`.
type Ger<T> = fn(
    i32,
    i32,
    T,
    &FortranArray<T>,
    i32,
    &FortranArray<T>,
    i32,
    &mut FortranArray<T>,
    i32,
) -> Result<()>;

/// Generic kernel, shared by all four precisions.
///
/// `ilalc`/`ilalr` are the precision-specific last-nonzero-column/row
/// scanners; `trans` is `Transpose` for the real forms and
/// `ConjugateTranspose` for the complex ones, matching the reference's own
/// choice for the `side = Left` `*GEMV` call; `gemv`/`ger` are the
/// precision-specific BLAS routines (`ger` conjugating its `y` operand for
/// the complex forms, i.e. `*GERC`).
#[allow(clippy::too_many_arguments, clippy::if_not_else)]
fn larf<T: Number + PartialEq + std::ops::Neg<Output = T>>(
    side: Side,
    m: i32,
    n: i32,
    v: &FortranArray<T>,
    incv: i32,
    tau: T,
    c: &mut FortranArray<T>,
    ldc: i32,
    work: &mut FortranArray<T>,
    ilalc: fn(i32, i32, &FortranArray<T>, i32) -> i32,
    ilalr: fn(i32, i32, &FortranArray<T>, i32) -> i32,
    trans: Trans,
    gemv: Gemv<T>,
    ger: Ger<T>,
) -> Result<()> {
    let zero = T::zero();
    let one = T::one();
    let apply_left = side == Side::Left;
    let mut lastv;
    let mut lastc = 0;
    let mut i = 1;

    if tau != zero {
        lastv = if apply_left { m } else { n };
        i = if incv > 0 { 1 + (lastv - 1) * incv } else { 1 };
        while lastv > 0 && v[i] == zero {
            lastv -= 1;
            i -= incv;
        }
        lastc = if apply_left {
            ilalc(lastv, n, c, ldc)
        } else {
            ilalr(m, lastv, c, ldc)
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

    // V(i), the sub-vector the reference's `V(I)` argument denotes: a
    // read-only offset view, safe to copy since nothing writes back through
    // it (see `crate::getf2`'s module docs for why a copy is the right tool
    // here rather than a workaround).
    let voff = (i - 1).unsigned_abs() as usize;
    let v_i = FortranArray::new(&v.get_data()[voff..], &[v.get_data().len() - voff]);

    if apply_left {
        // w(1:lastc) := C(1:lastv,1:lastc)^H * v(1:lastv)
        gemv(trans, lastv, lastc, one, c, ldc, &v_i, incv, zero, work, 1)?;
        // C(1:lastv,1:lastc) -= tau * v(1:lastv) * w(1:lastc)^H
        ger(lastv, lastc, -tau, &v_i, incv, work, 1, c, ldc)?;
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
        ger(lastc, lastv, -tau, work, 1, &v_i, incv, c, ldc)?;
    }
    Ok(())
}
