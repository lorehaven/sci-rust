//! Applies an elementary (Householder) reflector to a matrix, assuming
//! `v(1) = 1`.
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! `larf1f` applies an elementary reflector `H` to an `m` by `n` matrix `C`,
//! from either the left or the right:
//!
//! ```text
//! H = I - tau * v * v^H
//! ```
//!
//! forming `H * C` (`side = Left`) or `C * H` (`side = Right`). If `tau = 0`,
//! `H` is the identity and `C` is left unchanged.
//!
//! Unlike [`crate::larf`], `v(1)` is assumed to be `1` and is **not stored**
//! — `v`'s first addressed entry is `v(2)` — which lets the reference split
//! `H*C`/`C*H` into a cheap single-row update (the `v(1) = 1` term) plus a
//! `GEMV`+`GER` pair over the remaining `m - 1`/`n - 1` rows or columns,
//! instead of `larf`'s single `GEMV`+`GER` over the full vector.
//!
//! # Arguments
//! - `side`: Which side `H` multiplies from.
//! - `m`, `n`: The dimensions of `C`.
//! - `v`: The vector `v`, dimension `1 + (m-1)*|incv|` (`Left`) or
//!   `1 + (n-1)*|incv|` (`Right`). `v(1)` is never read. Not read at all when
//!   `tau = 0`.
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
//! The reference's single-row update (the `v(1) = 1` term) is a pure
//! elementwise operation — `W(J) += C(1,J)` / `C(1,J) -= TAU*W(J)`, one
//! multiply-add per index, no cross-element accumulation — so unlike the
//! `*GEMV`/`*GER` calls (real accumulations, where evaluation order can
//! change the rounded result), it's safe to hand-roll directly rather than
//! call `*AXPY`: any order reproduces `*AXPY`'s bit pattern exactly. That
//! turns out to be necessary, not just convenient — the complex reference
//! (`CLARF1F`/`ZLARF1F`) doesn't call `*AXPY` for the `side = Left` row
//! update at all, since it needs `CONJG` on an operand and there is no
//! "conjugating AXPY" in the BLAS; it hand-rolls a `DO` loop with `DCONJG`
//! instead (`side = Right`'s row update needs no conjugate, so *that* one
//! does stay on `*AXPY` in the reference — immaterial here, since the
//! hand-rolled form matches it bit-for-bit regardless). `Scalar::conjugate`
//! is the identity for real types, so one hand-rolled loop, used
//! unconditionally, serves all four precisions and reduces to the real
//! reference's plain `*AXPY` accumulation exactly.
//!
//! `C`'s row/column 1 and its `2:lastv` remainder are read (for `*GEMV`) and
//! then written (for `*GER`) through the *same* backing array, so — for the
//! reason documented on [`crate::getf2`] — the `*GEMV` read goes through a
//! bounded, copied offset view (see [`view2d`]) rather than the public,
//! validated `gemv` being handed a live sub-borrow of `c`, and the `*GER`
//! write goes through a copy-out/mutate/copy-back (see [`with_slice_mut2d`])
//! for the same reason `crate::larft_lvl2`'s `*TRMV` self-application does.
//! This function is part of the LAPACK library.

use fortran_array::prelude::*;

use crate::blas::gemv::{cgemv, dgemv, sgemv, zgemv};
use crate::blas::ger::{cgerc, dger, sger, zgerc};
use crate::error::Result;
use crate::ilalc::{ilaclc, iladlc, ilaslc, ilazlc};
use crate::ilalr::{ilaclr, iladlr, ilaslr, ilazlr};
use crate::options::{Side, Trans};

/// Real Single Precision implementation of `larf1f`
///
/// # Errors
///
/// See the module docs.
#[allow(clippy::too_many_arguments)]
pub fn slarf1f(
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
    larf1f(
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

/// Real Double Precision implementation of `larf1f`
///
/// # Errors
///
/// See the module docs.
#[allow(clippy::too_many_arguments)]
pub fn dlarf1f(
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
    larf1f(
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

/// Complex Single Precision implementation of `larf1f`
///
/// # Errors
///
/// See the module docs.
#[allow(clippy::too_many_arguments)]
pub fn clarf1f(
    side: Side,
    m: i32,
    n: i32,
    v: &FortranArray<num::complex::Complex<f32>>,
    incv: i32,
    tau: num::complex::Complex<f32>,
    c: &mut FortranArray<num::complex::Complex<f32>>,
    ldc: i32,
    work: &mut FortranArray<num::complex::Complex<f32>>,
) -> Result<()> {
    larf1f(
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

/// Complex Double Precision implementation of `larf1f`
///
/// # Errors
///
/// See the module docs.
#[allow(clippy::too_many_arguments)]
pub fn zlarf1f(
    side: Side,
    m: i32,
    n: i32,
    v: &FortranArray<num::complex::Complex<f64>>,
    incv: i32,
    tau: num::complex::Complex<f64>,
    c: &mut FortranArray<num::complex::Complex<f64>>,
    ldc: i32,
    work: &mut FortranArray<num::complex::Complex<f64>>,
) -> Result<()> {
    larf1f(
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

/// A read-only offset view into `data`, covering exactly `len` elements —
/// see `crate::larft_lvl2`'s identically-named helper for why the length is
/// bounded rather than "everything from `offset` to the end of `data`", and
/// why `offset` is clamped to `data.len()` rather than trusted (the same
/// "compute an address one past the end, but never dereference it" pattern
/// the reference relies on shows up here too, for `lastv == 1`).
fn view<T: Number>(data: &[T], offset: usize, len: usize) -> FortranArray<T> {
    let offset = offset.min(data.len());
    let end = (offset + len).min(data.len());
    FortranArray::new(&data[offset..end], &[end - offset])
}

/// The number of elements spanned by `count` entries spaced `stride` apart,
/// starting from the first. See `crate::larft_lvl2`'s identical helper.
#[allow(clippy::cast_sign_loss)]
const fn strided_len(count: i32, stride: usize) -> usize {
    if count <= 0 {
        0
    } else {
        (count as usize - 1) * stride + 1
    }
}

/// A read-only offset view suitable for `gemv`'s matrix argument, `cols`
/// columns wide with a declared leading dimension of `lda` (matching the
/// `lda` the caller passes alongside it, since `FortranArray`'s `(i, j)`
/// indexing computes offsets from the view's own declared shape, not from
/// whatever `lda` happens to be passed next to it). See [`view`] for why the
/// size is bounded and the offset clamped.
#[allow(clippy::cast_sign_loss)]
fn view2d<T: Number>(data: &[T], offset: usize, lda: usize, cols: i32) -> FortranArray<T> {
    let offset = offset.min(data.len());
    let cols = cols.max(0) as usize;
    let end = (offset + lda * cols).min(data.len());
    FortranArray::new(&data[offset..end], &[lda, cols.max(1)])
}

/// The mutable counterpart to [`view2d`]: copies `lda * cols` elements
/// starting at 0-based `offset` out into a `(lda, cols)`-shaped array,
/// applies `f`, and writes the result back.
#[allow(clippy::cast_sign_loss)]
fn with_slice_mut2d<T: Number>(
    data: &mut [T],
    offset: usize,
    lda: usize,
    cols: i32,
    f: impl FnOnce(&mut FortranArray<T>) -> Result<()>,
) -> Result<()> {
    let offset = offset.min(data.len());
    let cols = cols.max(0) as usize;
    let end = (offset + lda * cols).min(data.len());
    let mut buf = FortranArray::new(&data[offset..end], &[lda, cols.max(1)]);
    f(&mut buf)?;
    data[offset..end].copy_from_slice(buf.get_data());
    Ok(())
}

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
#[allow(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss
)]
fn larf1f<T: Scalar<Real = R> + Number + std::ops::Neg<Output = T>, R: RealScalar>(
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
    let ldcu = ldc.unsigned_abs() as usize;
    let incvu = incv.unsigned_abs() as usize;

    let mut lastv = 1;
    let mut lastc = 0;
    let mut i = 1;

    if tau != zero {
        lastv = if apply_left { m } else { n };
        i = if incv > 0 { 1 + (lastv - 1) * incv } else { 1 };
        while lastv > 1 && v[i] == zero {
            lastv -= 1;
            i -= incv;
        }
        lastc = if apply_left {
            ilalc(lastv, n, c, ldc)
        } else {
            ilalr(m, lastv, c, ldc)
        };
        if incv > 0 {
            i = 1 + incv;
        }
    }

    if lastc == 0 {
        return Ok(());
    }

    let lastcu = lastc as usize;
    let lastvm1 = lastv - 1;

    if apply_left {
        if lastv == 1 {
            // C(1,1:lastc) := (1 - tau) * C(1,1:lastc)
            let alpha = one - tau;
            let c_data = c.get_data_mut();
            let mut idx = 0usize;
            for _ in 0..lastcu {
                c_data[idx] = alpha * c_data[idx];
                idx += ldcu;
            }
        } else {
            let voff = (i - 1).unsigned_abs() as usize;
            let v_i = view(v.get_data(), voff, strided_len(lastvm1, incvu));

            // w(1:lastc) := C(2:lastv,1:lastc)^{T/H} * v(2:lastv)
            let a = view2d(c.get_data(), 1, ldcu, lastc);
            gemv(
                trans, lastvm1, lastc, one, &a, ldc, &v_i, incv, zero, work, 1,
            )?;

            // w(1:lastc) += conj(C(1,1:lastc))
            {
                let c_data = c.get_data();
                let w_data = work.get_data_mut();
                for (w_j, c_1j) in w_data
                    .iter_mut()
                    .zip(c_data.iter().step_by(ldcu.max(1)))
                    .take(lastcu)
                {
                    *w_j += c_1j.conjugate();
                }
            }

            // C(1,1:lastc) := C(...) - tau * conj(w(1:lastc))
            {
                let w_data = work.get_data();
                let c_data = c.get_data_mut();
                for (c_1j, w_j) in c_data
                    .iter_mut()
                    .step_by(ldcu.max(1))
                    .zip(w_data)
                    .take(lastcu)
                {
                    *c_1j -= tau * w_j.conjugate();
                }
            }

            // C(2:lastv,1:lastc) -= tau * v(2:lastv) * w(1:lastc)^H
            with_slice_mut2d(c.get_data_mut(), 1, ldcu, lastc, |a| {
                ger(lastvm1, lastc, -tau, &v_i, incv, work, 1, a, ldc)
            })?;
        }
    } else {
        if lastv == 1 {
            // C(1:lastc,1) := (1 - tau) * C(1:lastc,1)
            let alpha = one - tau;
            let c_data = c.get_data_mut();
            for c_ij in c_data.iter_mut().take(lastcu) {
                *c_ij = alpha * *c_ij;
            }
        } else {
            let voff = (i - 1).unsigned_abs() as usize;
            let v_i = view(v.get_data(), voff, strided_len(lastvm1, incvu));

            // w(1:lastc) := C(1:lastc,2:lastv) * v(2:lastv)
            let a = view2d(c.get_data(), ldcu, ldcu, lastvm1);
            gemv(
                Trans::NoTranspose,
                lastc,
                lastvm1,
                one,
                &a,
                ldc,
                &v_i,
                incv,
                zero,
                work,
                1,
            )?;

            // w(1:lastc) += C(1:lastc,1)
            {
                let c_data = c.get_data();
                let w_data = work.get_data_mut();
                for (w_j, c_j1) in w_data.iter_mut().zip(c_data).take(lastcu) {
                    *w_j += one * *c_j1;
                }
            }

            // C(1:lastc,1) := C(...) - tau * w(1:lastc)
            {
                let w_data = work.get_data();
                let c_data = c.get_data_mut();
                for (c_j1, w_j) in c_data.iter_mut().zip(w_data).take(lastcu) {
                    *c_j1 += (-tau) * *w_j;
                }
            }

            // C(1:lastc,2:lastv) -= tau * w(1:lastc) * v(2:lastv)^H
            with_slice_mut2d(c.get_data_mut(), ldcu, ldcu, lastvm1, |a| {
                ger(lastc, lastvm1, -tau, work, 1, &v_i, incv, a, ldc)
            })?;
        }
    }
    Ok(())
}
