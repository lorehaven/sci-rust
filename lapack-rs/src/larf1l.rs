//! Applies an elementary (Householder) reflector to a matrix, assuming
//! `v(lastv) = 1`, where `lastv` is the last non-zero element.
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! `larf1l` applies an elementary reflector `H` to an `m` by `n` matrix `C`,
//! from either the left or the right:
//!
//! ```text
//! H = I - tau * v * v^H
//! ```
//!
//! forming `H * C` (`side = Left`) or `C * H` (`side = Right`). If `tau = 0`,
//! `H` is the identity and `C` is left unchanged.
//!
//! Unlike [`crate::larf1f`] (which assumes `v(1) = 1`), here the implicit `1`
//! sits at `v`'s *last* addressed position (`v(m)` for `Left`, `v(n)` for
//! `Right`) — the reference never scans that position away, only trims
//! *leading* zeros ahead of it (`firstv` grows from `1`, mirroring
//! [`crate::larf1f`]'s `lastv` shrinking from the end).
//!
//! # Arguments
//! - `side`: Which side `H` multiplies from.
//! - `m`, `n`: The dimensions of `C`.
//! - `v`: The vector `v`, dimension `1 + (m-1)*|incv|` (`Left`) or
//!   `1 + (n-1)*|incv|` (`Right`). The last addressed entry is never read.
//!   Not read at all when `tau = 0`.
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
//! Same hand-rolled-conjugate-loop reasoning as [`crate::larf1f`]: the
//! reference's single-row/column combine step is a pure elementwise
//! operation, safe to hand-roll for all four precisions (`Scalar::conjugate`
//! is the identity for real types) rather than needing a separate complex
//! "conjugating AXPY" code path — which the complex reference (`CLARF1L`)
//! does need for its own `side = Left` update, hand-rolling a `CONJG` loop
//! where the real form calls `DAXPY` directly.
//!
//! **`DLARF1L` alone disagrees with `SLARF1L`/`CLARF1L`/`ZLARF1L` on the
//! `side = Right`, `firstv == lastv` (single-column, `v` all-implicit-one)
//! case** — not a real-vs-complex split, a `DLARF1L`-specific one: the other
//! three scale `C(1, lastv)`, the column the reflector actually touches
//! (`SSCAL`/`CSCAL`/`ZSCAL` all take `C(1, LASTV)`), but `DLARF1L` scales
//! `C(1, 1)` unconditionally (`DSCAL` takes the literal `C` base address,
//! ignoring `firstv`/`lastv` entirely — verified by reading `dlarf1l.f`
//! itself, not inferred). For `n = 1` these coincide (`lastv` is forced to
//! `1`), so the discrepancy only shows up when `n > 1` and every entry of `v`
//! before the last is exactly zero — an adversarial case, not something
//! ordinary random test data hits, which is presumably why it's still in the
//! reference. Bit-exactness means reproducing it, not "fixing" it: the
//! kernel takes an injected `right_trivial_uses_lastv_col` flag, `false` only
//! for `dlarf1l` (identical for `side = Left`, where `firstv == lastv` makes
//! the reference's own two spellings the same address regardless).
//!
//! `C`'s scanned block and its single row/column are read (for `*GEMV`) and
//! then written (for `*GER`) through the same backing array, so — as in
//! [`crate::larf1f`] — the `*GEMV` read goes through a bounded, copied offset
//! view and the `*GER` write goes through copy-out/mutate/copy-back. This
//! function is part of the LAPACK library.

use fortran_array::prelude::*;

use crate::blas::gemv::{cgemv, dgemv, sgemv, zgemv};
use crate::blas::ger::{cgerc, dger, sger, zgerc};
use crate::error::Result;
use crate::ilalc::{ilaclc, iladlc, ilaslc, ilazlc};
use crate::ilalr::{ilaclr, iladlr, ilaslr, ilazlr};
use crate::options::{Side, Trans};

/// Real Single Precision implementation of `larf1l`
///
/// # Errors
///
/// See the module docs.
#[allow(clippy::too_many_arguments)]
pub fn slarf1l(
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
    larf1l(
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
        true,
    )
}

/// Real Double Precision implementation of `larf1l`
///
/// # Errors
///
/// See the module docs.
#[allow(clippy::too_many_arguments)]
pub fn dlarf1l(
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
    larf1l(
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
        false,
    )
}

/// Complex Single Precision implementation of `larf1l`
///
/// # Errors
///
/// See the module docs.
#[allow(clippy::too_many_arguments)]
pub fn clarf1l(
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
    larf1l(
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
        true,
    )
}

/// Complex Double Precision implementation of `larf1l`
///
/// # Errors
///
/// See the module docs.
#[allow(clippy::too_many_arguments)]
pub fn zlarf1l(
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
    larf1l(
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
        true,
    )
}

/// A read-only offset view into `data`, covering exactly `len` elements —
/// see `crate::larft_lvl2`'s identically-named helper for why the length is
/// bounded rather than "everything from `offset` to the end of `data`", and
/// why `offset` is clamped to `data.len()` rather than trusted.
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

/// A read-only offset view suitable for `gemv`'s matrix argument. See
/// `crate::larf1f`'s identically-named helper.
#[allow(clippy::cast_sign_loss)]
fn view2d<T: Number>(data: &[T], offset: usize, lda: usize, cols: i32) -> FortranArray<T> {
    let offset = offset.min(data.len());
    let cols = cols.max(0) as usize;
    let end = (offset + lda * cols).min(data.len());
    FortranArray::new(&data[offset..end], &[lda, cols.max(1)])
}

/// The mutable counterpart to [`view2d`]. See `crate::larf1f`'s identically-
/// named helper.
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
/// `ConjugateTranspose` for the complex ones; `gemv`/`ger` are the
/// precision-specific BLAS routines (`ger` conjugating its `y` operand for
/// the complex forms, i.e. `*GERC`); `right_trivial_uses_lastv_col` selects
/// which of the reference's two disagreeing spellings of the `side = Right`
/// trivial-branch column this precision uses (see the module note).
#[allow(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss
)]
fn larf1l<T: Scalar<Real = R> + Number + std::ops::Neg<Output = T>, R: RealScalar>(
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
    right_trivial_uses_lastv_col: bool,
) -> Result<()> {
    let zero = T::zero();
    let one = T::one();
    let apply_left = side == Side::Left;
    let ldcu = ldc.unsigned_abs() as usize;
    let incvu = incv.unsigned_abs() as usize;

    let mut firstv = 1;
    let mut lastv = 0;
    let mut lastc = 0;
    let mut i = 1;

    if tau != zero {
        lastv = if apply_left { m } else { n };
        i = if incv > 0 { 1 } else { 1 - (lastv - 1) * incv };
        while lastv > firstv && v[i] == zero {
            firstv += 1;
            i += incv;
        }
        lastc = if apply_left {
            ilalc(lastv, n, c, ldc)
        } else {
            ilalr(m, lastv, c, ldc)
        };
        if incv < 0 {
            i = 1 - incv;
        }
    }

    if lastc == 0 {
        return Ok(());
    }

    if lastv <= 0 {
        return Ok(());
    }

    let lastcu = lastc as usize;
    let span = lastv - firstv;

    if apply_left {
        if lastv == firstv {
            // C(firstv,1:lastc) := (1 - tau) * C(firstv,1:lastc)
            let alpha = one - tau;
            let mut idx = (firstv - 1) as usize;
            let c_data = c.get_data_mut();
            for _ in 0..lastcu {
                c_data[idx] = alpha * c_data[idx];
                idx += ldcu;
            }
        } else {
            let voff = (i - 1).unsigned_abs() as usize;
            let v_i = view(v.get_data(), voff, strided_len(span, incvu));

            // w(1:lastc) := C(firstv:lastv-1,1:lastc)^{T/H} * v(firstv:lastv-1)
            let a = view2d(c.get_data(), (firstv - 1) as usize, ldcu, lastc);
            gemv(trans, span, lastc, one, &a, ldc, &v_i, incv, zero, work, 1)?;

            // w(1:lastc) += conj(C(lastv,1:lastc))
            let lastv_off = (lastv - 1) as usize;
            {
                let c_data = c.get_data();
                let w_data = work.get_data_mut();
                for (w_j, c_lj) in w_data
                    .iter_mut()
                    .zip(c_data[lastv_off..].iter().step_by(ldcu.max(1)))
                    .take(lastcu)
                {
                    *w_j += c_lj.conjugate();
                }
            }

            // C(lastv,1:lastc) := C(...) - tau * conj(w(1:lastc))
            {
                let w_data = work.get_data();
                let c_data = c.get_data_mut();
                for (c_lj, w_j) in c_data[lastv_off..]
                    .iter_mut()
                    .step_by(ldcu.max(1))
                    .zip(w_data)
                    .take(lastcu)
                {
                    *c_lj -= tau * w_j.conjugate();
                }
            }

            // C(firstv:lastv-1,1:lastc) -= tau * v(firstv:lastv-1) * w(1:lastc)^H
            with_slice_mut2d(c.get_data_mut(), (firstv - 1) as usize, ldcu, lastc, |a| {
                ger(span, lastc, -tau, &v_i, incv, work, 1, a, ldc)
            })?;
        }
    } else if lastv == firstv {
        // C(1:lastc,lastv) := (1 - tau) * C(1:lastc,lastv); DLARF1L uses
        // C(1:lastc,1) instead — see the module note.
        let alpha = one - tau;
        let col_off = if right_trivial_uses_lastv_col {
            (lastv - 1) as usize * ldcu
        } else {
            0
        };
        let c_data = c.get_data_mut();
        for c_j1 in c_data[col_off..].iter_mut().take(lastcu) {
            *c_j1 = alpha * *c_j1;
        }
    } else {
        let voff = (i - 1).unsigned_abs() as usize;
        let v_i = view(v.get_data(), voff, strided_len(span, incvu));

        // w(1:lastc) := C(1:lastc,firstv:lastv-1) * v(firstv:lastv-1)
        let a = view2d(c.get_data(), (firstv - 1) as usize * ldcu, ldcu, span);
        gemv(
            Trans::NoTranspose,
            lastc,
            span,
            one,
            &a,
            ldc,
            &v_i,
            incv,
            zero,
            work,
            1,
        )?;

        // w(1:lastc) += C(1:lastc,lastv)
        let lastv_off = (lastv - 1) as usize * ldcu;
        {
            let c_data = c.get_data();
            let w_data = work.get_data_mut();
            for (w_j, c_j1) in w_data.iter_mut().zip(&c_data[lastv_off..]).take(lastcu) {
                *w_j += one * *c_j1;
            }
        }

        // C(1:lastc,lastv) := C(...) - tau * w(1:lastc)
        {
            let w_data = work.get_data();
            let c_data = c.get_data_mut();
            for (c_j1, w_j) in c_data[lastv_off..].iter_mut().zip(w_data).take(lastcu) {
                *c_j1 += (-tau) * *w_j;
            }
        }

        // C(1:lastc,firstv:lastv-1) -= tau * w(1:lastc) * v(firstv:lastv-1)^H
        with_slice_mut2d(
            c.get_data_mut(),
            (firstv - 1) as usize * ldcu,
            ldcu,
            span,
            |a| ger(lastc, span, -tau, work, 1, &v_i, incv, a, ldc),
        )?;
    }
    Ok(())
}
