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
//! In the `side = Right`, `firstv == lastv` case (single column, `v`
//! all-implicit-one) the reflector touches column `lastv` of `C`, and every
//! precision now scales exactly that column. Older revisions of `DLARF1L`
//! scaled `C(1, 1)` instead (`DSCAL` on the literal `C` base address); that
//! was fixed upstream, so the kernel's `right_trivial_uses_lastv_col` flag is
//! `true` for all four wrappers and kept only for the record.
//!
//! `C`'s scanned block and its single row/column are read (for `*GEMV`) and
//! then written (for `*GER`) through the same backing array, so — as in
//! [`crate::larf1f`] — the `*GEMV` read goes through a bounded, copied offset
//! view and the `*GER` write goes through copy-out/mutate/copy-back. This
//! function is part of the LAPACK library.

use fortran_array::prelude::*;

use crate::blas::gemv::gemv_s;
use crate::blas::ger::ger_s;
use crate::error::Result;
use crate::ilalc::ilalc_s;
use crate::ilalr::ilalr_s;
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
        Trans::Transpose,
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
        Trans::Transpose,
        true,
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
    v: &FortranArray<num_core::complex::Complex<f32>>,
    incv: i32,
    tau: num_core::complex::Complex<f32>,
    c: &mut FortranArray<num_core::complex::Complex<f32>>,
    ldc: i32,
    work: &mut FortranArray<num_core::complex::Complex<f32>>,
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
        Trans::ConjugateTranspose,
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
    v: &FortranArray<num_core::complex::Complex<f64>>,
    incv: i32,
    tau: num_core::complex::Complex<f64>,
    c: &mut FortranArray<num_core::complex::Complex<f64>>,
    ldc: i32,
    work: &mut FortranArray<num_core::complex::Complex<f64>>,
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
        Trans::ConjugateTranspose,
        true,
    )
}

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
    trans: Trans,
    right_trivial_uses_lastv_col: bool,
) -> Result<()> {
    larf1l_s(
        side,
        m,
        n,
        v.get_data(),
        0,
        incv,
        tau,
        c.get_data_mut(),
        0,
        ldc,
        work.get_data_mut(),
        trans,
        right_trivial_uses_lastv_col,
    )
}

/// Slice-level core: `v(1)`, `C(1,1)` are `v[vo]`, `c[co]`; `work` starts at 0.
#[allow(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss
)]
pub(crate) fn larf1l_s<T: Scalar<Real = R> + Number, R: RealScalar>(
    side: Side,
    m: i32,
    n: i32,
    v: &[T],
    vo: usize,
    incv: i32,
    tau: T,
    c: &mut [T],
    co: usize,
    ldc: i32,
    work: &mut [T],
    trans: Trans,
    right_trivial_uses_lastv_col: bool,
) -> Result<()> {
    let zero = T::zero();
    let one = T::one();
    // `tau != 0` past the early exit, so `0 - tau` is exactly `-tau`
    let ntau = zero - tau;
    let apply_left = side == Side::Left;
    // the complex forms use GERC (conjugated y)
    let conj = trans == Trans::ConjugateTranspose;
    let ldcu = ldc.unsigned_abs() as usize;

    let mut firstv = 1;
    let mut lastv = 0;
    let mut lastc = 0;
    let mut i = 1;

    if tau != zero {
        lastv = if apply_left { m } else { n };
        i = if incv > 0 { 1 } else { 1 - (lastv - 1) * incv };
        while lastv > firstv && v[vo + (i - 1) as usize] == zero {
            firstv += 1;
            i += incv;
        }
        lastc = if apply_left {
            ilalc_s(lastv, n, c, co, ldc)
        } else {
            ilalr_s(m, lastv, c, co, ldc)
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
    let voff = vo + (i - 1).unsigned_abs() as usize;

    if apply_left {
        if lastv == firstv {
            // C(firstv,1:lastc) := (1 - tau) * C(firstv,1:lastc)
            let alpha = one - tau;
            let mut idx = co + (firstv - 1) as usize;
            for _ in 0..lastcu {
                c[idx] = alpha * c[idx];
                idx += ldcu;
            }
        } else {
            // w(1:lastc) := C(firstv:lastv-1,1:lastc)^{T/H} * v(firstv:lastv-1)
            gemv_s(
                trans,
                span,
                lastc,
                one,
                &*c,
                co + (firstv - 1) as usize,
                ldc,
                v,
                voff,
                incv,
                zero,
                &mut *work,
                0,
                1,
            )?;

            // w(1:lastc) += conj(C(lastv,1:lastc))
            let lastv_off = co + (lastv - 1) as usize;
            for (w_j, c_lj) in work
                .iter_mut()
                .zip(c[lastv_off..].iter().step_by(ldcu.max(1)))
                .take(lastcu)
            {
                *w_j += c_lj.conjugate();
            }

            // C(lastv,1:lastc) := C(...) - tau * conj(w(1:lastc))
            for (c_lj, w_j) in c[lastv_off..]
                .iter_mut()
                .step_by(ldcu.max(1))
                .zip(&*work)
                .take(lastcu)
            {
                *c_lj -= tau * w_j.conjugate();
            }

            // C(firstv:lastv-1,1:lastc) -= tau * v(firstv:lastv-1) * w(1:lastc)^H
            ger_s(
                conj,
                span,
                lastc,
                ntau,
                v,
                voff,
                incv,
                &*work,
                0,
                1,
                c,
                co + (firstv - 1) as usize,
                ldc,
            )?;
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
        for c_j1 in c[co + col_off..].iter_mut().take(lastcu) {
            *c_j1 = alpha * *c_j1;
        }
    } else {
        // w(1:lastc) := C(1:lastc,firstv:lastv-1) * v(firstv:lastv-1)
        gemv_s(
            Trans::NoTranspose,
            lastc,
            span,
            one,
            &*c,
            co + (firstv - 1) as usize * ldcu,
            ldc,
            v,
            voff,
            incv,
            zero,
            &mut *work,
            0,
            1,
        )?;

        // w(1:lastc) += C(1:lastc,lastv)
        let lastv_off = co + (lastv - 1) as usize * ldcu;
        for (w_j, c_j1) in work.iter_mut().zip(&c[lastv_off..]).take(lastcu) {
            *w_j += one * *c_j1;
        }

        // C(1:lastc,lastv) := C(...) - tau * w(1:lastc)
        for (c_j1, w_j) in c[lastv_off..].iter_mut().zip(&*work).take(lastcu) {
            *c_j1 += ntau * *w_j;
        }

        // C(1:lastc,firstv:lastv-1) -= tau * w(1:lastc) * v(firstv:lastv-1)^H
        ger_s(
            conj,
            lastc,
            span,
            ntau,
            &*work,
            0,
            1,
            v,
            voff,
            incv,
            c,
            co + (firstv - 1) as usize * ldcu,
            ldc,
        )?;
    }
    Ok(())
}
