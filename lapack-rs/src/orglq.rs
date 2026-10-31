//! Generates an orthogonal/unitary matrix `Q` from an LQ factorization,
//! blocked.
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! Generates an `m` by `n` matrix `Q` with orthonormal rows, defined as the
//! first `m` rows of `H(k) ... H(2) H(1)`, as returned by [`crate::gelqf`] —
//! the same result [`crate::orgl2`] computes, but blocked: the trailing
//! (already-formed) part of `Q` is updated one whole block reflector at a
//! time (`larft` + `larfb`) instead of one elementary reflector at a time.
//!
//! The real forms are named `*ORGLQ` (orthogonal); the complex forms are
//! named `*UNGLQ` (unitary) — the same name-root split [`crate::org2r`]
//! already documents, so this crate exports `sorglq`/`dorglq`/`cunglq`/
//! `zunglq` rather than `?orglq`.
//!
//! # Arguments
//! - `m`, `n`, `k`: As [`crate::orgl2`].
//! - `a`: As `orgl2` — reflector vectors in, `Q` out.
//! - `lda`: Leading dimension of `a`, `>= max(1, m)`.
//! - `tau`: As `orgl2`.
//! - `work`: Scratch. Its length feeds the same blocksize-reduction formula
//!   the reference's `LWORK` argument drives, exactly as [`crate::orgqr`]'s
//!   `work` does.
//!
//! # Errors
//! Validates `m`, `n`, `k`, `lda`, in the same argument-position order as
//! the reference, and forwards whatever `orgl2`/`larft`/`larfb` report for
//! internal values the checks above already rule out going invalid.
//!
//! # Note
//! Same panel/trailing-update structure as [`crate::orgqr`], transposed to
//! rows: the unblocked kernel first forms the *last* `m - kk` rows of `Q`
//! directly, then the blocked loop walks backward, each step forming one
//! panel's rows via `orgl2` and propagating that block reflector's effect
//! onto the already-formed, lower rows via `larft`/`larfb` — but `larfb` is
//! called with `Side::Right` here (`orgqr`'s blocked step uses `Side::Left`),
//! since `H` needs to hit the *columns* of the not-yet-formed rows from the
//! right for a `Storev::Rowwise` reflector set, the mirror of `orgqr`'s
//! `Storev::Columnwise` left-multiply. Unlike `orgqr` (which always calls
//! `*LARFB` with `'No transpose'`, regardless of precision — see that
//! module's Note), `orglq`/`unglq` here calls it with `'Transpose'` for real
//! precisions and `'Conjugate transpose'` for complex: forming `Q`'s rows
//! from `H(k)...H(1)` genuinely needs `Hᵀ`/`Hᴴ` applied to the trailing rows
//! from the right, not `H` itself, so the `trans` argument this crate
//! threads through every other `*larfb` call in this family is *not* a
//! constant here — confirmed directly from `dorglq.f`/`zunglq.f` rather than
//! assumed from `orgqr`'s precedent. The zeroed region after each block is
//! correspondingly transposed too: `orgqr` zeroes the *rows above* each
//! block of columns; here it zeroes the *columns before* each block of rows.
//! This function is part of the LAPACK library.

use fortran_array::prelude::*;

use crate::error::{LapackError, Result};
use crate::helpers::set_work1;
use crate::ilaenv::ilaenv;
use crate::larfb::{clarfb, dlarfb, slarfb, zlarfb};
use crate::larft::{clarft, dlarft, slarft, zlarft};
use crate::larft_lvl2::{view, view2d};
use crate::options::{Direct, Side, Storev, Trans};
use crate::orgl2::{cungl2, dorgl2, sorgl2, zungl2};

/// A precision-specific `orgl2`/`ungl2`.
type Orgl2<T> = fn(
    i32,
    i32,
    i32,
    &mut FortranArray<T>,
    i32,
    &FortranArray<T>,
    &mut FortranArray<T>,
) -> Result<()>;
/// A precision-specific `larft`.
type Larft<T> = fn(
    Direct,
    Storev,
    i32,
    i32,
    &FortranArray<T>,
    i32,
    &FortranArray<T>,
    &mut FortranArray<T>,
    i32,
) -> Result<()>;
/// A precision-specific `larfb`.
#[allow(clippy::type_complexity)]
type Larfb<T> = fn(
    Side,
    Trans,
    Direct,
    Storev,
    i32,
    i32,
    i32,
    &FortranArray<T>,
    i32,
    &FortranArray<T>,
    i32,
    &mut FortranArray<T>,
    i32,
    &mut FortranArray<T>,
    i32,
) -> Result<()>;

/// Real Single Precision implementation of `orglq`
///
/// # Errors
///
/// See the module docs.
pub fn sorglq(
    m: i32,
    n: i32,
    k: i32,
    a: &mut FortranArray<f32>,
    lda: i32,
    tau: &FortranArray<f32>,
    work: &mut FortranArray<f32>,
) -> Result<()> {
    orglq(
        m,
        n,
        k,
        a,
        lda,
        tau,
        work,
        "SORGLQ",
        Trans::Transpose,
        sorgl2,
        slarft,
        slarfb,
    )
}

/// The workspace `sorglq` performs best with — `M * NB`, the same value the
/// reference's `LWORK = -1` query would have reported.
#[must_use]
pub fn sorglq_work_size(m: i32, n: i32, k: i32) -> i32 {
    orglq_work_size(m, n, k, "SORGLQ")
}

/// Real Double Precision implementation of `orglq`
///
/// # Errors
///
/// See the module docs.
pub fn dorglq(
    m: i32,
    n: i32,
    k: i32,
    a: &mut FortranArray<f64>,
    lda: i32,
    tau: &FortranArray<f64>,
    work: &mut FortranArray<f64>,
) -> Result<()> {
    orglq(
        m,
        n,
        k,
        a,
        lda,
        tau,
        work,
        "DORGLQ",
        Trans::Transpose,
        dorgl2,
        dlarft,
        dlarfb,
    )
}

/// The workspace `dorglq` performs best with — `M * NB`, the same value the
/// reference's `LWORK = -1` query would have reported.
#[must_use]
pub fn dorglq_work_size(m: i32, n: i32, k: i32) -> i32 {
    orglq_work_size(m, n, k, "DORGLQ")
}

/// Complex Single Precision implementation of `unglq`
///
/// # Errors
///
/// See the module docs.
pub fn cunglq(
    m: i32,
    n: i32,
    k: i32,
    a: &mut FortranArray<num_core::complex::Complex<f32>>,
    lda: i32,
    tau: &FortranArray<num_core::complex::Complex<f32>>,
    work: &mut FortranArray<num_core::complex::Complex<f32>>,
) -> Result<()> {
    orglq(
        m,
        n,
        k,
        a,
        lda,
        tau,
        work,
        "CUNGLQ",
        Trans::ConjugateTranspose,
        cungl2,
        clarft,
        clarfb,
    )
}

/// The workspace `cunglq` performs best with — `M * NB`, the same value the
/// reference's `LWORK = -1` query would have reported.
#[must_use]
pub fn cunglq_work_size(m: i32, n: i32, k: i32) -> i32 {
    orglq_work_size(m, n, k, "CUNGLQ")
}

/// Complex Double Precision implementation of `unglq`
///
/// # Errors
///
/// See the module docs.
pub fn zunglq(
    m: i32,
    n: i32,
    k: i32,
    a: &mut FortranArray<num_core::complex::Complex<f64>>,
    lda: i32,
    tau: &FortranArray<num_core::complex::Complex<f64>>,
    work: &mut FortranArray<num_core::complex::Complex<f64>>,
) -> Result<()> {
    orglq(
        m,
        n,
        k,
        a,
        lda,
        tau,
        work,
        "ZUNGLQ",
        Trans::ConjugateTranspose,
        zungl2,
        zlarft,
        zlarfb,
    )
}

/// The workspace `zunglq` performs best with — `M * NB`, the same value the
/// reference's `LWORK = -1` query would have reported.
#[must_use]
pub fn zunglq_work_size(m: i32, n: i32, k: i32) -> i32 {
    orglq_work_size(m, n, k, "ZUNGLQ")
}

/// Shared by all four `<p>orglq_work_size` functions.
#[allow(clippy::cast_sign_loss, clippy::cast_possible_truncation)]
fn orglq_work_size(m: i32, n: i32, k: i32, name: &str) -> i32 {
    if m <= 0 {
        return 1;
    }
    let nb = ilaenv(1, name, " ", m, n, k, -1);
    m.max(1) * nb
}

/// Generic kernel, shared by all four precisions. Operates on raw slices
/// (like [`crate::orgqr`]) since the panel loop repeatedly needs mutable
/// sub-block access to disjoint row ranges of the same backing `A`.
#[allow(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::cast_sign_loss,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap
)]
fn orglq<T: Scalar<Real = R> + Number, R: RealScalar>(
    m: i32,
    n: i32,
    k: i32,
    a: &mut FortranArray<T>,
    lda: i32,
    tau: &FortranArray<T>,
    work: &mut FortranArray<T>,
    name: &str,
    trans: Trans,
    orgl2: Orgl2<T>,
    larft: Larft<T>,
    larfb: Larfb<T>,
) -> Result<()> {
    if m < 0 {
        return Err(LapackError::invalid_argument(1, "M must be non-negative"));
    }
    if n < m {
        return Err(LapackError::invalid_argument(2, "N must be at least M"));
    }
    if k < 0 || k > m {
        return Err(LapackError::invalid_argument(3, "K must be in 0..=M"));
    }
    if lda < 1.max(m) {
        return Err(LapackError::invalid_argument(
            5,
            "LDA must be at least max(1, M)",
        ));
    }
    // WORK(1) = LWKOPT first, then 1 for an empty problem
    set_work1(work, m.max(1) * ilaenv(1, name, " ", m, n, k, -1));
    if m <= 0 {
        set_work1(work, 1);
        return Ok(());
    }

    let mu = m as usize;
    let nu = n as usize;
    let ku = k as usize;
    let ldau = lda as usize;
    let idx = |row: usize, col: usize| col * ldau + row;

    let mut nb = ilaenv(1, name, " ", m, n, k, -1);
    let mut nbmin = 2;
    let mut nx = 0;
    let lwork = work.get_data().len() as i32;
    let mut iws = m;

    if nb > 1 && (nb as usize) < ku {
        nx = 0.max(ilaenv(3, name, " ", m, n, k, -1));
        if (nx as usize) < ku {
            let ldwork = m;
            iws = ldwork * nb;
            if lwork < iws {
                nb = lwork / ldwork;
                nbmin = 2.max(ilaenv(2, name, " ", m, n, k, -1));
            }
        }
    }

    let (ki, kk) = if nb >= nbmin && (nb as usize) < ku && (nx as usize) < ku {
        let ki = ((ku - nx as usize - 1) / nb as usize) * nb as usize;
        let kk = ku.min(ki + nb as usize);
        // A(kk+1:m, 1:kk) := 0 (1-based); 0-based rows kk..mu, cols 0..kk.
        let a_data = a.get_data_mut();
        for col in 0..kk {
            for row in kk..mu {
                a_data[idx(row, col)] = T::zero();
            }
        }
        (ki, kk)
    } else {
        (0, 0)
    };

    // Form the last M-KK rows of Q directly, unblocked.
    if kk < mu {
        let tau_block = view(tau.get_data(), kk, ku - kk);
        let a_data = a.get_data_mut();
        with_slice_mut2d(a_data, idx(kk, kk), ldau, (nu - kk) as i32, |block| {
            orgl2(
                (mu - kk) as i32,
                (nu - kk) as i32,
                (ku - kk) as i32,
                block,
                lda,
                &tau_block,
                work,
            )
        })?;
    }

    if kk > 0 {
        // 1-based I = KI+1, KI+1-NB, ..., 1; 0-based i0 = I-1.
        let mut i0 = ki;
        loop {
            let ib = (nb as usize).min(ku - i0);

            if i0 + ib < mu {
                // Build this panel's triangular factor T, then apply H to
                // the already-formed rows below it.
                let a_data = a.get_data();
                let v = view2d(a_data, idx(i0, i0), ldau, (nu - i0) as i32);
                let tau_panel = view(tau.get_data(), i0, ib);
                let mut t = FortranArray::new(&vec![T::zero(); ib * ib], &[ib, ib]);
                larft(
                    Direct::Forward,
                    Storev::Rowwise,
                    (nu - i0) as i32,
                    ib as i32,
                    &v,
                    lda,
                    &tau_panel,
                    &mut t,
                    ib as i32,
                )?;

                let trailing_rows = mu - i0 - ib;
                let mut fb_work = FortranArray::new(
                    &vec![T::zero(); trailing_rows.max(1) * ib],
                    &[trailing_rows.max(1), ib],
                );
                let a_data = a.get_data_mut();
                with_slice_mut2d(a_data, idx(i0 + ib, i0), ldau, (nu - i0) as i32, |c| {
                    larfb(
                        Side::Right,
                        trans,
                        Direct::Forward,
                        Storev::Rowwise,
                        trailing_rows as i32,
                        (nu - i0) as i32,
                        ib as i32,
                        &v,
                        lda,
                        &t,
                        ib as i32,
                        c,
                        lda,
                        &mut fb_work,
                        trailing_rows.max(1) as i32,
                    )
                })?;
            }

            // Apply H to columns i0..n of the current block (forms this
            // panel's own rows as genuine Q rows, in place).
            let tau_block = view(tau.get_data(), i0, ib);
            let a_data = a.get_data_mut();
            with_slice_mut2d(a_data, idx(i0, i0), ldau, (nu - i0) as i32, |block| {
                orgl2(
                    ib as i32,
                    (nu - i0) as i32,
                    ib as i32,
                    block,
                    lda,
                    &tau_block,
                    work,
                )
            })?;

            // Columns 0..i0 of the current block's rows are zero (Q's
            // leading columns, before the reflector's own block-triangular
            // structure).
            let a_data = a.get_data_mut();
            for col in 0..i0 {
                for row in i0..i0 + ib {
                    a_data[idx(row, col)] = T::zero();
                }
            }

            if i0 == 0 {
                break;
            }
            i0 -= nb as usize;
        }
    }

    set_work1(work, iws);
    Ok(())
}

/// Applies `f` to the `(ld, cols)`-shaped sub-block of `data` starting at
/// 0-based `offset`, through a copy, writing the result back afterward. See
/// [`crate::geqrf`]'s identically-named helper.
#[allow(clippy::cast_sign_loss)]
fn with_slice_mut2d<T: Number>(
    data: &mut [T],
    offset: usize,
    ld: usize,
    cols: i32,
    f: impl FnOnce(&mut FortranArray<T>) -> Result<()>,
) -> Result<()> {
    let offset = offset.min(data.len());
    let colsu = cols.max(0) as usize;
    let end = (offset + ld * colsu).min(data.len());
    let mut buf = FortranArray::new(&data[offset..end], &[ld, colsu.max(1)]);
    f(&mut buf)?;
    data[offset..end].copy_from_slice(buf.get_data());
    Ok(())
}
