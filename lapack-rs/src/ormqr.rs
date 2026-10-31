//! Applies the orthogonal/unitary `Q` (or its transpose/conjugate-transpose)
//! from a QR factorization to a general matrix, blocked.
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! Overwrites the `m` by `n` matrix `C` with `Q*C`, `Qᵀ*C`/`Qᴴ*C`, `C*Q`, or
//! `C*Qᵀ`/`C*Qᴴ`, as returned by [`crate::geqrf`] — the same result
//! [`crate::orm2r`] computes, but blocked: reflectors are applied one whole
//! block (`larft` + `larfb`) at a time instead of one at a time.
//!
//! The real forms are named `*ORMQR` (orthogonal); the complex forms are
//! named `*UNMQR` (unitary) — the same name-root split [`crate::org2r`]/
//! [`crate::orm2r`] already document, so this crate exports `sormqr`/
//! `dormqr`/`cunmqr`/`zunmqr` rather than `?ormqr`.
//!
//! # Arguments
//! As [`crate::orm2r`], plus `work`, whose length feeds the reference's
//! `LWORK`-driven blocksize reduction the same way [`crate::geqrf`]'s does.
//!
//! # Errors
//! Validates `trans`, `m`, `n`, `k`, `lda`, `ldc`, in the same
//! argument-position order as [`crate::orm2r`] (this routine's reference
//! adds only `WORK`/`LWORK` before `INFO`, so every other argument keeps
//! the same 1-based position).
//!
//! # Note
//! Unlike [`crate::orgqr`], this routine's block loop walks forward or
//! backward using *exactly* `orm2r`'s own condition (`(left && !notran) ||
//! (!left && notran)` forward, otherwise backward) — both routines apply
//! the *same* `k` reflectors in the *same* order for a given `side`/`trans`,
//! the unblocked one reflector at a time and this one a whole block at a
//! time, so there is no "which direction does forming vs. applying prefer"
//! divergence the way `orgqr` has relative to `geqrf`. `T`'s order is
//! always `NQ - I + 1` (`NQ = M` for `Left`, `N` for `Right`) — not
//! `M - I + 1`/`N - I + 1` conditionally — since it depends on `V`'s row
//! extent (`Q`'s own order), not on which side of `C` gets multiplied.
//! `*LARFB` receives the caller's actual `trans` unchanged (unlike
//! `orgqr`'s block loop, which always applies plain `H` forward to build
//! `Q` itself): `ormqr`/`unmqr` need to apply `Q` *or* `Qᵀ`/`Qᴴ`, so
//! `*LARFT`/`*LARFB`'s own internal `trans`-awareness does that work,
//! exactly as `orm2r`'s per-reflector application does via `larf1f`'s
//! `trans`. `ILAENV`'s `OPTS` argument is `SIDE // TRANS` here (both
//! characters concatenated), not `" "` as `geqrf`/`orgqr` pass — read from
//! the reference rather than assumed, though this crate's `ilaenv` doesn't
//! currently branch on `OPTS` for the `ISPEC`s this family queries, so it
//! has no bit-level effect yet; passed through anyway to stay faithful to
//! the actual call site. The reference also caps `NB` at a fixed `NBMAX =
//! 64` (`NB = MIN(NBMAX, ILAENV(...))`) that `geqrf`/`orgqr` don't have —
//! easy to miss, reproduced here. This function is part of the LAPACK
//! library.

use fortran_array::prelude::*;

use crate::error::{LapackError, Result};
use crate::helpers::set_work1;
use crate::ilaenv::ilaenv;
use crate::larfb::{clarfb, dlarfb, slarfb, zlarfb};
use crate::larft::{clarft, dlarft, slarft, zlarft};
use crate::larft_lvl2::{view, view2d};
use crate::options::{Direct, Side, Storev, Trans};
use crate::orm2r::{cunm2r, dorm2r, sorm2r, zunm2r};

/// A precision-specific `orm2r`/`unm2r`.
#[allow(clippy::type_complexity)]
type Orm2r<T> = fn(
    Side,
    Trans,
    i32,
    i32,
    i32,
    &FortranArray<T>,
    i32,
    &FortranArray<T>,
    &mut FortranArray<T>,
    i32,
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

/// Real Single Precision implementation of `ormqr`
///
/// # Errors
///
/// See the module docs.
#[allow(clippy::too_many_arguments)]
pub fn sormqr(
    side: Side,
    trans: Trans,
    m: i32,
    n: i32,
    k: i32,
    a: &FortranArray<f32>,
    lda: i32,
    tau: &FortranArray<f32>,
    c: &mut FortranArray<f32>,
    ldc: i32,
    work: &mut FortranArray<f32>,
) -> Result<()> {
    if trans == Trans::ConjugateTranspose {
        return Err(LapackError::invalid_argument(
            2,
            "TRANS must be N or T for real ORMQR",
        ));
    }
    ormqr(
        side, trans, m, n, k, a, lda, tau, c, ldc, work, "SORMQR", sorm2r, slarft, slarfb,
    )
}

/// Real Double Precision implementation of `ormqr`
///
/// # Errors
///
/// See the module docs.
#[allow(clippy::too_many_arguments)]
pub fn dormqr(
    side: Side,
    trans: Trans,
    m: i32,
    n: i32,
    k: i32,
    a: &FortranArray<f64>,
    lda: i32,
    tau: &FortranArray<f64>,
    c: &mut FortranArray<f64>,
    ldc: i32,
    work: &mut FortranArray<f64>,
) -> Result<()> {
    if trans == Trans::ConjugateTranspose {
        return Err(LapackError::invalid_argument(
            2,
            "TRANS must be N or T for real DORMQR",
        ));
    }
    ormqr(
        side, trans, m, n, k, a, lda, tau, c, ldc, work, "DORMQR", dorm2r, dlarft, dlarfb,
    )
}

/// Complex Single Precision implementation of `unmqr`
///
/// # Errors
///
/// See the module docs.
#[allow(clippy::too_many_arguments)]
pub fn cunmqr(
    side: Side,
    trans: Trans,
    m: i32,
    n: i32,
    k: i32,
    a: &FortranArray<num_core::complex::Complex<f32>>,
    lda: i32,
    tau: &FortranArray<num_core::complex::Complex<f32>>,
    c: &mut FortranArray<num_core::complex::Complex<f32>>,
    ldc: i32,
    work: &mut FortranArray<num_core::complex::Complex<f32>>,
) -> Result<()> {
    if trans == Trans::Transpose {
        return Err(LapackError::invalid_argument(
            2,
            "TRANS must be N or C for complex CUNMQR",
        ));
    }
    ormqr(
        side, trans, m, n, k, a, lda, tau, c, ldc, work, "CUNMQR", cunm2r, clarft, clarfb,
    )
}

/// Complex Double Precision implementation of `unmqr`
///
/// # Errors
///
/// See the module docs.
#[allow(clippy::too_many_arguments)]
pub fn zunmqr(
    side: Side,
    trans: Trans,
    m: i32,
    n: i32,
    k: i32,
    a: &FortranArray<num_core::complex::Complex<f64>>,
    lda: i32,
    tau: &FortranArray<num_core::complex::Complex<f64>>,
    c: &mut FortranArray<num_core::complex::Complex<f64>>,
    ldc: i32,
    work: &mut FortranArray<num_core::complex::Complex<f64>>,
) -> Result<()> {
    if trans == Trans::Transpose {
        return Err(LapackError::invalid_argument(
            2,
            "TRANS must be N or C for complex ZUNMQR",
        ));
    }
    ormqr(
        side, trans, m, n, k, a, lda, tau, c, ldc, work, "ZUNMQR", zunm2r, zlarft, zlarfb,
    )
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

/// Generic kernel, shared by all four precisions.
#[allow(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::cast_sign_loss,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap
)]
fn ormqr<T: Scalar<Real = R> + Number, R: RealScalar>(
    side: Side,
    trans: Trans,
    m: i32,
    n: i32,
    k: i32,
    a: &FortranArray<T>,
    lda: i32,
    tau: &FortranArray<T>,
    c: &mut FortranArray<T>,
    ldc: i32,
    work: &mut FortranArray<T>,
    name: &str,
    orm2r: Orm2r<T>,
    larft: Larft<T>,
    larfb: Larfb<T>,
) -> Result<()> {
    let left = side == Side::Left;
    let notran = trans == Trans::NoTranspose;
    let nq = if left { m } else { n };

    if m < 0 {
        return Err(LapackError::invalid_argument(3, "M must be non-negative"));
    }
    if n < 0 {
        return Err(LapackError::invalid_argument(4, "N must be non-negative"));
    }
    if k < 0 || k > nq {
        return Err(LapackError::invalid_argument(5, "K must be in 0..=NQ"));
    }
    if lda < 1.max(nq) {
        return Err(LapackError::invalid_argument(
            7,
            "LDA must be at least max(1, NQ)",
        ));
    }
    if ldc < 1.max(m) {
        return Err(LapackError::invalid_argument(
            10,
            "LDC must be at least max(1, M)",
        ));
    }
    if m == 0 || n == 0 || k == 0 {
        set_work1(work, 1);
        return Ok(());
    }

    let mu = m as usize;
    let nu = n as usize;
    let ku = k as usize;
    let ldau = lda as usize;
    let ldcu = ldc as usize;
    let a_data = a.get_data();
    let vidx = |row: usize, col: usize| col * ldau + row;
    let cidx = |row: usize, col: usize| col * ldcu + row;

    let opts = format!("{}{}", side.to_char(), trans.to_char());
    let mut nb = 64.min(ilaenv(1, name, &opts, m, n, k, -1));
    let mut nbmin = 2;
    let lwork = work.get_data().len() as i32;
    let nw = if left { n.max(1) } else { m.max(1) };
    let ldt = 65; // NBMAX + 1, the reference's fixed T padding -- storage layout only.
    let lwkopt = nw * nb + ldt * nb;

    if nb > 1 && (nb as usize) < ku && lwork < lwkopt {
        nb = lwork / (nw + ldt);
        nbmin = 2.max(ilaenv(2, name, &opts, m, n, k, -1));
    }

    if nb < nbmin || (nb as usize) >= ku {
        // Unblocked fallback.
        orm2r(side, trans, m, n, k, a, lda, tau, c, ldc, work)?;
        set_work1(work, lwkopt);
        return Ok(());
    }

    let nbu = nb as usize;
    // `Q = H(1)...H(k)`, so applying `Q` (or, for real types, `Qᵀ` too,
    // since each `H(i)` is its own transpose) from the left needs the
    // reflectors in forward order; applying `Qᵀ`/`Qᴴ` from the left, or `Q`
    // from the right, needs them reversed -- the same condition `orm2r`
    // uses, since both apply the same `k` reflectors in the same order.
    let forward = (left && !notran) || (!left && notran);

    let mut i0 = if forward { 0 } else { ((ku - 1) / nbu) * nbu };
    loop {
        let ib = nbu.min(ku - i0);

        let v = view2d(a_data, vidx(i0, i0), ldau, ib as i32);
        let tau_panel = view(tau.get_data(), i0, ib);
        let mut t = FortranArray::new(&vec![T::zero(); ib * ib], &[ib, ib]);
        larft(
            Direct::Forward,
            Storev::Columnwise,
            (nq as usize - i0) as i32,
            ib as i32,
            &v,
            lda,
            &tau_panel,
            &mut t,
            ib as i32,
        )?;

        let (mi, ni, ic, jc) = if left {
            (mu - i0, nu, i0, 0)
        } else {
            (mu, nu - i0, 0, i0)
        };

        let ldwork = nw as usize;
        let mut fb_work = FortranArray::new(&vec![T::zero(); ldwork * ib], &[ldwork, ib]);
        with_slice_mut2d(c.get_data_mut(), cidx(ic, jc), ldcu, ni as i32, |cblk| {
            larfb(
                side,
                trans,
                Direct::Forward,
                Storev::Columnwise,
                mi as i32,
                ni as i32,
                ib as i32,
                &v,
                lda,
                &t,
                ib as i32,
                cblk,
                ldc,
                &mut fb_work,
                ldwork as i32,
            )
        })?;

        if forward {
            if i0 + nbu >= ku {
                break;
            }
            i0 += nbu;
        } else {
            if i0 == 0 {
                break;
            }
            i0 -= nbu;
        }
    }
    set_work1(work, lwkopt);
    Ok(())
}
