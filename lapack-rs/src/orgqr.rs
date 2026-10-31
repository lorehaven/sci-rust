//! Generates an orthogonal/unitary matrix `Q` from a QR factorization,
//! blocked.
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! Generates an `m` by `n` matrix `Q` with orthonormal columns, defined as
//! the first `n` columns of `H(1) H(2) ... H(k)`, as returned by
//! [`crate::geqrf`] — the same result [`crate::org2r`] computes, but
//! blocked: the trailing (already-formed) part of `Q` is updated one whole
//! block reflector at a time (`larft` + `larfb`) instead of one elementary
//! reflector at a time.
//!
//! The real forms are named `*ORGQR` (orthogonal); the complex forms are
//! named `*UNGQR` (unitary) — the same name-root split [`crate::org2r`]
//! already documents, so this crate exports `sorgqr`/`dorgqr`/`cungqr`/
//! `zungqr` rather than `?orgqr`.
//!
//! # Arguments
//! - `m`, `n`, `k`: As [`crate::org2r`].
//! - `a`: As `org2r` — reflector vectors in, `Q` out.
//! - `lda`: Leading dimension of `a`, `>= max(1, m)`.
//! - `tau`: As `org2r`.
//! - `work`: Scratch. Its length feeds the same blocksize-reduction formula
//!   the reference's `LWORK` argument drives, exactly as [`crate::geqrf`]'s
//!   `work` does (see that module's Note).
//!
//! # Errors
//! Validates `m`, `n`, `k`, `lda`, in the same argument-position order as
//! the reference, and forwards whatever `org2r`/`larft`/`larfb` report for
//! internal values the checks above already rule out going invalid.
//!
//! # Note
//! Unlike `geqrf`, the reference here processes panels in *reverse* column
//! order: the unblocked kernel first forms the *last* `n - kk` columns of
//! `Q` directly (`kk` is the largest multiple-of-`NB` prefix of `k` past the
//! `NX` crossover), then the blocked loop walks backward from that boundary
//! to column `1`, each step forming one panel's columns via `org2r` and
//! propagating that block reflector's effect onto the *already-formed*,
//! more-rightward columns via `larft`/`larfb` — the mirror image of
//! `geqrf`'s forward panel-then-trailing-update sweep, since here the
//! "trailing" part (in reflector order) is already done before each step
//! starts, not built by it. `*LARFB` is always called with `'No transpose'`
//! (`'N'`) regardless of precision here — unlike `geqrf`'s trailing update,
//! which needs `Qᴴ` for complex to compute a residual, `orgqr`/`ungqr` only
//! ever *applies* `H` forward to build `Q` itself, for every precision.
//! `ILAENV`'s `N3` argument is `K` here (`ILAENV(ispec, name, ' ', M, N, K,
//! -1)`), not `-1` as `geqrf` passes (`geqrf` has no `K` to give it) — easy
//! to miss copying this module from `geqrf`'s, so read the reference's own
//! `ILAENV` call sites rather than assuming they match. This function is
//! part of the LAPACK library.

use fortran_array::prelude::*;

use crate::error::{LapackError, Result};
use crate::helpers::set_work1;
use crate::ilaenv::ilaenv;
use crate::larfb::{clarfb, dlarfb, slarfb, zlarfb};
use crate::larft::{clarft, dlarft, slarft, zlarft};
use crate::larft_lvl2::{view, view2d};
use crate::options::{Direct, Side, Storev, Trans};
use crate::org2r::{cung2r, dorg2r, sorg2r, zung2r};

/// A precision-specific `org2r`/`ung2r`.
type Org2r<T> = fn(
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

/// Real Single Precision implementation of `orgqr`
///
/// # Errors
///
/// See the module docs.
pub fn sorgqr(
    m: i32,
    n: i32,
    k: i32,
    a: &mut FortranArray<f32>,
    lda: i32,
    tau: &FortranArray<f32>,
    work: &mut FortranArray<f32>,
) -> Result<()> {
    orgqr(m, n, k, a, lda, tau, work, "SORGQR", sorg2r, slarft, slarfb)
}

/// The workspace `sorgqr` performs best with — `N * NB`, the same value the
/// reference's `LWORK = -1` query would have reported.
#[must_use]
pub fn sorgqr_work_size(m: i32, n: i32, k: i32) -> i32 {
    orgqr_work_size(m, n, k, "SORGQR")
}

/// Real Double Precision implementation of `orgqr`
///
/// # Errors
///
/// See the module docs.
pub fn dorgqr(
    m: i32,
    n: i32,
    k: i32,
    a: &mut FortranArray<f64>,
    lda: i32,
    tau: &FortranArray<f64>,
    work: &mut FortranArray<f64>,
) -> Result<()> {
    orgqr(m, n, k, a, lda, tau, work, "DORGQR", dorg2r, dlarft, dlarfb)
}

/// The workspace `dorgqr` performs best with — `N * NB`, the same value the
/// reference's `LWORK = -1` query would have reported.
#[must_use]
pub fn dorgqr_work_size(m: i32, n: i32, k: i32) -> i32 {
    orgqr_work_size(m, n, k, "DORGQR")
}

/// Complex Single Precision implementation of `ungqr`
///
/// # Errors
///
/// See the module docs.
pub fn cungqr(
    m: i32,
    n: i32,
    k: i32,
    a: &mut FortranArray<num_core::complex::Complex<f32>>,
    lda: i32,
    tau: &FortranArray<num_core::complex::Complex<f32>>,
    work: &mut FortranArray<num_core::complex::Complex<f32>>,
) -> Result<()> {
    orgqr(m, n, k, a, lda, tau, work, "CUNGQR", cung2r, clarft, clarfb)
}

/// The workspace `cungqr` performs best with — `N * NB`, the same value the
/// reference's `LWORK = -1` query would have reported.
#[must_use]
pub fn cungqr_work_size(m: i32, n: i32, k: i32) -> i32 {
    orgqr_work_size(m, n, k, "CUNGQR")
}

/// Complex Double Precision implementation of `ungqr`
///
/// # Errors
///
/// See the module docs.
pub fn zungqr(
    m: i32,
    n: i32,
    k: i32,
    a: &mut FortranArray<num_core::complex::Complex<f64>>,
    lda: i32,
    tau: &FortranArray<num_core::complex::Complex<f64>>,
    work: &mut FortranArray<num_core::complex::Complex<f64>>,
) -> Result<()> {
    orgqr(m, n, k, a, lda, tau, work, "ZUNGQR", zung2r, zlarft, zlarfb)
}

/// The workspace `zungqr` performs best with — `N * NB`, the same value the
/// reference's `LWORK = -1` query would have reported.
#[must_use]
pub fn zungqr_work_size(m: i32, n: i32, k: i32) -> i32 {
    orgqr_work_size(m, n, k, "ZUNGQR")
}

/// Shared by all four `<p>orgqr_work_size` functions.
#[allow(clippy::cast_sign_loss, clippy::cast_possible_truncation)]
fn orgqr_work_size(m: i32, n: i32, k: i32, name: &str) -> i32 {
    if n <= 0 {
        return 1;
    }
    let nb = ilaenv(1, name, " ", m, n, k, -1);
    n.max(1) * nb
}

/// Generic kernel, shared by all four precisions. Operates on raw slices
/// (like [`crate::geqrf`]) since the panel loop repeatedly needs mutable
/// sub-block access to disjoint column ranges of the same backing `A`.
#[allow(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::cast_sign_loss,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap
)]
fn orgqr<T: Scalar<Real = R> + Number, R: RealScalar>(
    m: i32,
    n: i32,
    k: i32,
    a: &mut FortranArray<T>,
    lda: i32,
    tau: &FortranArray<T>,
    work: &mut FortranArray<T>,
    name: &str,
    org2r: Org2r<T>,
    larft: Larft<T>,
    larfb: Larfb<T>,
) -> Result<()> {
    if m < 0 {
        return Err(LapackError::invalid_argument(1, "M must be non-negative"));
    }
    if n < 0 || n > m {
        return Err(LapackError::invalid_argument(2, "N must be in 0..=M"));
    }
    if k < 0 || k > n {
        return Err(LapackError::invalid_argument(3, "K must be in 0..=N"));
    }
    if lda < 1.max(m) {
        return Err(LapackError::invalid_argument(
            5,
            "LDA must be at least max(1, M)",
        ));
    }
    // WORK(1) = LWKOPT first, then 1 for an empty problem
    set_work1(work, n.max(1) * ilaenv(1, name, " ", m, n, k, -1));
    if n <= 0 {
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
    let mut iws = n;

    if nb > 1 && (nb as usize) < ku {
        nx = 0.max(ilaenv(3, name, " ", m, n, k, -1));
        if (nx as usize) < ku {
            let ldwork = n;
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
        // A(1:kk, kk+1:n) := 0 (1-based); 0-based rows 0..kk, cols kk..nu.
        let a_data = a.get_data_mut();
        for col in kk..nu {
            for row in 0..kk {
                a_data[idx(row, col)] = T::zero();
            }
        }
        (ki, kk)
    } else {
        (0, 0)
    };

    // Form the last N-KK columns of Q directly, unblocked.
    if kk < nu {
        let tau_block = view(tau.get_data(), kk, ku - kk);
        let a_data = a.get_data_mut();
        with_slice_mut2d(a_data, idx(kk, kk), ldau, (nu - kk) as i32, |block| {
            org2r(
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
        // 1-based I = KI+1, KI+1-NB, ..., 1 (KI is a multiple of NB by
        // construction, so this always lands exactly on 1); 0-based
        // i0 = I-1 = KI, KI-NB, ..., 0. A `while`-style countdown rather
        // than a `Range`, since `usize` has no `step_by().rev()` support.
        let mut i0 = ki;
        loop {
            let ib = (nb as usize).min(ku - i0);

            if i0 + ib < nu {
                // Build this panel's triangular factor T, then apply H to
                // the already-formed columns to its right.
                let a_data = a.get_data();
                let v = view2d(a_data, idx(i0, i0), ldau, ib as i32);
                let tau_panel = view(tau.get_data(), i0, ib);
                let mut t = FortranArray::new(&vec![T::zero(); ib * ib], &[ib, ib]);
                larft(
                    Direct::Forward,
                    Storev::Columnwise,
                    (mu - i0) as i32,
                    ib as i32,
                    &v,
                    lda,
                    &tau_panel,
                    &mut t,
                    ib as i32,
                )?;

                let trailing_cols = nu - i0 - ib;
                let mut fb_work =
                    FortranArray::new(&vec![T::zero(); trailing_cols * ib], &[trailing_cols, ib]);
                let a_data = a.get_data_mut();
                with_slice_mut2d(a_data, idx(i0, i0 + ib), ldau, trailing_cols as i32, |c| {
                    larfb(
                        Side::Left,
                        Trans::NoTranspose,
                        Direct::Forward,
                        Storev::Columnwise,
                        (mu - i0) as i32,
                        trailing_cols as i32,
                        ib as i32,
                        &v,
                        lda,
                        &t,
                        ib as i32,
                        c,
                        lda,
                        &mut fb_work,
                        trailing_cols as i32,
                    )
                })?;
            }

            // Apply H to rows i0..m of the current block (forms this
            // panel's own columns as genuine Q columns, in place).
            let tau_block = view(tau.get_data(), i0, ib);
            let a_data = a.get_data_mut();
            with_slice_mut2d(a_data, idx(i0, i0), ldau, ib as i32, |block| {
                org2r(
                    (mu - i0) as i32,
                    ib as i32,
                    ib as i32,
                    block,
                    lda,
                    &tau_block,
                    work,
                )
            })?;

            // Rows 0..i0 of the current block are zero (Q's leading rows,
            // above the reflector's own block-triangular structure).
            let a_data = a.get_data_mut();
            for col in i0..i0 + ib {
                for row in 0..i0 {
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
