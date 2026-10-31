//! Computes the QR factorization of a general matrix, blocked.
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! `geqrf` computes a QR factorization of an `m` by `n` matrix `A`:
//!
//! ```text
//! A = Q * (R)
//!         (0)
//! ```
//!
//! where `Q` is `m` by `m` orthogonal (unitary) and `R` is `n` by `n` upper
//! triangular — the same factorization [`crate::geqr2`] computes, but
//! blocked: the matrix is processed in column-panels, each panel factored
//! with `geqr2`, then applied to the trailing columns as one block reflector
//! (`larft` + `larfb`) instead of one elementary reflector at a time.
//!
//! # Arguments
//! - `m`, `n`: The dimensions of `A`.
//! - `a`: The `m` by `n` matrix (mutable). On exit, the same layout
//!   `geqr2` leaves it in — upper trapezoid holds `R`, strict lower
//!   trapezoid plus `tau` holds `Q`'s reflectors.
//! - `lda`: Leading dimension of `a`, `>= max(1, m)`.
//! - `tau`: The reflectors' scalar factors, dimension `min(m, n)` (out).
//! - `work`: Scratch. Its length feeds directly into the same blocksize
//!   reduction the reference's `LWORK` argument drives (see the Note below)
//!   — a longer buffer can let a larger block size be chosen, changing
//!   which reflectors get batched into the same panel and hence (through
//!   floating-point rounding) the last-bit contents of `a`/`tau`, exactly
//!   as it does in the reference.
//!
//! # Errors
//! Validates `m`, `n`, `lda`, matching the reference's `INFO < 0` checks.
//!
//! # Note
//! This crate does not reproduce the reference's `LWORK = -1` query
//! convention (see `PLAN.md`'s "Workspace queries" rule) — there is no
//! query mode here, `work` is scratch the routine uses directly, and its
//! *length* (not a separate `LWORK` argument) is what feeds the reference's
//! `NB`-reduction formula. The precision-specific `<p>geqrf_work_size`
//! functions below report the reference's recommended `N*NB` for a caller
//! that wants good performance, matching what `WORK(1)` would have reported
//! after a `LWORK = -1` query.
//!
//! The reference reuses one `WORK` buffer for two different purposes at
//! once: `T` (the panel's triangular factor, written by `*LARFT` with
//! `LDT = N`, only its leading `IB` rows of each of `IB` columns ever
//! touched) and, at a *flat offset* of `IB` elements into that same buffer,
//! `*LARFB`'s own scratch — a deliberate memory-sharing trick that works
//! because `*LARFB`'s scratch, addressed with the same `N`-element stride,
//! lands exactly in `T`'s declared-but-never-written trailing rows. That
//! trick is purely a memory-layout optimisation, invisible to the bit
//! pattern either call produces (`*LARFT`'s output depends only on `V`/
//! `TAU`, never on `T`'s prior contents; `*LARFB`'s scratch is always
//! written before it's read) — so this port allocates `T` and `*LARFB`'s
//! scratch as two separate, freshly-zeroed local buffers each panel instead
//! of replicating the shared-offset scheme, without changing a single
//! output bit. What **is** numerically load-bearing, and *is* reproduced
//! exactly, is the reference's `NB`/`NBMIN`/`NX` arithmetic itself — which
//! reflectors get batched into which panel is an observable, rounding-
//! sensitive control-flow decision, not a memory-layout detail.
//!
//! The complex forms diverge in exactly the place `larfb` already
//! generalised for: the trailing-block apply uses `*LARFB('Left',
//! 'Conjugate transpose', ...)` instead of `'Transpose'`, the same `trans`
//! parameter this crate's `larf`/`larf1f`/`geqr2` family already threads
//! through. This function is part of the LAPACK library.

use fortran_array::prelude::*;

use crate::error::{LapackError, Result};
use crate::geqr2::{cgeqr2, dgeqr2, sgeqr2, zgeqr2};
use crate::ilaenv::ilaenv;
use crate::larfb::{clarfb, dlarfb, slarfb, zlarfb};
use crate::larft::{clarft, dlarft, slarft, zlarft};
use crate::larft_lvl2::{view2d, with_slice_mut};
use crate::options::{Direct, Side, Storev, Trans};

/// A precision-specific `geqr2`.
type Geqr2<T> = fn(
    i32,
    i32,
    &mut FortranArray<T>,
    i32,
    &mut FortranArray<T>,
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

/// Real Single Precision implementation of `geqrf`
///
/// # Errors
///
/// See the module docs.
pub fn sgeqrf(
    m: i32,
    n: i32,
    a: &mut FortranArray<f32>,
    lda: i32,
    tau: &mut FortranArray<f32>,
    work: &mut FortranArray<f32>,
) -> Result<()> {
    geqrf(
        m,
        n,
        a,
        lda,
        tau,
        work,
        "SGEQRF",
        Trans::Transpose,
        sgeqr2,
        slarft,
        slarfb,
    )
}

/// The workspace `sgeqrf` performs best with — `N * NB`, the same value the
/// reference's `LWORK = -1` query would have reported.
#[must_use]
pub fn sgeqrf_work_size(m: i32, n: i32) -> i32 {
    geqrf_work_size(m, n, "SGEQRF")
}

/// Real Double Precision implementation of `geqrf`
///
/// # Errors
///
/// See the module docs.
pub fn dgeqrf(
    m: i32,
    n: i32,
    a: &mut FortranArray<f64>,
    lda: i32,
    tau: &mut FortranArray<f64>,
    work: &mut FortranArray<f64>,
) -> Result<()> {
    geqrf(
        m,
        n,
        a,
        lda,
        tau,
        work,
        "DGEQRF",
        Trans::Transpose,
        dgeqr2,
        dlarft,
        dlarfb,
    )
}

/// The workspace `dgeqrf` performs best with — `N * NB`, the same value the
/// reference's `LWORK = -1` query would have reported.
#[must_use]
pub fn dgeqrf_work_size(m: i32, n: i32) -> i32 {
    geqrf_work_size(m, n, "DGEQRF")
}

/// Complex Single Precision implementation of `geqrf`
///
/// # Errors
///
/// See the module docs.
pub fn cgeqrf(
    m: i32,
    n: i32,
    a: &mut FortranArray<num_core::complex::Complex<f32>>,
    lda: i32,
    tau: &mut FortranArray<num_core::complex::Complex<f32>>,
    work: &mut FortranArray<num_core::complex::Complex<f32>>,
) -> Result<()> {
    geqrf(
        m,
        n,
        a,
        lda,
        tau,
        work,
        "CGEQRF",
        Trans::ConjugateTranspose,
        cgeqr2,
        clarft,
        clarfb,
    )
}

/// The workspace `cgeqrf` performs best with — `N * NB`, the same value the
/// reference's `LWORK = -1` query would have reported.
#[must_use]
pub fn cgeqrf_work_size(m: i32, n: i32) -> i32 {
    geqrf_work_size(m, n, "CGEQRF")
}

/// Complex Double Precision implementation of `geqrf`
///
/// # Errors
///
/// See the module docs.
pub fn zgeqrf(
    m: i32,
    n: i32,
    a: &mut FortranArray<num_core::complex::Complex<f64>>,
    lda: i32,
    tau: &mut FortranArray<num_core::complex::Complex<f64>>,
    work: &mut FortranArray<num_core::complex::Complex<f64>>,
) -> Result<()> {
    geqrf(
        m,
        n,
        a,
        lda,
        tau,
        work,
        "ZGEQRF",
        Trans::ConjugateTranspose,
        zgeqr2,
        zlarft,
        zlarfb,
    )
}

/// The workspace `zgeqrf` performs best with — `N * NB`, the same value the
/// reference's `LWORK = -1` query would have reported.
#[must_use]
pub fn zgeqrf_work_size(m: i32, n: i32) -> i32 {
    geqrf_work_size(m, n, "ZGEQRF")
}

/// Shared by all four `<p>geqrf_work_size` functions — the reference's
/// `LQUERY` branch: `K = 0` needs no scratch at all, otherwise `N * NB`.
#[allow(clippy::cast_sign_loss, clippy::cast_possible_truncation)]
fn geqrf_work_size(m: i32, n: i32, name: &str) -> i32 {
    let k = (m.max(0) as usize).min(n.max(0) as usize);
    if k == 0 {
        return 1;
    }
    let nb = ilaenv(1, name, " ", m, n, -1, -1);
    n * nb
}

/// Applies `f` to the `(ld, cols)`-shaped sub-block of `data` starting at
/// 0-based `offset`, through a copy, writing the result back afterward — the
/// general (arbitrary `cols`) counterpart to [`crate::larft_lvl2`]'s
/// single-column `with_slice_mut2d`, needed here for the panel (`ib`
/// columns) and trailing (`n - i - ib` columns) sub-blocks.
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

/// Generic kernel, shared by all four precisions. Operates on raw slices
/// (like [`crate::larft`]) since the panel loop repeatedly needs mutable
/// sub-block access to disjoint column ranges of the same backing `A`.
#[allow(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::cast_sign_loss,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap
)]
fn geqrf<T: Scalar<Real = R> + Number, R: RealScalar>(
    m: i32,
    n: i32,
    a: &mut FortranArray<T>,
    lda: i32,
    tau: &mut FortranArray<T>,
    work: &mut FortranArray<T>,
    name: &str,
    trans: Trans,
    geqr2: Geqr2<T>,
    larft: Larft<T>,
    larfb: Larfb<T>,
) -> Result<()> {
    if m < 0 {
        return Err(LapackError::invalid_argument(1, "M must be non-negative"));
    }
    if n < 0 {
        return Err(LapackError::invalid_argument(2, "N must be non-negative"));
    }
    if lda < 1.max(m) {
        return Err(LapackError::invalid_argument(
            4,
            "LDA must be at least max(1, M)",
        ));
    }

    let mu = m.unsigned_abs() as usize;
    let nu = n.unsigned_abs() as usize;
    let ldau = lda.unsigned_abs() as usize;
    let k = mu.min(nu);
    let set_work1 = |work: &mut FortranArray<T>, v: i32| {
        if let Some(w) = work.get_data_mut().first_mut() {
            *w = T::from_real(<R as num_core::NumCast>::from(v).unwrap());
        }
    };
    // WORK(1) = LWKOPT first, then 1 for an empty problem
    set_work1(work, n * ilaenv(1, name, " ", m, n, -1, -1));
    if k == 0 {
        set_work1(work, 1);
        return Ok(());
    }

    let idx = |row: usize, col: usize| col * ldau + row;

    let mut nb = ilaenv(1, name, " ", m, n, -1, -1);
    let mut nbmin = 2;
    let mut nx = 0;
    let lwork = work.get_data().len() as i32;
    let mut iws_out = n;

    if nb > 1 && (nb as usize) < k {
        nx = 0.max(ilaenv(3, name, " ", m, n, -1, -1));
        if (nx as usize) < k {
            let ldwork = n;
            let iws = ldwork * nb;
            iws_out = iws;
            if lwork < iws {
                nb = lwork / ldwork;
                nbmin = 2.max(ilaenv(2, name, " ", m, n, -1, -1));
            }
        }
    }

    let mut i = 0usize; // 0-based; the reference's 1-based I.
    if nb >= nbmin && (nb as usize) < k && (nx as usize) < k {
        let nbu = nb as usize;
        let nxu = nx as usize;
        while i < k - nxu {
            let ib = nbu.min(k - i);
            let a_data = a.get_data_mut();

            // Factor A(i:m, i:i+ib) with the unblocked panel kernel.
            with_slice_mut2d(a_data, idx(i, i), ldau, ib as i32, |panel| {
                with_slice_mut(tau.get_data_mut(), i, ib, |tau_panel| {
                    geqr2((mu - i) as i32, ib as i32, panel, lda, tau_panel, work)
                })
            })?;

            if i + ib < nu {
                // Build the panel's triangular factor T (ib x ib, packed —
                // see the module Note on why this doesn't need to share the
                // reference's WORK buffer/offset trick to stay bit-exact).
                let a_data = a.get_data_mut();
                let v = view2d(a_data, idx(i, i), ldau, ib as i32);
                let tau_panel = crate::larft_lvl2::view(tau.get_data(), i, ib);
                let mut t = FortranArray::new(&vec![T::zero(); ib * ib], &[ib, ib]);
                larft(
                    Direct::Forward,
                    Storev::Columnwise,
                    (mu - i) as i32,
                    ib as i32,
                    &v,
                    lda,
                    &tau_panel,
                    &mut t,
                    ib as i32,
                )?;

                // Apply H^T (or H^H, for complex) to A(i:m, i+ib:n) from the left.
                let trailing_cols = nu - i - ib;
                let mut fb_work =
                    FortranArray::new(&vec![T::zero(); trailing_cols * ib], &[trailing_cols, ib]);
                let a_data = a.get_data_mut();
                with_slice_mut2d(a_data, idx(i, i + ib), ldau, trailing_cols as i32, |c| {
                    larfb(
                        Side::Left,
                        trans,
                        Direct::Forward,
                        Storev::Columnwise,
                        (mu - i) as i32,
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

            i += nbu;
        }
    }

    if i < k {
        let a_data = a.get_data_mut();
        with_slice_mut2d(a_data, idx(i, i), ldau, (nu - i) as i32, |remainder| {
            with_slice_mut(tau.get_data_mut(), i, k - i, |tau_remainder| {
                geqr2(
                    (mu - i) as i32,
                    (nu - i) as i32,
                    remainder,
                    lda,
                    tau_remainder,
                    work,
                )
            })
        })?;
    }

    set_work1(work, iws_out);
    Ok(())
}
