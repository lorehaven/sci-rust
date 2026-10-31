//! Computes the LQ factorization of a general matrix, blocked.
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! `gelqf` computes an LQ factorization of an `m` by `n` matrix `A`:
//!
//! ```text
//! A = (L 0) * Q
//! ```
//!
//! where `Q` is `n` by `n` orthogonal (unitary) and `L` is `m` by `m` lower
//! triangular — the same factorization [`crate::gelq2`] computes, but
//! blocked: the matrix is processed in row-panels, each panel factored with
//! `gelq2`, then applied to the trailing rows as one block reflector
//! (`larft` + `larfb`) instead of one elementary reflector at a time.
//!
//! # Arguments
//! - `m`, `n`: The dimensions of `A`.
//! - `a`: The `m` by `n` matrix (mutable). On exit, the same layout
//!   `gelq2` leaves it in — lower trapezoid holds `L`, strict upper
//!   trapezoid plus `tau` holds `Q`'s reflectors.
//! - `lda`: Leading dimension of `a`, `>= max(1, m)`.
//! - `tau`: The reflectors' scalar factors, dimension `min(m, n)` (out).
//! - `work`: Scratch. Its length feeds directly into the same blocksize
//!   reduction the reference's `LWORK` argument drives, exactly as
//!   [`crate::geqrf`]'s `work` does.
//!
//! # Errors
//! Validates `m`, `n`, `lda`, matching the reference's `INFO < 0` checks.
//!
//! # Note
//! This crate does not reproduce the reference's `LWORK = -1` query
//! convention (see `PLAN.md`'s "Workspace queries" rule); the
//! precision-specific `<p>gelqf_work_size` functions below report the
//! reference's recommended `M*NB`. As in `geqrf`, the reference's shared
//! `WORK` buffer (`T` and `*LARFB`'s scratch at a flat offset into the same
//! array) is a memory-layout trick with no effect on output bits, so this
//! port allocates them as two separate fresh buffers per panel instead.
//! `NB`/`NBMIN`/`NX` arithmetic — genuinely rounding-observable, since it
//! decides which reflectors batch into which panel — is reproduced exactly,
//! including `LDWORK = M` (not `N`, the way `geqrf`'s column-panel form
//! uses): `gelqf`'s panels are row blocks, so its scratch is `M`-strided.
//!
//! Unlike `geqrf` (whose trailing-block apply needs `Trans::ConjugateTranspose`
//! for complex), `gelqf`'s `*LARFB` call is `'No transpose'` in *all four*
//! precisions — confirmed directly from `dgelqf.f`/`zgelqf.f`, not assumed
//! from `geqrf`'s pattern: the conjugate this factorization needs is already
//! folded into `gelq2`'s own `*LACGV` bracketing (see its module docs), not
//! carried by `*LARFB`'s `TRANS` argument here. This function is part of the
//! LAPACK library.

use fortran_array::prelude::*;

use crate::error::{LapackError, Result};
use crate::gelq2::{cgelq2, dgelq2, sgelq2, zgelq2};
use crate::ilaenv::ilaenv;
use crate::larfb::{clarfb, dlarfb, slarfb, zlarfb};
use crate::larft::{clarft, dlarft, slarft, zlarft};
use crate::larft_lvl2::{view2d, with_slice_mut};
use crate::options::{Direct, Side, Storev, Trans};

/// A precision-specific `gelq2`.
type Gelq2<T> = fn(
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

/// Real Single Precision implementation of `gelqf`
///
/// # Errors
///
/// See the module docs.
pub fn sgelqf(
    m: i32,
    n: i32,
    a: &mut FortranArray<f32>,
    lda: i32,
    tau: &mut FortranArray<f32>,
    work: &mut FortranArray<f32>,
) -> Result<()> {
    gelqf(m, n, a, lda, tau, work, "SGELQF", sgelq2, slarft, slarfb)
}

/// The workspace `sgelqf` performs best with — `M * NB`, the same value the
/// reference's `LWORK = -1` query would have reported.
#[must_use]
pub fn sgelqf_work_size(m: i32, n: i32) -> i32 {
    gelqf_work_size(m, n, "SGELQF")
}

/// Real Double Precision implementation of `gelqf`
///
/// # Errors
///
/// See the module docs.
pub fn dgelqf(
    m: i32,
    n: i32,
    a: &mut FortranArray<f64>,
    lda: i32,
    tau: &mut FortranArray<f64>,
    work: &mut FortranArray<f64>,
) -> Result<()> {
    gelqf(m, n, a, lda, tau, work, "DGELQF", dgelq2, dlarft, dlarfb)
}

/// The workspace `dgelqf` performs best with — `M * NB`, the same value the
/// reference's `LWORK = -1` query would have reported.
#[must_use]
pub fn dgelqf_work_size(m: i32, n: i32) -> i32 {
    gelqf_work_size(m, n, "DGELQF")
}

/// Complex Single Precision implementation of `gelqf`
///
/// # Errors
///
/// See the module docs.
pub fn cgelqf(
    m: i32,
    n: i32,
    a: &mut FortranArray<num_core::complex::Complex<f32>>,
    lda: i32,
    tau: &mut FortranArray<num_core::complex::Complex<f32>>,
    work: &mut FortranArray<num_core::complex::Complex<f32>>,
) -> Result<()> {
    gelqf(m, n, a, lda, tau, work, "CGELQF", cgelq2, clarft, clarfb)
}

/// The workspace `cgelqf` performs best with — `M * NB`, the same value the
/// reference's `LWORK = -1` query would have reported.
#[must_use]
pub fn cgelqf_work_size(m: i32, n: i32) -> i32 {
    gelqf_work_size(m, n, "CGELQF")
}

/// Complex Double Precision implementation of `gelqf`
///
/// # Errors
///
/// See the module docs.
pub fn zgelqf(
    m: i32,
    n: i32,
    a: &mut FortranArray<num_core::complex::Complex<f64>>,
    lda: i32,
    tau: &mut FortranArray<num_core::complex::Complex<f64>>,
    work: &mut FortranArray<num_core::complex::Complex<f64>>,
) -> Result<()> {
    gelqf(m, n, a, lda, tau, work, "ZGELQF", zgelq2, zlarft, zlarfb)
}

/// The workspace `zgelqf` performs best with — `M * NB`, the same value the
/// reference's `LWORK = -1` query would have reported.
#[must_use]
pub fn zgelqf_work_size(m: i32, n: i32) -> i32 {
    gelqf_work_size(m, n, "ZGELQF")
}

/// Shared by all four `<p>gelqf_work_size` functions — the reference's
/// `LQUERY` branch: `K = 0` needs no scratch at all, otherwise `M * NB`.
#[allow(clippy::cast_sign_loss, clippy::cast_possible_truncation)]
fn gelqf_work_size(m: i32, n: i32, name: &str) -> i32 {
    let k = (m.max(0) as usize).min(n.max(0) as usize);
    if k == 0 {
        return 1;
    }
    let nb = ilaenv(1, name, " ", m, n, -1, -1);
    m * nb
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

/// Generic kernel, shared by all four precisions. Operates on raw slices
/// (like [`crate::larft`]/[`crate::geqrf`]) since the panel loop repeatedly
/// needs mutable sub-block access to disjoint row/column ranges of the same
/// backing `A`.
#[allow(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::cast_sign_loss,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap
)]
fn gelqf<T: Scalar<Real = R> + Number, R: RealScalar>(
    m: i32,
    n: i32,
    a: &mut FortranArray<T>,
    lda: i32,
    tau: &mut FortranArray<T>,
    work: &mut FortranArray<T>,
    name: &str,
    gelq2: Gelq2<T>,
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
    set_work1(work, m * ilaenv(1, name, " ", m, n, -1, -1));
    if k == 0 {
        set_work1(work, 1);
        return Ok(());
    }

    let idx = |row: usize, col: usize| col * ldau + row;

    let mut nb = ilaenv(1, name, " ", m, n, -1, -1);
    let mut nbmin = 2;
    let mut nx = 0;
    let lwork = work.get_data().len() as i32;
    let mut iws_out = m;

    if nb > 1 && (nb as usize) < k {
        nx = 0.max(ilaenv(3, name, " ", m, n, -1, -1));
        if (nx as usize) < k {
            let ldwork = m;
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
            let n_left = nu - i; // N-I+1
            let a_data = a.get_data_mut();

            // Factor A(i:i+ib, i:n) with the unblocked panel kernel.
            with_slice_mut2d(a_data, idx(i, i), ldau, n_left as i32, |panel| {
                with_slice_mut(tau.get_data_mut(), i, ib, |tau_panel| {
                    gelq2(ib as i32, n_left as i32, panel, lda, tau_panel, work)
                })
            })?;

            if i + ib < mu {
                // Build the panel's triangular factor T (ib x ib).
                let a_data = a.get_data_mut();
                let v = view2d(a_data, idx(i, i), ldau, n_left as i32);
                let tau_panel = crate::larft_lvl2::view(tau.get_data(), i, ib);
                let mut t = FortranArray::new(&vec![T::zero(); ib * ib], &[ib, ib]);
                larft(
                    Direct::Forward,
                    Storev::Rowwise,
                    n_left as i32,
                    ib as i32,
                    &v,
                    lda,
                    &tau_panel,
                    &mut t,
                    ib as i32,
                )?;

                // Apply H (never transposed/conjugated -- see the module
                // Note) to A(i+ib:m, i:n) from the right.
                let trailing_rows = mu - i - ib;
                let mut fb_work =
                    FortranArray::new(&vec![T::zero(); trailing_rows * ib], &[trailing_rows, ib]);
                let a_data = a.get_data_mut();
                with_slice_mut2d(a_data, idx(i + ib, i), ldau, n_left as i32, |c| {
                    larfb(
                        Side::Right,
                        Trans::NoTranspose,
                        Direct::Forward,
                        Storev::Rowwise,
                        trailing_rows as i32,
                        n_left as i32,
                        ib as i32,
                        &v,
                        lda,
                        &t,
                        ib as i32,
                        c,
                        lda,
                        &mut fb_work,
                        trailing_rows as i32,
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
                gelq2(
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
