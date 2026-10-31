//! Applies the orthogonal/unitary `Q` (or its transpose/conjugate-transpose)
//! from an LQ factorization to a general matrix, blocked.
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! Overwrites the `m` by `n` matrix `C` with `Q*C`, `Qᵀ*C`/`Qᴴ*C`, `C*Q`, or
//! `C*Qᵀ`/`C*Qᴴ`, as returned by [`crate::gelqf`] — the same result
//! [`crate::orml2`] computes, but blocked: reflectors are applied one whole
//! block (`larft` + `larfb`) at a time instead of one at a time.
//!
//! The real forms are named `*ORMLQ` (orthogonal); the complex forms are
//! named `*UNMLQ` (unitary) — the same name-root split [`crate::org2r`]/
//! [`crate::orm2r`]/[`crate::orml2`] already document, so this crate exports
//! `sormlq`/`dormlq`/`cunmlq`/`zunmlq` rather than `?ormlq`.
//!
//! # Arguments
//! As [`crate::orml2`], plus `work`, whose length feeds the reference's
//! `LWORK`-driven blocksize reduction the same way [`crate::ormqr`]'s does.
//!
//! # Errors
//! Validates `trans`, `m`, `n`, `k`, `lda`, `ldc`, in the same
//! argument-position order as [`crate::orml2`] (this routine's reference
//! adds only `WORK`/`LWORK` before `INFO`, so every other argument keeps
//! the same 1-based position).
//!
//! # Note
//! This routine's block loop walks forward or backward using *exactly*
//! `orml2`'s own condition (`(left && notran) || (!left && !notran)`
//! forward, otherwise backward, the opposite of `ormqr`'s condition) — both
//! `orml2` and this routine apply the *same* `k` reflectors in the *same*
//! order for a given `side`/`trans`, the unblocked one reflector at a time
//! and this one a whole block at a time, so there is no "which direction
//! does forming vs. applying prefer" divergence the way `orglq` has
//! relative to `orgl2`/`gelqf`. Confirmed directly from `dormlq.f`/
//! `zunmlq.f` rather than assumed from `ormqr`'s precedent — the loop
//! *shape* is identical to `ormqr`'s, but a *second*, genuinely new
//! divergence shows up in what gets passed to `*LARFB`:
//!
//! Unlike every other `*larfb` call in this family (which all pass the
//! caller's own `trans` straight through), `dormlq.f`/`zunmlq.f` compute a
//! local `TRANST` and pass *that* instead: `TRANST = 'T'`/`'C'` when
//! `TRANS = 'N'`, and `TRANST = 'N'` when `TRANS` is `'T'`/`'C'` — i.e. the
//! *opposite* sense from the caller's request. This is not a bug to
//! "correct": `*LARFT`/`*LARFB` are given `Storev::Rowwise` reflector data
//! here (as `gelqf`/`orgl2`/`orglq` all are), and forming `Q` or `Qᵀ`/`Qᴴ`
//! from a *row*-stored block reflector genuinely needs the opposite
//! `*LARFB` transpose sense than a *column*-stored one does to produce the
//! same mathematical result — the same class of column-vs-row-storage
//! asymmetry `orml2`'s flipped loop direction and flipped `tau` conjugation
//! condition already showed, now showing up a third time in the `*LARFB`
//! call itself. Reproduced via a `flip_trans` parameter each precision's
//! wrapper supplies (`Transpose` for real, `ConjugateTranspose` for
//! complex) rather than hard-coding a single non-generic character.
//!
//! `ILAENV`'s `OPTS` argument is `SIDE // TRANS` (both characters
//! concatenated), matching `ormqr`'s call site; the reference also caps
//! `NB` at a fixed `NBMAX = 64`, same as `ormqr`. This function is part of
//! the LAPACK library.

use fortran_array::prelude::*;

use crate::error::{LapackError, Result};
use crate::helpers::set_work1;
use crate::ilaenv::ilaenv;
use crate::larfb::{clarfb, dlarfb, slarfb, zlarfb};
use crate::larft::{clarft, dlarft, slarft, zlarft};
use crate::larft_lvl2::{view, view2d};
use crate::options::{Direct, Side, Storev, Trans};
use crate::orml2::{cunml2, dorml2, sorml2, zunml2};

/// A precision-specific `orml2`/`unml2`.
#[allow(clippy::type_complexity)]
type Orml2<T> = fn(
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

/// Real Single Precision implementation of `ormlq`
///
/// # Errors
///
/// See the module docs.
#[allow(clippy::too_many_arguments)]
pub fn sormlq(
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
            "TRANS must be N or T for real ORMLQ",
        ));
    }
    ormlq(
        side,
        trans,
        m,
        n,
        k,
        a,
        lda,
        tau,
        c,
        ldc,
        work,
        "SORMLQ",
        Trans::Transpose,
        sorml2,
        slarft,
        slarfb,
    )
}

/// Real Double Precision implementation of `ormlq`
///
/// # Errors
///
/// See the module docs.
#[allow(clippy::too_many_arguments)]
pub fn dormlq(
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
            "TRANS must be N or T for real DORMLQ",
        ));
    }
    ormlq(
        side,
        trans,
        m,
        n,
        k,
        a,
        lda,
        tau,
        c,
        ldc,
        work,
        "DORMLQ",
        Trans::Transpose,
        dorml2,
        dlarft,
        dlarfb,
    )
}

/// Complex Single Precision implementation of `unmlq`
///
/// # Errors
///
/// See the module docs.
#[allow(clippy::too_many_arguments)]
pub fn cunmlq(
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
            "TRANS must be N or C for complex CUNMLQ",
        ));
    }
    ormlq(
        side,
        trans,
        m,
        n,
        k,
        a,
        lda,
        tau,
        c,
        ldc,
        work,
        "CUNMLQ",
        Trans::ConjugateTranspose,
        cunml2,
        clarft,
        clarfb,
    )
}

/// Complex Double Precision implementation of `unmlq`
///
/// # Errors
///
/// See the module docs.
#[allow(clippy::too_many_arguments)]
pub fn zunmlq(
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
            "TRANS must be N or C for complex ZUNMLQ",
        ));
    }
    ormlq(
        side,
        trans,
        m,
        n,
        k,
        a,
        lda,
        tau,
        c,
        ldc,
        work,
        "ZUNMLQ",
        Trans::ConjugateTranspose,
        zunml2,
        zlarft,
        zlarfb,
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
fn ormlq<T: Scalar<Real = R> + Number, R: RealScalar>(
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
    flip_trans: Trans,
    orml2: Orml2<T>,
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
    if lda < 1.max(k) {
        return Err(LapackError::invalid_argument(
            7,
            "LDA must be at least max(1, K)",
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
        orml2(side, trans, m, n, k, a, lda, tau, c, ldc, work)?;
        set_work1(work, lwkopt);
        return Ok(());
    }

    let nbu = nb as usize;
    // Same condition as `orml2`'s (the opposite of `orm2r`'s), since both
    // apply the same `k` reflectors in the same order -- see the module docs.
    let forward = (left && notran) || (!left && !notran);
    let larfb_trans = if notran {
        flip_trans
    } else {
        Trans::NoTranspose
    };

    let mut i0 = if forward { 0 } else { ((ku - 1) / nbu) * nbu };
    loop {
        let ib = nbu.min(ku - i0);

        // `V`'s actual column extent for `Storev::Rowwise` is `nq - i0` (the
        // order of `Q` this panel's reflectors span across), not `n - i0`
        // (the width of `C`) -- these coincide in `orglq` (no separate
        // `Side`/`C` there) but diverge here whenever `Side::Left` and
        // `m != n`, which a naive copy of `ormqr`'s `(nu - i0)` (correct
        // there only because `Storev::Columnwise`'s needed column count is
        // just `ib`, and `nu - i0` is merely a generous, safe over-bound on
        // it) would under-size.
        let v = view2d(a_data, vidx(i0, i0), ldau, (nq as usize - i0) as i32);
        let tau_panel = view(tau.get_data(), i0, ib);
        let mut t = FortranArray::new(&vec![T::zero(); ib * ib], &[ib, ib]);
        larft(
            Direct::Forward,
            Storev::Rowwise,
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
                larfb_trans,
                Direct::Forward,
                Storev::Rowwise,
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
