//! Applies the orthogonal/unitary `Q` (or its transpose/conjugate-transpose)
//! from an LQ factorization to a general matrix (unblocked, Level 2).
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! Overwrites the `m` by `n` matrix `C` with `Q*C`, `Qᵀ*C`/`Qᴴ*C`, `C*Q`, or
//! `C*Qᵀ`/`C*Qᴴ`, where `Q` is the orthogonal/unitary matrix of order `nq`
//! (`m` if `side = Left`, `n` if `side = Right`) defined as the product of
//! `k` elementary reflectors `H(k) ... H(2) H(1)` — note the *reverse* order
//! from [`crate::orm2r`]'s `H(1) H(2) ... H(k)`, as returned by
//! [`crate::gelq2`]/[`crate::gelqf`].
//!
//! The real forms are named `*ORML2` (orthogonal); the complex forms are
//! named `*UNML2` (unitary) — the same name-root split [`crate::org2r`]
//! already documents, so this crate exports `sorml2`/`dorml2`/`cunml2`/
//! `zunml2` rather than `?orml2`.
//!
//! # Arguments
//! - `side`: Apply `Q`/`Qᵀ`/`Qᴴ` from the `Left` or `Right`.
//! - `trans`: `NoTranspose` for `Q`. The real forms additionally accept
//!   `Transpose` (for `Qᵀ`); the complex forms additionally accept
//!   `ConjugateTranspose` (for `Qᴴ`) — the other of the two is rejected.
//! - `m`, `n`: The dimensions of `C`.
//! - `k`: The number of elementary reflectors. `k <= nq`.
//! - `a`: Rows `1..=k` hold the reflector vectors, as returned by
//!   `gelq2`/`gelqf` — the *i*-th row holds `H(i)`'s vector, spanning
//!   columns `i..=nq` (column `i` implicitly `1`, unstored).
//! - `lda`: Leading dimension of `a`, `>= max(1, k)` — unlike
//!   [`crate::orm2r`], `a`'s referenced rows never exceed `k` regardless of
//!   `nq`, since each reflector lives in one row rather than one column.
//! - `tau`: `tau[i]` is `H(i)`'s scalar factor.
//! - `c`: The `m` by `n` matrix `C` (mutated in place).
//! - `ldc`: Leading dimension of `c`, `>= max(1, m)`.
//! - `work`: Scratch space, dimension `n` (`side = Left`) or `m`
//!   (`side = Right`).
//!
//! # Errors
//! Validates `trans`, `m`, `n`, `k`, `lda`, `ldc` exactly as the reference
//! does, in the same argument-position order, and forwards whatever
//! [`crate::larf1f`] reports for internal `m`/`n`/`ldc` values the checks
//! above already rule out going invalid.
//!
//! # Note
//! `Q = H(k)...H(1)`, so `Qᵀ`/`Qᴴ = H(1)ᵀ...H(k)ᵀ`/`H(1)ᴴ...H(k)ᴴ` — the
//! *same* reflectors in *reverse* order, exactly mirroring
//! [`crate::orm2r`]'s reasoning but with the forward/backward condition
//! flipped to match: applying `Q` from the left (or, for real types, `Qᵀ`
//! too) here walks the reflectors forward (`i = 1..k`), the opposite of
//! `orm2r`'s condition, confirmed directly from `DORML2.f`'s `I1`/`I2`/`I3`
//! selection rather than assumed symmetric.
//!
//! Each `H(i)`'s vector runs *along row `i`*, not down column `i`
//! (`A(I,I)` with the reference's `INCV = LDA`) — the same row-oriented,
//! strided access [`crate::gelq2`] and [`crate::orgl2`] already found costs
//! `O(n²)` per iteration through a naively-copied view, so it's gathered
//! into a compact unit-stride buffer via [`crate::larft_lvl2::gather_strided`]
//! instead — that fix, applied from the start rather than rediscovered.
//! Because `a` is a pure input here (unlike `orgl2`, which overwrites it to
//! build `Q` in place), there's nothing to scatter back: the reference's own
//! `ZLACGV`/`ZLACGV` bracket around `ZLARF1F` (temporarily conjugating
//! `A(I,I+1:NQ)`, then restoring it afterward, since `A` is unchanged on
//! exit) collapses here to simply conjugating the *already-copied* gathered
//! buffer once and discarding it — the copy `gather_strided` already forces
//! makes the "restore" step moot. `Scalar::conjugate` is the identity for
//! real types, so the same unconditional conjugate reduces to `DORML2`'s
//! total absence of it.
//!
//! `TAU(I)`'s own conjugation is the *opposite* condition from `orm2r`'s:
//! `ZUNML2` conjugates it when `TRANS = 'N'` and passes it straight through
//! otherwise — confirmed directly from the reference rather than assumed
//! mirrored, since `orm2r`'s condition was `NOTRAN ⇒ unconjugated`. This
//! function is part of the LAPACK library.

use fortran_array::prelude::*;

use crate::error::{LapackError, Result};
use crate::larf1f::{clarf1f, dlarf1f, slarf1f, zlarf1f};
use crate::larft_lvl2::gather_strided;
use crate::options::{Side, Trans};

/// Real Single Precision implementation of `orml2`
///
/// # Errors
///
/// See the module docs.
#[allow(clippy::too_many_arguments)]
pub fn sorml2(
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
            "TRANS must be N or T for real ORML2",
        ));
    }
    orml2(side, trans, m, n, k, a, lda, tau, c, ldc, work, slarf1f)
}

/// Real Double Precision implementation of `orml2`
///
/// # Errors
///
/// See the module docs.
#[allow(clippy::too_many_arguments)]
pub fn dorml2(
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
            "TRANS must be N or T for real ORML2",
        ));
    }
    orml2(side, trans, m, n, k, a, lda, tau, c, ldc, work, dlarf1f)
}

/// Complex Single Precision implementation of `unml2`
///
/// # Errors
///
/// See the module docs.
#[allow(clippy::too_many_arguments)]
pub fn cunml2(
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
            "TRANS must be N or C for complex UNML2",
        ));
    }
    orml2(side, trans, m, n, k, a, lda, tau, c, ldc, work, clarf1f)
}

/// Complex Double Precision implementation of `unml2`
///
/// # Errors
///
/// See the module docs.
#[allow(clippy::too_many_arguments)]
pub fn zunml2(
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
            "TRANS must be N or C for complex UNML2",
        ));
    }
    orml2(side, trans, m, n, k, a, lda, tau, c, ldc, work, zlarf1f)
}

/// A precision-specific `larf1f`.
type Larf1f<T> = fn(
    Side,
    i32,
    i32,
    &FortranArray<T>,
    i32,
    T,
    &mut FortranArray<T>,
    i32,
    &mut FortranArray<T>,
) -> Result<()>;

/// Applies `f` to the `(ld, cols)`-shaped block of `data` starting at 0-based
/// `offset`, through a copy (`larf1f`'s `c` needs to be an owned
/// `&mut FortranArray`, and `FortranArray::new` only ever copies), writing
/// the result back afterward.
fn with_block_mut<T: Number>(
    data: &mut [T],
    offset: usize,
    ld: usize,
    cols: usize,
    f: impl FnOnce(&mut FortranArray<T>) -> Result<()>,
) -> Result<()> {
    let offset = offset.min(data.len());
    let span = ld * cols.max(1);
    let end = (offset + span).min(data.len());
    let mut buf = FortranArray::new(&data[offset..end], &[ld, cols.max(1)]);
    f(&mut buf)?;
    data[offset..end].copy_from_slice(buf.get_data());
    Ok(())
}

/// Generic kernel, shared by all four precisions.
#[allow(
    clippy::too_many_arguments,
    clippy::cast_sign_loss,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap
)]
fn orml2<T: Scalar<Real = R> + Number, R: RealScalar>(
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
    larf1f: Larf1f<T>,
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
        return Ok(());
    }

    let mu = m as usize;
    let nu = n as usize;
    let ku = k as usize;
    let ldau = lda as usize;
    let ldcu = ldc as usize;
    let a_data = a.get_data();
    let tau_data = tau.get_data();
    let vidx = |row: usize, col: usize| col * ldau + row;
    let cidx = |row: usize, col: usize| col * ldcu + row;

    // `Q = H(k)...H(1)`, so applying `Q` (or, for real types, `Qᵀ` too, since
    // each `H(i)` is its own transpose) from the left needs the reflectors
    // in forward order; applying `Qᵀ`/`Qᴴ` from the left, or `Q` from the
    // right, needs them reversed -- the opposite condition from `orm2r`'s
    // `Q = H(1)...H(k)`.
    let forward = (left && notran) || (!left && !notran);
    let order: Vec<usize> = if forward {
        (0..ku).collect()
    } else {
        (0..ku).rev().collect()
    };

    for ii in order {
        // Opposite condition from `orm2r`'s `TAUI`: `ZUNML2` conjugates
        // `TAU(I)` when `NOTRAN`, not when it isn't.
        let taui = if notran {
            tau_data[ii].conjugate()
        } else {
            tau_data[ii]
        };
        let (mi, ni, ic, jc) = if left {
            (mu - ii, nu, ii, 0)
        } else {
            (mu, nu - ii, 0, ii)
        };
        let vlen = if left { mi } else { ni };

        // `H(i)`'s vector runs along row `ii`, columns `ii..ii+vlen`, spaced
        // `ldau` apart in this column-major backing store -- gathered into
        // a compact buffer rather than viewed in place (see the module
        // docs). `buf[0]` is the diagonal (implicit `1`, unread by
        // `larf1f`, never conjugated by the reference either); `buf[1..]`
        // is the tail `ZLACGV` conjugates for the complex forms (a no-op
        // for real ones).
        let mut vbuf = gather_strided(a_data, vidx(ii, ii), vlen, ldau);
        for v in &mut vbuf.get_data_mut()[1..] {
            *v = v.conjugate();
        }

        with_block_mut(c.get_data_mut(), cidx(ic, jc), ldcu, ni, |cblk| {
            larf1f(side, mi as i32, ni as i32, &vbuf, 1, taui, cblk, ldc, work)
        })?;
    }
    Ok(())
}
