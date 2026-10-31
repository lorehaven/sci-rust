//! Applies the orthogonal/unitary `Q` (or its transpose/conjugate-transpose)
//! from a QR factorization to a general matrix (unblocked, Level 2).
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! Overwrites the `m` by `n` matrix `C` with `Q*C`, `Qᵀ*C`/`Qᴴ*C`, `C*Q`, or
//! `C*Qᵀ`/`C*Qᴴ`, where `Q` is the orthogonal/unitary matrix of order `nq`
//! (`m` if `side = Left`, `n` if `side = Right`) defined as the product of
//! `k` elementary reflectors `H(1) H(2) ... H(k)`, as returned by
//! [`crate::geqr2`]/[`crate::geqrf`].
//!
//! The real forms are named `*ORM2R` (orthogonal); the complex forms are
//! named `*UNM2R` (unitary) — the same name-root split [`crate::org2r`]
//! already documents, so this crate exports `sorm2r`/`dorm2r`/`cunm2r`/
//! `zunm2r` rather than `?orm2r`.
//!
//! # Arguments
//! - `side`: Apply `Q`/`Qᵀ`/`Qᴴ` from the `Left` or `Right`.
//! - `trans`: `NoTranspose` for `Q`. The real forms additionally accept
//!   `Transpose` (for `Qᵀ`); the complex forms additionally accept
//!   `ConjugateTranspose` (for `Qᴴ`) — the other of the two is rejected, the
//!   one case per family (like [`crate::blas::syrk`]/[`crate::blas::herk`])
//!   the `Trans` enum doesn't remove a check for.
//! - `m`, `n`: The dimensions of `C`.
//! - `k`: The number of elementary reflectors. `k <= nq`.
//! - `a`: Columns `1..=k` hold the reflector vectors, as returned by
//!   `geqr2`/`geqrf`.
//! - `lda`: Leading dimension of `a`, `>= max(1, nq)`.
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
//! above already rule out going invalid — a defensive forward, not a real
//! failure path.
//!
//! # Note
//! `Q = H(1)...H(k)`, so `Qᵀ`/`Qᴴ = H(k)ᵀ...H(1)ᵀ`/`H(k)ᴴ...H(1)ᴴ` — the
//! *same* reflectors in *reverse* order. For real types `H(i)ᵀ = H(i)`
//! (`I - tau*v*vᵀ` is symmetric), so reversing the order is the only change
//! `Qᵀ` needs; for complex, `H(i)ᴴ = I - conj(tau)*v*vᴴ` additionally needs
//! the conjugated scalar. The reference reflects this exactly: `DORM2R` has
//! no `TAUI` local at all and always passes `TAU(I)` straight through, while
//! `ZUNM2R` conjugates it whenever `TRANS != 'N'`. One generic kernel serves
//! both without a branch: `if notran { tau } else { tau.conjugate() }` is
//! already the identity for real `Scalar`s, so it reproduces `DORM2R`'s
//! "never conjugate" behaviour for free. This function is part of the LAPACK
//! library.

use fortran_array::prelude::*;

use crate::error::{LapackError, Result};
use crate::larf1f::larf1f_s;
use crate::options::{Side, Trans};

/// Real Single Precision implementation of `orm2r`
///
/// # Errors
///
/// See the module docs.
#[allow(clippy::too_many_arguments)]
pub fn sorm2r(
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
            "TRANS must be N or T for real ORM2R",
        ));
    }
    orm2r(side, trans, m, n, k, a, lda, tau, c, ldc, work)
}

/// Real Double Precision implementation of `orm2r`
///
/// # Errors
///
/// See the module docs.
#[allow(clippy::too_many_arguments)]
pub fn dorm2r(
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
            "TRANS must be N or T for real ORM2R",
        ));
    }
    orm2r(side, trans, m, n, k, a, lda, tau, c, ldc, work)
}

/// Complex Single Precision implementation of `unm2r`
///
/// # Errors
///
/// See the module docs.
#[allow(clippy::too_many_arguments)]
pub fn cunm2r(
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
            "TRANS must be N or C for complex UNM2R",
        ));
    }
    orm2r(side, trans, m, n, k, a, lda, tau, c, ldc, work)
}

/// Complex Double Precision implementation of `unm2r`
///
/// # Errors
///
/// See the module docs.
#[allow(clippy::too_many_arguments)]
pub fn zunm2r(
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
            "TRANS must be N or C for complex UNM2R",
        ));
    }
    orm2r(side, trans, m, n, k, a, lda, tau, c, ldc, work)
}

/// Generic kernel, shared by all four precisions.
#[allow(
    clippy::too_many_arguments,
    clippy::cast_sign_loss,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap
)]
fn orm2r<T: Scalar<Real = R> + Number, R: RealScalar>(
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

    // `Q = H(1)...H(k)`, so applying `Q` (or, for real types, `Qᵀ` too,
    // since each `H(i)` is its own transpose) from the left needs the
    // reflectors in forward order; applying `Qᵀ`/`Qᴴ` from the left, or `Q`
    // from the right, needs them reversed.
    let forward = (left && !notran) || (!left && notran);
    let order: Vec<usize> = if forward {
        (0..ku).collect()
    } else {
        (0..ku).rev().collect()
    };

    for ii in order {
        let taui = if notran {
            tau_data[ii]
        } else {
            tau_data[ii].conjugate()
        };
        let (mi, ni, ic, jc) = if left {
            (mu - ii, nu, ii, 0)
        } else {
            (mu, nu - ii, 0, ii)
        };
        let trans = if size_of::<T>() == size_of::<R>() {
            Trans::Transpose
        } else {
            Trans::ConjugateTranspose
        };
        larf1f_s(
            side,
            mi as i32,
            ni as i32,
            a_data,
            vidx(ii, ii),
            1,
            taui,
            c.get_data_mut(),
            cidx(ic, jc),
            ldc,
            work.get_data_mut(),
            trans,
        )?;
    }
    Ok(())
}
