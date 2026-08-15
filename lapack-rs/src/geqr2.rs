//! Computes the QR factorization of a general matrix, unblocked.
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! `geqr2` computes a QR factorization of an `m` by `n` matrix `A`:
//!
//! ```text
//! A = Q * (R)
//!         (0)
//! ```
//!
//! where `Q` is `m` by `m` orthogonal (unitary), `R` is `n` by `n` upper
//! triangular, and the `0` block is present only if `m > n`. `Q` is the
//! product of `k = min(m, n)` elementary reflectors, `Q = H(1) H(2) ... H(k)`,
//! each `H(i) = I - tau(i)*v(i)*v(i)^H` with `v(i)(1:i-1) = 0`, `v(i)(i) = 1`.
//!
//! # Arguments
//! - `m`, `n`: The dimensions of `A`.
//! - `a`: The `m` by `n` matrix (mutable). On exit, the upper trapezoid holds
//!   `R`; the strict lower trapezoid, together with `tau`, holds `Q`'s
//!   reflectors (`v(i)`'s implicit leading `1` is not stored; its tail is
//!   `a[i+1.., i]`).
//! - `lda`: Leading dimension of `a`, `>= max(1, m)`.
//! - `tau`: The reflectors' scalar factors, dimension `min(m, n)` (out).
//! - `work`: Scratch, dimension `n`.
//!
//! # Errors
//! Validates `m`, `n`, `lda`, matching the reference's `INFO < 0` checks.
//!
//! # Note
//! Each step is exactly [`crate::larfg`] (generate `H(i)` from column `i`'s
//! trailing part) then [`crate::larf1f`] (apply `H(i)` to the remaining
//! columns to its right) — this crate's two already-verified Householder
//! primitives, called back to back `k` times, not a reimplementation of
//! either. `alpha` (`A(i,i)`) and `v`'s tail (`A(i+1:m,i)`) are the same
//! backing column `larfg` both reads and overwrites, and that column is also
//! `larf1f`'s `v` argument immediately after — all handled through the
//! established copy-out/mutate/copy-back pattern for self-aliased
//! sub-regions of the same array (see [`crate::getf2`]), scoped tightly per
//! call rather than reused across iterations, since each column's role
//! (being generated, vs. being read as a fixed reflector) changes every step.
//! `v(1)` (`A(i,i)`, holding `R`'s freshly-computed diagonal entry once
//! `larfg` returns, not `1`) is passed through to `larf1f` regardless, since
//! `larf1f`'s own contract already guarantees it's never read there.
//!
//! The complex forms diverge in exactly one place: `*LARF1F` is called with
//! `CONJG(TAU(I))`, not `TAU(I)` — matching `H(i)`'s `v*v^H` (not `v*v^T`)
//! definition, the same conjugate-vs-plain-transpose distinction this crate
//! has hit before (`larf`/`larf1f`/`larf1l`'s own `Trans::ConjugateTranspose`
//! parameter). `Scalar::conjugate` is the identity for real types, so one
//! `conjugate()` call on `tau` before the `larf1f` call serves all four
//! precisions and reduces to the real reference's plain `TAU(I)` exactly.
//! This function is part of the LAPACK library.

use fortran_array::prelude::*;

use crate::error::{LapackError, Result};
use crate::larf1f::{clarf1f, dlarf1f, slarf1f, zlarf1f};
use crate::larfg::{clarfg, dlarfg, slarfg, zlarfg};
use crate::larft_lvl2::{view, with_slice_mut, with_slice_mut2d};
use crate::options::Side;

/// A precision-specific `larfg`.
type Larfg<T> = fn(i32, &mut T, &mut FortranArray<T>, i32, &mut T);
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

/// Real Single Precision implementation of `geqr2`
///
/// # Errors
///
/// See the module docs.
pub fn sgeqr2(
    m: i32,
    n: i32,
    a: &mut FortranArray<f32>,
    lda: i32,
    tau: &mut FortranArray<f32>,
    work: &mut FortranArray<f32>,
) -> Result<()> {
    geqr2(m, n, a, lda, tau, work, slarfg, slarf1f)
}

/// Real Double Precision implementation of `geqr2`
///
/// # Errors
///
/// See the module docs.
pub fn dgeqr2(
    m: i32,
    n: i32,
    a: &mut FortranArray<f64>,
    lda: i32,
    tau: &mut FortranArray<f64>,
    work: &mut FortranArray<f64>,
) -> Result<()> {
    geqr2(m, n, a, lda, tau, work, dlarfg, dlarf1f)
}

/// Complex Single Precision implementation of `geqr2`
///
/// # Errors
///
/// See the module docs.
pub fn cgeqr2(
    m: i32,
    n: i32,
    a: &mut FortranArray<num::complex::Complex<f32>>,
    lda: i32,
    tau: &mut FortranArray<num::complex::Complex<f32>>,
    work: &mut FortranArray<num::complex::Complex<f32>>,
) -> Result<()> {
    geqr2(m, n, a, lda, tau, work, clarfg, clarf1f)
}

/// Complex Double Precision implementation of `geqr2`
///
/// # Errors
///
/// See the module docs.
pub fn zgeqr2(
    m: i32,
    n: i32,
    a: &mut FortranArray<num::complex::Complex<f64>>,
    lda: i32,
    tau: &mut FortranArray<num::complex::Complex<f64>>,
    work: &mut FortranArray<num::complex::Complex<f64>>,
) -> Result<()> {
    geqr2(m, n, a, lda, tau, work, zlarfg, zlarf1f)
}

/// Generic kernel, shared by all four precisions.
#[allow(
    clippy::too_many_arguments,
    clippy::cast_sign_loss,
    clippy::cast_possible_wrap,
    clippy::cast_possible_truncation
)]
fn geqr2<T: Scalar<Real = R> + Number, R: RealScalar>(
    m: i32,
    n: i32,
    a: &mut FortranArray<T>,
    lda: i32,
    tau: &mut FortranArray<T>,
    work: &mut FortranArray<T>,
    larfg: Larfg<T>,
    larf1f: Larf1f<T>,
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
    let idx = |row: usize, col: usize| col * ldau + row;

    let a_data = a.get_data_mut();
    let tau_data = tau.get_data_mut();

    for i in 0..k {
        // Generate H(i) to annihilate A(i+1:m, i).
        let mut alpha = a_data[idx(i, i)];
        let mut taui = T::zero();
        let xlen = mu - i - 1;
        with_slice_mut(a_data, idx(i + 1, i), xlen, |x| {
            larfg(m - i as i32, &mut alpha, x, 1, &mut taui);
            Ok(())
        })?;
        a_data[idx(i, i)] = alpha;
        tau_data[i] = taui;

        if i < nu - 1 {
            // Apply H(i) (or H(i)^H, for complex) to A(i:m, i+1:n) from the
            // left. `v`'s first entry (A(i,i), holding R's freshly-computed
            // diagonal, not 1) is included but never read by `larf1f`.
            let vlen = mu - i;
            let v = view(a_data, idx(i, i), vlen);
            let m_left = (mu - i) as i32;
            let n_left = (nu - i - 1) as i32;
            let c_offset = idx(i, i + 1);
            let c_len = ldau * (nu - i - 2) + vlen; // true footprint, not `ldau * n_left`
            with_slice_mut2d(a_data, c_offset, c_len, ldau, |c| {
                larf1f(
                    Side::Left,
                    m_left,
                    n_left,
                    &v,
                    1,
                    taui.conjugate(),
                    c,
                    lda,
                    work,
                )
            })?;
        }
    }

    Ok(())
}
