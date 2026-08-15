//! Generates an orthogonal/unitary matrix `Q` from a QR factorization
//! (unblocked, Level 2).
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! Generates an `m` by `n` matrix `Q` with orthonormal columns, defined as
//! the first `n` columns of `H(1) H(2) ... H(k)`, the product of `k`
//! elementary reflectors of order `m` as returned by [`crate::geqr2`].
//!
//! The real forms are named `*ORG2R` (orthogonal); the complex forms are
//! named `*UNG2R` (unitary) — a different name root, not the usual
//! same-name-across-precisions pattern, so this crate exports `sorg2r`/
//! `dorg2r`/`cung2r`/`zung2r` rather than `?org2r` for all four. Both name
//! families dispatch to the same `ISPEC`/`NAME`-matched entries in
//! [`crate::ilaenv`]'s table (its own `SUBNAM(2:3) = "OR"` check explicitly
//! covers both roots for this specific family — see that module's notes).
//!
//! # Arguments
//! - `m`: The number of rows of `Q`. `m >= 0`.
//! - `n`: The number of columns of `Q`. `m >= n >= 0`.
//! - `k`: The number of elementary reflectors. `n >= k >= 0`.
//! - `a`: On entry, columns `1..=k` hold the reflector vectors as returned
//!   by `geqr2`/`geqrf`; on exit, the `m` by `n` matrix `Q`.
//! - `lda`: Leading dimension of `a`, `>= max(1, m)`.
//! - `tau`: `tau[i]` is `H(i)`'s scalar factor, dimension `k`.
//! - `work`: Scratch space, dimension `n`.
//!
//! # Errors
//! Validates `m`, `n`, `k`, `lda` exactly as the reference does, in the same
//! order (so [`crate::error::LapackError::info`] lines up), and forwards
//! whatever [`crate::larf1f`] reports for internal `m`/`n`/`ldc` values the
//! reference does not additionally check — those can't actually go invalid
//! given the checks above, so this is a defensive forward, not a real
//! failure path.
//!
//! # Note
//! `A(i,i)` is passed straight through as `V`'s base pointer for the
//! `larf1f` call even though the algorithm never wrote a literal `1` there —
//! `larf1f`'s `v(1) = 1` convention means it's never actually read, only the
//! tail below it. The trailing `*SCAL`/zero-fill steps mutate `A`'s column
//! `i` *after* that column has already been copied out as `V`'s read-only
//! input for the same iteration, so — unlike `larft_lvl2`'s truly aliased
//! `T` self-application — there's no live overlap to protect against; those
//! steps are still done as direct element-wise loops rather than through the
//! public `scal`, since a per-element multiply with no accumulation is
//! bit-identical either way and the direct form skips a needless copy round
//! trip. Only the `C` block `larf1f` mutates (a disjoint *column* range of
//! the same `A`, not aliased with `V`) needs the copy-out/mutate/copy-back
//! treatment, since `FortranArray::new` always copies and `larf1f` needs an
//! owned `&mut FortranArray` distinct from `V`'s. This function is part of
//! the LAPACK library.

use fortran_array::prelude::*;

use crate::error::{LapackError, Result};
use crate::larf1f::{clarf1f, dlarf1f, slarf1f, zlarf1f};
use crate::larft_lvl2::view;
use crate::options::Side;

/// Real Single Precision implementation of `org2r`
///
/// # Errors
///
/// See the module docs.
pub fn sorg2r(
    m: i32,
    n: i32,
    k: i32,
    a: &mut FortranArray<f32>,
    lda: i32,
    tau: &FortranArray<f32>,
    work: &mut FortranArray<f32>,
) -> Result<()> {
    org2r(m, n, k, a, lda, tau, work, slarf1f)
}

/// Real Double Precision implementation of `org2r`
///
/// # Errors
///
/// See the module docs.
pub fn dorg2r(
    m: i32,
    n: i32,
    k: i32,
    a: &mut FortranArray<f64>,
    lda: i32,
    tau: &FortranArray<f64>,
    work: &mut FortranArray<f64>,
) -> Result<()> {
    org2r(m, n, k, a, lda, tau, work, dlarf1f)
}

/// Complex Single Precision implementation of `ung2r`
///
/// # Errors
///
/// See the module docs.
pub fn cung2r(
    m: i32,
    n: i32,
    k: i32,
    a: &mut FortranArray<num::complex::Complex<f32>>,
    lda: i32,
    tau: &FortranArray<num::complex::Complex<f32>>,
    work: &mut FortranArray<num::complex::Complex<f32>>,
) -> Result<()> {
    org2r(m, n, k, a, lda, tau, work, clarf1f)
}

/// Complex Double Precision implementation of `ung2r`
///
/// # Errors
///
/// See the module docs.
pub fn zung2r(
    m: i32,
    n: i32,
    k: i32,
    a: &mut FortranArray<num::complex::Complex<f64>>,
    lda: i32,
    tau: &FortranArray<num::complex::Complex<f64>>,
    work: &mut FortranArray<num::complex::Complex<f64>>,
) -> Result<()> {
    org2r(m, n, k, a, lda, tau, work, zlarf1f)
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

/// Applies `f` to the `(lda, cols)`-shaped block of `data` starting at
/// 0-based `offset`, through a copy (`larf1f`'s `c` needs to be an owned
/// `&mut FortranArray` distinct from `v`'s, and `FortranArray::new` only
/// ever copies), writing the result back afterward. `offset`/the copied span
/// are clamped to `data.len()`, matching [`crate::larft_lvl2::view`]'s
/// established one-past-the-end safety.
fn with_block_mut<T: Number>(
    data: &mut [T],
    offset: usize,
    lda: usize,
    cols: usize,
    f: impl FnOnce(&mut FortranArray<T>) -> Result<()>,
) -> Result<()> {
    let offset = offset.min(data.len());
    let span = lda * cols.max(1);
    let end = (offset + span).min(data.len());
    let mut buf = FortranArray::new(&data[offset..end], &[lda, cols.max(1)]);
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
fn org2r<T: Scalar<Real = R> + Number + std::ops::Neg<Output = T>, R: RealScalar>(
    m: i32,
    n: i32,
    k: i32,
    a: &mut FortranArray<T>,
    lda: i32,
    tau: &FortranArray<T>,
    work: &mut FortranArray<T>,
    larf1f: Larf1f<T>,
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
    if n <= 0 {
        return Ok(());
    }

    let zero = T::zero();
    let one = T::one();
    let mu = m as usize;
    let nu = n as usize;
    let ku = k as usize;
    let ldau = lda as usize;
    let tau_data = tau.get_data();

    let vidx = |row: usize, col: usize| col * ldau + row;

    // Initialise columns k+1:n to columns of the identity.
    {
        let a_data = a.get_data_mut();
        for j in ku..nu {
            for l in 0..mu {
                a_data[vidx(l, j)] = zero;
            }
            a_data[vidx(j, j)] = one;
        }
    }

    for ii in (0..ku).rev() {
        let i1 = ii + 1; // 1-based I
        let taui = tau_data[ii];

        // Apply H(i) to A(i:m,i:n) from the left.
        if i1 < nu {
            let v = view(a.get_data(), vidx(ii, ii), mu - ii);
            let mm = (mu - ii) as i32;
            let nn = (nu - i1) as i32;
            with_block_mut(a.get_data_mut(), vidx(ii, ii + 1), ldau, nu - i1, |c| {
                larf1f(Side::Left, mm, nn, &v, 1, taui, c, lda, work)
            })?;
        }
        if i1 < mu {
            // Unary negation, not `zero - taui`: unlike `larft_lvl2`, this
            // routine has no `TAU(I) == 0` fast-path skip, so `taui` really
            // can be exactly zero here, and `0.0 - 0.0 = +0.0` while
            // `-(0.0) = -0.0` — the same `-0.0` trap this crate has hit
            // before, this time only reachable with a genuinely zero `tau`.
            let negtau = -taui;
            let a_data = a.get_data_mut();
            for row in (ii + 1)..mu {
                let idx = vidx(row, ii);
                a_data[idx] *= negtau;
            }
        }
        a.get_data_mut()[vidx(ii, ii)] = one - taui;

        // Set A(1:i-1,i) to zero.
        let a_data = a.get_data_mut();
        for l in 0..ii {
            a_data[vidx(l, ii)] = zero;
        }
    }
    Ok(())
}
