//! Generates an orthogonal/unitary matrix `Q` from an LQ factorization
//! (unblocked, Level 2).
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! Generates an `m` by `n` matrix `Q` with orthonormal rows, defined as the
//! first `m` rows of `H(k) ... H(2) H(1)`, the product of `k` elementary
//! reflectors of order `n` as returned by [`crate::gelq2`].
//!
//! The real forms are named `*ORGL2` (orthogonal); the complex forms are
//! named `*UNGL2` (unitary) — the same name-root split [`crate::org2r`]
//! already documents for the QR-family mirror of this routine, so this crate
//! exports `sorgl2`/`dorgl2`/`cungl2`/`zungl2` rather than `?orgl2`.
//!
//! # Arguments
//! - `m`: The number of rows of `Q`. `m >= 0`.
//! - `n`: The number of columns of `Q`. `n >= m`.
//! - `k`: The number of elementary reflectors. `m >= k >= 0`.
//! - `a`: On entry, rows `1..=k` hold the reflector vectors as returned by
//!   `gelq2`/`gelqf`; on exit, the `m` by `n` matrix `Q`.
//! - `lda`: Leading dimension of `a`, `>= max(1, m)`.
//! - `tau`: `tau[i]` is `H(i)`'s scalar factor, dimension `k`.
//! - `work`: Scratch space, dimension `m`.
//!
//! # Errors
//! Validates `m`, `n`, `k`, `lda` exactly as the reference does, in the same
//! order, and forwards whatever [`crate::larf1f`] reports for internal
//! `m`/`n`/`ldc` values the checks above already rule out going invalid.
//!
//! # Note
//! `org2r`'s reflectors run down a column, so its `*SCAL`/`*LARF1F` calls use
//! unit stride; `orgl2`'s run *along a row* instead, exactly the access
//! pattern [`crate::gelq2`] already found costs `O(n²)` per iteration through
//! a naively-copied strided view. `V`'s tail (`A(i, i+1..n)`) and the `-tau`
//! scale target are both gathered into a compact unit-stride buffer via
//! [`crate::larft_lvl2::gather_strided`] instead, mutated there, and scattered
//! back — the same fix `gelq2` needed, applied from the start here rather
//! than rediscovered.
//!
//! The complex forms diverge the way `gelq2`'s did, not the way `org2r`'s
//! did: `ZUNGL2`/`CUNGL2` bracket *both* the `ZLARF1F` call and the `ZSCAL`
//! call in `ZLACGV(N-I, A(I,I+1), LDA)` — conjugating the row tail before
//! doing anything with it and conjugating it back after, rather than just
//! conjugating `TAU(I)` at the call site the way `org2r`'s columns could.
//! `Scalar::conjugate` is the identity for real types, so unconditionally
//! conjugating the gathered buffer reduces to the real reference's total
//! absence of that step, and one generic kernel still serves all four
//! precisions. `TAU(I)` itself is conjugated only for the `*LARF1F` call and
//! the final diagonal set (`A(I,I) = 1 - conj(tau)`) — the `*SCAL` call uses
//! plain, unconjugated `TAU(I)`, confirmed from the reference source rather
//! than assumed uniform. This function is part of the LAPACK library.

use fortran_array::prelude::*;

use crate::error::{LapackError, Result};
use crate::larf1f::larf1f_s;
use crate::larft_lvl2::gather_strided;
use crate::options::{Side, Trans};

/// Real Single Precision implementation of `orgl2`
///
/// # Errors
///
/// See the module docs.
pub fn sorgl2(
    m: i32,
    n: i32,
    k: i32,
    a: &mut FortranArray<f32>,
    lda: i32,
    tau: &FortranArray<f32>,
    work: &mut FortranArray<f32>,
) -> Result<()> {
    orgl2(m, n, k, a, lda, tau, work)
}

/// Real Double Precision implementation of `orgl2`
///
/// # Errors
///
/// See the module docs.
pub fn dorgl2(
    m: i32,
    n: i32,
    k: i32,
    a: &mut FortranArray<f64>,
    lda: i32,
    tau: &FortranArray<f64>,
    work: &mut FortranArray<f64>,
) -> Result<()> {
    orgl2(m, n, k, a, lda, tau, work)
}

/// Complex Single Precision implementation of `ungl2`
///
/// # Errors
///
/// See the module docs.
pub fn cungl2(
    m: i32,
    n: i32,
    k: i32,
    a: &mut FortranArray<num_core::complex::Complex<f32>>,
    lda: i32,
    tau: &FortranArray<num_core::complex::Complex<f32>>,
    work: &mut FortranArray<num_core::complex::Complex<f32>>,
) -> Result<()> {
    orgl2(m, n, k, a, lda, tau, work)
}

/// Complex Double Precision implementation of `ungl2`
///
/// # Errors
///
/// See the module docs.
pub fn zungl2(
    m: i32,
    n: i32,
    k: i32,
    a: &mut FortranArray<num_core::complex::Complex<f64>>,
    lda: i32,
    tau: &FortranArray<num_core::complex::Complex<f64>>,
    work: &mut FortranArray<num_core::complex::Complex<f64>>,
) -> Result<()> {
    orgl2(m, n, k, a, lda, tau, work)
}

/// Generic kernel, shared by all four precisions.
#[allow(
    clippy::too_many_arguments,
    clippy::cast_sign_loss,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap
)]
fn orgl2<T: Scalar<Real = R> + Number + std::ops::Neg<Output = T>, R: RealScalar>(
    m: i32,
    n: i32,
    k: i32,
    a: &mut FortranArray<T>,
    lda: i32,
    tau: &FortranArray<T>,
    work: &mut FortranArray<T>,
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
    if m <= 0 {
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

    // Initialise rows k+1:m to rows of the identity.
    if ku < mu {
        let a_data = a.get_data_mut();
        for j in 0..nu {
            for l in ku..mu {
                a_data[vidx(l, j)] = zero;
            }
            if j >= ku && j < mu {
                a_data[vidx(j, j)] = one;
            }
        }
    }

    for ii in (0..ku).rev() {
        let i1 = ii + 1; // 1-based I
        let taui = tau_data[ii];
        let taui_conj = taui.conjugate();

        if i1 < nu {
            // `larf1f`'s `v(1) = 1` convention means it indexes its `v`
            // argument up to `n` (here `nn = nu - ii`), even though it never
            // reads position 1 -- so `buf` is gathered starting at the
            // diagonal (`buf[0]`, a placeholder never read by `larf1f` and
            // never conjugated/scaled by the reference either) through the
            // tail (`buf[1..]`, the only part `*LACGV`/`*SCAL` touch).
            let vlen = nu - ii;
            let mut buf = gather_strided(a.get_data(), vidx(ii, ii), vlen, ldau);
            for v in &mut buf.get_data_mut()[1..] {
                *v = v.conjugate();
            }

            if i1 < mu {
                let mm = (mu - i1) as i32;
                let nn = vlen as i32;
                let trans = if size_of::<T>() == size_of::<R>() {
                    Trans::Transpose
                } else {
                    Trans::ConjugateTranspose
                };
                larf1f_s(
                    Side::Right,
                    mm,
                    nn,
                    buf.get_data(),
                    0,
                    1,
                    taui_conj,
                    a.get_data_mut(),
                    vidx(i1, ii),
                    lda,
                    work.get_data_mut(),
                    trans,
                )?;
            }

            // Unary negation, not `zero - taui`: `taui` can be exactly zero
            // here (no `TAU(I) == 0` skip guard), and `0.0 - 0.0 = +0.0`
            // while `-(0.0) = -0.0` -- the same `-0.0` trap `org2r` already
            // hit, guarded against here from the start.
            let negtau = -taui;
            for v in &mut buf.get_data_mut()[1..] {
                *v *= negtau; // -TAU(I), unconjugated, matching the reference's *SCAL call.
            }
            for v in &mut buf.get_data_mut()[1..] {
                *v = v.conjugate();
            }

            let a_data = a.get_data_mut();
            for (c, &v) in buf.get_data()[1..].iter().enumerate() {
                a_data[vidx(ii, ii + 1) + c * ldau] = v;
            }
        }
        a.get_data_mut()[vidx(ii, ii)] = one - taui_conj;

        // Set A(i,1:i-1) to zero.
        let a_data = a.get_data_mut();
        for l in 0..ii {
            a_data[vidx(ii, l)] = zero;
        }
    }
    Ok(())
}
