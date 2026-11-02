//! Computes the Cholesky factorization of a positive definite matrix
//! (unblocked, Level 2).
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! `potf2` computes the Cholesky factorization of a real symmetric (complex
//! Hermitian) positive definite matrix `A`:
//!
//! ```text
//! A = Uᴴ * U,  if uplo = Upper
//! A = L * Lᴴ,  if uplo = Lower
//! ```
//!
//! where `U` is upper triangular and `L` is lower triangular. This is the
//! unblocked Level 2 BLAS version — the panel kernel a blocked `potrf` calls
//! once per panel.
//!
//! # Arguments
//! - `uplo`: Which triangle of `A` is stored (and which factor is produced).
//! - `n`: The order of `A`. `n >= 0`.
//! - `a`: The `n` by `n` matrix (mutable), referenced only in the triangle
//!   `uplo` selects. On exit, if `Ok(0)`, the factor `U` or `L`.
//! - `lda`: Leading dimension of `A`, `>= max(1, n)`.
//!
//! # Errors
//! Returns [`LapackError`](crate::error::LapackError) if `n < 0` or
//! `lda < max(1, n)`.
//!
//! # Returns
//! `Ok(0)` on success. `Ok(k)` with `k > 0` means the leading principal
//! minor of order `k` is not positive (or produced a NaN) — the
//! factorization could not be completed (a numerical outcome, not a
//! rejected argument, so it travels in `Ok` rather than `Err`, matching
//! [`crate::getf2`]'s positive-`INFO` convention).
//!
//! # Note
//! Every dot product and scale below operates on rows/columns that are
//! themselves slices of `A`, so — for exactly the reason documented on
//! [`crate::getf2`] — they're written against copied views rather than the
//! public `dot`/`scal` families' `&FortranArray` parameters, which would
//! silently operate on a copy instead of `A` itself for anything requiring
//! mutation. The diagonal (both triangles) reduces to a single (conjugated,
//! for the complex forms) dot product computed just once per outer step, so
//! it's cheapest to call `crate::blas`'s own `dot`/`dotc` kernel on a copied
//! read-only view — nothing there needs to write back, and the copy is O(1)
//! amortised. `Uplo::Upper`'s row update is the *same* dot product, but
//! computed once per target column — `O(n)` times per outer step — so it's
//! inlined directly over `a.get_data_mut()` instead: same accumulation
//! (`sum = 0; sum += conj(x_i)*y_i`, ascending `i`), just without paying for
//! a `FortranArray` copy on every one of the `O(n^2)` calls that would
//! otherwise make. `Uplo::Lower`'s column update can't use a dot product at
//! all, at any cost: the reference's `*GEMV('No transpose', ...)` accumulates
//! it as `n-j-1` separate rank-1 updates (`Y := Y + (alpha*x(j2))*A(:,j2)`,
//! interleaved rather than reduced once at the end), which is a *different*
//! rounding from `Y := Y + alpha*dot(...)` despite being the same sum in
//! exact arithmetic — so that loop is written out by hand instead, matching
//! the reference's own accumulation order term by term. This function is
//! part of the LAPACK library.

use fortran_array::prelude::*;

use crate::error::{LapackError, Result};
use crate::options::Uplo;

/// Real Single Precision implementation of potf2
///
/// # Errors
///
/// This function validates its arguments.
pub fn spotf2(uplo: Uplo, n: i32, a: &mut FortranArray<f32>, lda: i32) -> Result<i32> {
    potf2(uplo, n, a, lda)
}

/// Real Double Precision implementation of potf2
///
/// # Errors
///
/// This function validates its arguments.
pub fn dpotf2(uplo: Uplo, n: i32, a: &mut FortranArray<f64>, lda: i32) -> Result<i32> {
    potf2(uplo, n, a, lda)
}

/// Complex Single Precision implementation of potf2
///
/// # Errors
///
/// This function validates its arguments.
pub fn cpotf2(
    uplo: Uplo,
    n: i32,
    a: &mut FortranArray<num_core::complex::Complex<f32>>,
    lda: i32,
) -> Result<i32> {
    potf2(uplo, n, a, lda)
}

/// Complex Double Precision implementation of potf2
///
/// # Errors
///
/// This function validates its arguments.
pub fn zpotf2(
    uplo: Uplo,
    n: i32,
    a: &mut FortranArray<num_core::complex::Complex<f64>>,
    lda: i32,
) -> Result<i32> {
    potf2(uplo, n, a, lda)
}

/// Generic kernel, shared by all four precisions.
///
/// Every dot product and scale below operates on rows/columns that are
/// themselves slices of `A`, and — per the reason documented on
/// [`crate::getf2`] (`FortranArray::new` copies, so a public `dot`/`scal`
/// call on a wrapped sub-view can't write back through it) — every one of
/// them is written out as a direct loop over `a.get_data_mut()`/`a.get_data()`
/// rather than calling the public `dot`/`scal` families. Two are worth
/// spelling out because they reproduce a *specific* accumulation, not just
/// "a dot product" or "a scale":
///
/// - **The diagonal and `Uplo::Upper`'s row update** both reduce to
///   `sum = 0; sum += conj(x_i)*y_i` ascending `i` (real forms: conjugation
///   is the identity) — exactly `crate::blas::dot`'s own kernel, just
///   inlined so the row update's `O(n)`-per-outer-step, `O(n^2)`-total calls
///   don't each pay for a `FortranArray` copy.
/// - **`Uplo::Lower`'s column update** cannot be a dot product at any cost:
///   the reference's `*GEMV('No transpose', ...)` accumulates it as
///   `n-j-1` separate rank-1 terms (`Y := Y + (alpha*x(j2))*A(:,j2)`,
///   interleaved rather than reduced once at the end), which is a
///   *different* rounding from `Y := Y + alpha*dot(...)` despite being the
///   same sum in exact arithmetic — so that loop is written out term by
///   term, matching the reference's own accumulation order.
///
/// The `usize -> i32` casts below are lossless: every index/length here is
/// bounded by `nu`, which is `n.unsigned_abs()` of the original `i32 n`.
#[allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
pub(crate) fn potf2<T: Scalar<Real = R> + Number + core::ops::MulAssign<R>, R: RealScalar>(
    uplo: Uplo,
    n: i32,
    a: &mut FortranArray<T>,
    lda: i32,
) -> Result<i32> {
    if n < 0 {
        return Err(LapackError::invalid_argument(2, "N must be non-negative"));
    }
    if lda < 1.max(n) {
        return Err(LapackError::invalid_argument(
            4,
            "LDA must be at least max(1, N)",
        ));
    }
    if n == 0 {
        return Ok(0);
    }

    let nu = n.unsigned_abs() as usize;
    let ldau = lda.unsigned_abs() as usize;
    let mut info: i32 = 0;

    match uplo {
        Uplo::Upper => {
            for j in 0..nu {
                let a_data = a.get_data_mut();
                let mut d = T::zero();
                for i in 0..j {
                    let v = a_data[j * ldau + i];
                    d += v.conjugate() * v;
                }
                let ajj_val = a_data[j * ldau + j].real_part() - d.real_part();
                if ajj_val <= R::zero() || ajj_val.is_nan() {
                    a_data[j * ldau + j] = T::from_real(ajj_val);
                    info = (j + 1) as i32;
                    break;
                }
                let ajj = ajj_val.sqrt();
                a_data[j * ldau + j] = T::from_real(ajj);

                if j + 1 < nu {
                    let rowlen = nu - j - 1;
                    // A(j,col) -= sum_i conj(A(i,j))*A(i,col): the same
                    // accumulation `*dot`/`*dotc` computes, inlined directly
                    // since it runs once per target column -- O(n) times
                    // per outer step, O(n^2) calls total.
                    let (left, right) = a_data.split_at_mut((j + 1) * ldau);
                    let cj = &left[j * ldau..][..j];
                    for k in 0..rowlen {
                        let col = &mut right[k * ldau..];
                        let mut sum = T::zero();
                        for (x, y) in cj.iter().zip(&col[..j]) {
                            sum += x.conjugate() * *y;
                        }
                        col[j] -= sum;
                    }
                    let inv = R::one() / ajj;
                    for k in 0..rowlen {
                        a_data[(j + 1 + k) * ldau + j] *= inv;
                    }
                }
            }
        }
        Uplo::Lower => {
            for j in 0..nu {
                let a_data = a.get_data_mut();
                let mut d = T::zero();
                for k in 0..j {
                    let v = a_data[k * ldau + j];
                    d += v.conjugate() * v;
                }
                let ajj_val = a_data[j * ldau + j].real_part() - d.real_part();
                if ajj_val <= R::zero() || ajj_val.is_nan() {
                    a_data[j * ldau + j] = T::from_real(ajj_val);
                    info = (j + 1) as i32;
                    break;
                }
                let ajj = ajj_val.sqrt();
                a_data[j * ldau + j] = T::from_real(ajj);

                if j + 1 < nu {
                    let rows = nu - j - 1;
                    // A(j+1:n, j) -= sum_{j2<j} conj(A(j, j2)) * A(j+1:n, j2),
                    // one rank-1 term at a time -- see the module note on why
                    // this can't be a single dot product.
                    let (left, right) = a_data.split_at_mut(j * ldau);
                    let y = &mut right[j + 1..][..rows];
                    for j2 in 0..j {
                        let rowval = left[j2 * ldau + j].conjugate();
                        let x = &left[j2 * ldau + j + 1..][..rows];
                        for (yv, xv) in y.iter_mut().zip(x) {
                            *yv -= rowval * *xv;
                        }
                    }
                    let inv = R::one() / ajj;
                    for v in &mut a_data[j * ldau + j + 1..][..rows] {
                        *v *= inv;
                    }
                }
            }
        }
    }
    Ok(info)
}
