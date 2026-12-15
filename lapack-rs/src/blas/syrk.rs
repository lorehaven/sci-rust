//! Symmetric rank-k update: `syrk`.
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! `syrk` performs one of the symmetric rank-k operations
//!
//! ```text
//! C := alpha * A * Aᵀ + beta * C,   or   C := alpha * Aᵀ * A + beta * C,
//! ```
//!
//! where `alpha` and `beta` are scalars, `C` is an `n` by `n` symmetric matrix
//! and `A` is `n` by `k` (first form) or `k` by `n` (second form). Only the
//! triangle named by `uplo` is referenced and updated.
//!
//! # Arguments
//! - `uplo`: Which triangle of `C` is written, [`Uplo::Upper`] or [`Uplo::Lower`].
//! - `trans`: [`Trans::NoTranspose`] for `A*Aᵀ`, otherwise `Aᵀ*A`. For the
//!   complex variants [`Trans::ConjugateTranspose`] is rejected (a symmetric —
//!   not Hermitian — update is not defined for it); for the real variants it is
//!   accepted and behaves as [`Trans::Transpose`].
//! - `n`: The order of `C`. Must be `>= 0`.
//! - `k`: The inner dimension (columns of `A` for `N`, rows otherwise). `>= 0`.
//! - `alpha`, `beta`: The scalars.
//! - `a`: The matrix `A`, column-major.
//! - `lda`: Leading dimension of `a`. At least `max(1, n)` for `N`, else
//!   `max(1, k)`.
//! - `c`: The `n` by `n` symmetric matrix `C` (mutable); only the `uplo`
//!   triangle is referenced.
//! - `ldc`: Leading dimension of `c`. Must be at least `max(1, n)`.
//!
//! # Notes
//! This is a Level 3 BLAS routine.

use fortran_array::prelude::*;

use crate::blas::dots::for_each_dot;
use crate::blas::kernel;
use crate::error::{LapackError, Result};
use crate::options::{Trans, Uplo};

/// Real Single Precision symmetric rank-k update.
///
/// # Errors
///
/// This function validates its arguments.
pub fn ssyrk(
    uplo: Uplo,
    trans: Trans,
    n: i32,
    k: i32,
    alpha: f32,
    a: &impl AsMat<f32>,
    lda: i32,
    beta: f32,
    c: &mut impl AsMatMut<f32>,
    ldc: i32,
) -> Result<()> {
    let a = &a.as_mat();
    let c = &mut c.as_mat_mut();
    syrk(
        trans == Trans::NoTranspose,
        uplo == Uplo::Upper,
        n,
        k,
        alpha,
        a,
        lda,
        beta,
        c,
        ldc,
    )
}

/// Real Double Precision symmetric rank-k update.
///
/// # Errors
///
/// This function validates its arguments.
pub fn dsyrk(
    uplo: Uplo,
    trans: Trans,
    n: i32,
    k: i32,
    alpha: f64,
    a: &impl AsMat<f64>,
    lda: i32,
    beta: f64,
    c: &mut impl AsMatMut<f64>,
    ldc: i32,
) -> Result<()> {
    let a = &a.as_mat();
    let c = &mut c.as_mat_mut();
    syrk(
        trans == Trans::NoTranspose,
        uplo == Uplo::Upper,
        n,
        k,
        alpha,
        a,
        lda,
        beta,
        c,
        ldc,
    )
}

/// Complex Single Precision symmetric rank-k update.
///
/// # Errors
///
/// This function validates its arguments. `trans = ConjugateTranspose` is
/// rejected (`INFO = -2`), as the reference does for the complex variant.
pub fn csyrk(
    uplo: Uplo,
    trans: Trans,
    n: i32,
    k: i32,
    alpha: num_core::complex::Complex<f32>,
    a: &impl AsMat<num_core::complex::Complex<f32>>,
    lda: i32,
    beta: num_core::complex::Complex<f32>,
    c: &mut impl AsMatMut<num_core::complex::Complex<f32>>,
    ldc: i32,
) -> Result<()> {
    let a = &a.as_mat();
    let c = &mut c.as_mat_mut();
    if trans == Trans::ConjugateTranspose {
        return Err(LapackError::invalid_argument(
            2,
            "TRANS must be N or T for complex SYRK",
        ));
    }
    syrk(
        trans == Trans::NoTranspose,
        uplo == Uplo::Upper,
        n,
        k,
        alpha,
        a,
        lda,
        beta,
        c,
        ldc,
    )
}

/// Complex Double Precision symmetric rank-k update.
///
/// # Errors
///
/// This function validates its arguments. `trans = ConjugateTranspose` is
/// rejected (`INFO = -2`), as the reference does for the complex variant.
pub fn zsyrk(
    uplo: Uplo,
    trans: Trans,
    n: i32,
    k: i32,
    alpha: num_core::complex::Complex<f64>,
    a: &impl AsMat<num_core::complex::Complex<f64>>,
    lda: i32,
    beta: num_core::complex::Complex<f64>,
    c: &mut impl AsMatMut<num_core::complex::Complex<f64>>,
    ldc: i32,
) -> Result<()> {
    let a = &a.as_mat();
    let c = &mut c.as_mat_mut();
    if trans == Trans::ConjugateTranspose {
        return Err(LapackError::invalid_argument(
            2,
            "TRANS must be N or T for complex SYRK",
        ));
    }
    syrk(
        trans == Trans::NoTranspose,
        uplo == Uplo::Upper,
        n,
        k,
        alpha,
        a,
        lda,
        beta,
        c,
        ldc,
    )
}

/// `n * n * k` from which the no-transpose form goes through the tiled kernel: below it, setting the tiles up costs
/// more than they save.
const TILED: usize = 1 << 20;

pub(crate) fn syrk<N: Number + Scalar>(
    nota: bool,
    upper: bool,
    n: i32,
    k: i32,
    alpha: N,
    a: &impl AsMat<N>,
    lda: i32,
    beta: N,
    c: &mut impl AsMatMut<N>,
    ldc: i32,
) -> Result<()> {
    let a = &a.as_mat();
    let c = &mut c.as_mat_mut();
    let nrowa = if nota { n } else { k };

    if n < 0 {
        return Err(LapackError::invalid_argument(3, "N must be non-negative"));
    }
    if k < 0 {
        return Err(LapackError::invalid_argument(4, "K must be non-negative"));
    }
    if lda < 1.max(nrowa) {
        return Err(LapackError::invalid_argument(7, "LDA is too small for A"));
    }
    if ldc < 1.max(n) {
        return Err(LapackError::invalid_argument(
            10,
            "LDC must be at least max(1, N)",
        ));
    }

    // Quick return if possible.
    if n == 0 || ((alpha == N::zero() || k == 0) && beta == N::one()) {
        return Ok(());
    }

    // The row range of the referenced triangle in column j.
    let rng = |j: i32| if upper { (1, j) } else { (j, n) };

    if alpha == N::zero() {
        for j in 1..=n {
            let (lo, hi) = rng(j);
            if beta == N::zero() {
                for i in lo..=hi {
                    c[(i, j)] = N::zero();
                }
            } else {
                for i in lo..=hi {
                    c[(i, j)] = beta * c[(i, j)];
                }
            }
        }
        return Ok(());
    }

    if nota {
        // C := alpha*A*Aᵀ + beta*C. The referenced part of column j of C and
        // the corresponding rows of column l of A are contiguous, so the inner
        // update is an element-wise AXPY the optimiser vectorises. Operation
        // order matches the indexed form, so the result stays bit-for-bit
        // identical; the beta scaling is inlined to keep one mutable borrow.
        let (ldau, ldcu) = (lda.unsigned_abs() as usize, ldc.unsigned_abs() as usize);
        let a_data = a.get_data();
        let c_data = c.get_data_mut();
        let (nu, ku) = (n.unsigned_abs() as usize, k.unsigned_abs() as usize);
        if nu * nu * ku >= TILED {
            for j in 0..nu {
                let (r0, r1) = if upper { (0, j + 1) } else { (j, nu) };
                let c_col = &mut c_data[j * ldcu + r0..j * ldcu + r1];
                if beta == N::zero() {
                    c_col.fill(N::zero());
                } else if beta != N::one() {
                    for ci in c_col.iter_mut() {
                        *ci = beta * *ci;
                    }
                }
            }
            // Guard as the reference does: skipping preserves a stored `-0.0` that `c + temp*0` would flip.
            kernel::triangle::<N>(
                upper,
                (nu, ku),
                |l, lo, hi| &a_data[l * ldau + lo..l * ldau + hi],
                |l, j| {
                    let ajl = a_data[l * ldau + j];
                    (ajl != N::zero()).then(|| alpha * ajl)
                },
                c_data,
                ldcu,
            );
            return Ok(());
        }
        for j in 1..=n {
            let (lo, hi) = rng(j);
            let j0 = (j - 1).unsigned_abs() as usize;
            let lo0 = (lo - 1).unsigned_abs() as usize;
            let hi0 = hi.unsigned_abs() as usize;
            let jc = j0 * ldcu;
            let c_col = &mut c_data[jc + lo0..jc + hi0];
            if beta == N::zero() {
                for ci in c_col.iter_mut() {
                    *ci = N::zero();
                }
            } else if beta != N::one() {
                for ci in c_col.iter_mut() {
                    *ci = beta * *ci;
                }
            }
            // Four values of `l` per pass over the column when none of them is
            // skipped: each element takes its updates in `l` order while it is
            // in a register, as one `l` at a time would apply them.
            let len = hi0 - lo0;
            let mut l = 1;
            while l + 3 <= k {
                let ja = (l - 1).unsigned_abs() as usize * ldau;
                let ajl = [
                    a_data[ja + j0],
                    a_data[ja + ldau + j0],
                    a_data[ja + 2 * ldau + j0],
                    a_data[ja + 3 * ldau + j0],
                ];
                if ajl.iter().all(|&v| v != N::zero()) {
                    let temps = ajl.map(|v| alpha * v);
                    let a0 = &a_data[ja + lo0..][..len];
                    let a1 = &a_data[ja + ldau + lo0..][..len];
                    let a2 = &a_data[ja + 2 * ldau + lo0..][..len];
                    let a3 = &a_data[ja + 3 * ldau + lo0..][..len];
                    for i in 0..len {
                        let mut x = c_col[i];
                        x += temps[0] * a0[i];
                        x += temps[1] * a1[i];
                        x += temps[2] * a2[i];
                        x += temps[3] * a3[i];
                        c_col[i] = x;
                    }
                    l += 4;
                    continue;
                }
                // a zero among them: take one `l` and re-test from the next
                let ajl0 = ajl[0];
                if ajl0 != N::zero() {
                    let temp = alpha * ajl0;
                    let a_col = &a_data[ja + lo0..ja + hi0];
                    for (ci, &ail) in c_col.iter_mut().zip(a_col) {
                        *ci += temp * ail;
                    }
                }
                l += 1;
            }
            while l <= k {
                let ja = (l - 1).unsigned_abs() as usize * ldau;
                // Guard as the reference does: skipping preserves a stored
                // `-0.0` that `c + temp*0` would flip.
                let ajl = a_data[ja + j0];
                if ajl != N::zero() {
                    let temp = alpha * ajl;
                    let a_col = &a_data[ja + lo0..ja + hi0];
                    for (ci, &ail) in c_col.iter_mut().zip(a_col) {
                        *ci += temp * ail;
                    }
                }
                l += 1;
            }
        }
    } else {
        // C := alpha*Aᵀ*A + beta*C. Each entry is a dot product of two columns
        // of A (see `dots`); large blocks of them are turned into column
        // updates as in `gemm`.
        let nu = n.unsigned_abs() as usize;
        let ldcu = ldc.unsigned_abs() as usize;
        let (ku, ldau) = (k.unsigned_abs() as usize, lda.unsigned_abs() as usize);
        let a_data = a.get_data();
        // Columns are taken in groups: the rows that all of a group reference can go through the tiled kernel, those of
        // the small triangle beside the diagonal are plain dot products.
        let width = kernel::group_width::<N>();
        let group = |j0: usize| {
            let w = width.min(nu - j0);
            // Rows `lo..hi` common to the group.
            let (lo, hi) = if upper { (0, j0 + 1) } else { (j0 + w - 1, nu) };
            (w, lo, hi)
        };
        // Rows of column `j0 + q` outside the common ones.
        let rest = |j0: usize, w: usize, q: usize| {
            if upper {
                (j0 + 1, j0 + q + 1)
            } else {
                (j0 + q, j0 + w - 1)
            }
        };
        let combine = |temp: N, c: N| {
            if beta == N::zero() {
                alpha * temp
            } else {
                alpha * temp + beta * c
            }
        };
        let at = if kernel::pays_to_transpose(nu, nu, ku) {
            kernel::transpose(a_data, ldau, (ku, nu), false)
        } else {
            Vec::new()
        };
        let mut temp = Vec::new();
        for j0 in (0..nu).step_by(width) {
            let (w, lo, hi) = group(j0);
            let rows = hi - lo;
            let tiled = !at.is_empty() && rows >= 8;
            for q in 0..w {
                let j = j0 + q;
                let (r0, r1) = if tiled {
                    rest(j0, w, q)
                } else if upper {
                    (0, j + 1)
                } else {
                    (j, nu)
                };
                for_each_dot(
                    a_data,
                    ldau,
                    ku,
                    false,
                    a_data,
                    j * ldau,
                    1,
                    false,
                    r0,
                    r1,
                    |i, t| {
                        let ij = (i + 1, j + 1);
                        c[ij] = combine(t, c[ij]);
                    },
                );
            }
            if tiled {
                temp.clear();
                temp.resize(rows * w, N::zero());
                kernel::update::<N, false>(
                    (rows, w, ku),
                    |l| &at[l * nu + lo..l * nu + hi],
                    |l, q| Some(a_data[(j0 + q) * ldau + l]),
                    &mut temp,
                    rows,
                );
                let c_data = c.get_data_mut();
                for (q, t) in temp.chunks_exact(rows).enumerate() {
                    let jc = (j0 + q) * ldcu;
                    for (ci, &ti) in c_data[jc + lo..jc + hi].iter_mut().zip(t) {
                        *ci = combine(ti, *ci);
                    }
                }
            }
        }
    }

    Ok(())
}
