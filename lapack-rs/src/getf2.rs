//! Computes the LU factorization of a general matrix (unblocked, Level 2).
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! `getf2` computes an LU factorization of a general `m` by `n` matrix `A`
//! using partial pivoting with row interchanges:
//!
//! ```text
//! A = P * L * U
//! ```
//!
//! where `P` is a permutation matrix, `L` is unit lower triangular (lower
//! trapezoidal if `m > n`), and `U` is upper triangular (upper trapezoidal if
//! `m < n`). This is the right-looking Level 2 BLAS version of the
//! algorithm — the panel kernel a blocked `getrf` calls once per panel.
//!
//! # Arguments
//! - `m`: The number of rows of `A`. `m >= 0`.
//! - `n`: The number of columns of `A`. `n >= 0`.
//! - `a`: The `m` by `n` matrix (mutable). On exit, the factors `L` and `U`;
//!   `L`'s unit diagonal is not stored.
//! - `lda`: Leading dimension of `A`, `>= max(1, m)`.
//! - `ipiv`: Pivot indices (out), dimension `min(m, n)`. Row `i` was
//!   interchanged with row `ipiv[i]`.
//!
//! # Errors
//! Returns [`LapackError`](crate::error::LapackError) if `m < 0`, `n < 0`, or
//! `lda < max(1, m)`.
//!
//! # Returns
//! `Ok(0)` on success. `Ok(k)` with `k > 0` means `U(k,k)` is exactly zero —
//! the factorization completed, but `U` is exactly singular (matching the
//! reference's positive `INFO`, which is a numerical outcome rather than a
//! rejected argument, so it travels in the `Ok` value rather than `Err`).
//!
//! # Note
//! The trailing-submatrix rank-1 update (`A := A - x*yᵀ`, the reference's
//! `*GER`/`*GERU` call) is written out by hand here rather than calling the
//! public `ger`/`geru` — `x` is itself a column of `A`, so the update reads
//! and writes different columns of the *same* backing array, which the
//! `ger` family's `&FortranArray` parameters (always logically distinct
//! arrays in every other caller) can't express without copying. The
//! sub-diagonal column scale similarly can't call the public `rscl`/`csrscl`
//! family in place for the same reason — for the complex forms it copies the
//! column out, scales it through [`crate::rscl::zrscl`]/[`crate::rscl::crscl`]
//! (which need the reference's own considerably more intricate safe-division
//! algorithm, not worth re-deriving here), and copies it back; the real
//! forms scale in place directly, reproducing the reference's `SFMIN` guard
//! (multiply by a precomputed reciprocal when safe, divide element-wise
//! otherwise — these round differently, so both paths are kept). This
//! function is part of the LAPACK library.

use fortran_array::prelude::*;

use crate::blas::iamax::{icamax, idamax, isamax, izamax};
use crate::error::{LapackError, Result};
use crate::lamch::{MachineParam, dlamch, slamch};
use crate::rscl::{crscl, zrscl};

/// Real Single Precision implementation of getf2
///
/// # Errors
///
/// This function validates its arguments.
pub fn sgetf2(
    m: i32,
    n: i32,
    a: &mut FortranArray<f32>,
    lda: i32,
    ipiv: &mut FortranArray<i32>,
) -> Result<i32> {
    let sfmin = slamch(MachineParam::SafeMin);
    getf2(m, n, a, lda, ipiv, isamax, |ajj, col| {
        scale_column_real(ajj, col, sfmin);
    })
}

/// Real Double Precision implementation of getf2
///
/// # Errors
///
/// This function validates its arguments.
pub fn dgetf2(
    m: i32,
    n: i32,
    a: &mut FortranArray<f64>,
    lda: i32,
    ipiv: &mut FortranArray<i32>,
) -> Result<i32> {
    let sfmin = dlamch(MachineParam::SafeMin);
    getf2(m, n, a, lda, ipiv, idamax, |ajj, col| {
        scale_column_real(ajj, col, sfmin);
    })
}

/// Complex Single Precision implementation of getf2
///
/// # Errors
///
/// This function validates its arguments.
pub fn cgetf2(
    m: i32,
    n: i32,
    a: &mut FortranArray<num_core::complex::Complex<f32>>,
    lda: i32,
    ipiv: &mut FortranArray<i32>,
) -> Result<i32> {
    getf2(m, n, a, lda, ipiv, icamax, |ajj, col| {
        scale_column_complex(ajj, col, crscl);
    })
}

/// Complex Double Precision implementation of getf2
///
/// # Errors
///
/// This function validates its arguments.
pub fn zgetf2(
    m: i32,
    n: i32,
    a: &mut FortranArray<num_core::complex::Complex<f64>>,
    lda: i32,
    ipiv: &mut FortranArray<i32>,
) -> Result<i32> {
    getf2(m, n, a, lda, ipiv, izamax, |ajj, col| {
        scale_column_complex(ajj, col, zrscl);
    })
}

/// Scales a real sub-diagonal column by `1/ajj`, matching the reference's
/// `SFMIN` guard: a precomputed-reciprocal multiply when `ajj` is safely
/// invertible, an element-wise divide otherwise (they round differently).
fn scale_column_real<R: RealScalar>(ajj: R, col: &mut [R], sfmin: R) {
    if ajj.abs() >= sfmin {
        let inv = R::one() / ajj;
        for v in col.iter_mut() {
            *v *= inv;
        }
    } else {
        for v in col.iter_mut() {
            *v /= ajj;
        }
    }
}

/// Scales a complex sub-diagonal column by `1/ajj` via the reference's own
/// safe complex-reciprocal routine (`crscl`/`zrscl`) -- copied out and back
/// since that routine needs a real, owned `FortranArray`.
#[allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
fn scale_column_complex<T: Number>(
    ajj: T,
    col: &mut [T],
    rscl: fn(i32, T, &mut FortranArray<T>, i32),
) {
    let len = col.len();
    let mut view = FortranArray::new(col, &[len]);
    rscl(len as i32, ajj, &mut view, 1);
    col.copy_from_slice(view.get_data());
}

/// Generic kernel, shared by all four precisions. `iamax` is the
/// precision-specific index-of-largest-modulus BLAS routine (used, via a
/// copied read-only column view, for the pivot search); `scale_column`
/// scales the sub-diagonal part of the pivot column by `1/ajj` in place.
///
/// The `usize -> i32` casts below are lossless: every index/length here is
/// bounded by `mu`/`nu`, which are `m.unsigned_abs()`/`n.unsigned_abs()` of
/// the original `i32` arguments.
#[allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
fn getf2<T: Scalar<Real = R> + Number, R: RealScalar>(
    m: i32,
    n: i32,
    a: &mut FortranArray<T>,
    lda: i32,
    ipiv: &mut FortranArray<i32>,
    iamax: fn(i32, &FortranArray<T>, i32) -> i32,
    mut scale_column: impl FnMut(T, &mut [T]),
) -> Result<i32> {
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
    if m == 0 || n == 0 {
        return Ok(0);
    }

    let mu = m.unsigned_abs() as usize;
    let nu = n.unsigned_abs() as usize;
    let ldau = lda.unsigned_abs() as usize;
    let min_mn = mu.min(nu);
    let mut info: i32 = 0;

    for j in 0..min_mn {
        // Find the pivot: the largest-modulus entry of column j, rows j..m.
        let col_len = mu - j;
        let col_view = FortranArray::new(&a.get_data()[j * ldau + j..][..col_len], &[col_len]);
        let jp = j + (iamax(col_len as i32, &col_view, 1) - 1).unsigned_abs() as usize;
        ipiv.get_data_mut()[j] = (jp + 1) as i32;

        if a.get_data()[j * ldau + jp] != T::zero() {
            if jp != j {
                let a_data = a.get_data_mut();
                for k in 0..nu {
                    a_data.swap(j + k * ldau, jp + k * ldau);
                }
            }
            if j + 1 < mu {
                let ajj = a.get_data()[j * ldau + j];
                let rows = mu - j - 1;
                scale_column(ajj, &mut a.get_data_mut()[j * ldau + j + 1..][..rows]);
            }
        } else if info == 0 {
            info = (j + 1) as i32;
        }

        if j + 1 < min_mn {
            // Trailing-submatrix rank-1 update:
            // A(j+2:m, j+2:n) -= A(j+2:m, j+1) * A(j+1, j+2:n).
            let rows = mu - j - 1;
            // The multipliers are column `j`; the columns after it are updated: two disjoint halves.
            let (left, right) = a.get_data_mut().split_at_mut((j + 1) * ldau);
            let x = &left[j * ldau + j + 1..][..rows];
            for col in j + 1..nu {
                let base = (col - j - 1) * ldau;
                let y = right[base + j];
                if y != T::zero() {
                    // `x * y` and `y * x` are the same bits
                    crate::blas::dots::axpy_sub(&mut right[base + j + 1..][..rows], y, x);
                }
            }
        }
    }
    Ok(info)
}
