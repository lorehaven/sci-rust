//! Performs reciprocal diagonal scaling on a matrix.
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! `larscl2` performs a reciprocal diagonal scaling on a matrix:
//! `x <- inv(D) * x`
//! where the diagonal matrix `D` is stored as a vector.
//!
//! Eventually to be replaced by `BLAS_sge_diag_scale` in the new BLAS standard.
//!
//! # Arguments
//! - `m`: The number of rows of `D` and `X`. Must be `>= 0`.
//! - `n`: The number of columns of `X`. Must be `>= 0`.
//! - `d`: Diagonal matrix `D`, stored as a vector of length `m`.
//! - `x`: On entry, the matrix to be scaled by `D` (mutable, shape `[ldx, n]`). On exit, the scaled matrix.
//! - `ldx`: The leading dimension of the matrix `X`. Must be `>= m`.
//!
//! # Note
//! This function is part of the LAPACK library.

use fortran_array::prelude::*;

use crate::error::{LapackError, Result};

/// Real Single Precision implementation of larscl2///
/// # Errors
///
/// Returns [`LapackError`] if `ldx < m`, or if `d` or `x` are too short for
/// the requested dimensions. The reference performs no such checks; see the
/// note on the private kernel.
pub fn slarscl2(
    m: i32,
    n: i32,
    d: &FortranArray<f32>,
    x: &mut FortranArray<f32>,
    ldx: i32,
) -> Result<()> {
    larscl2(m, n, d, x, ldx)
}

/// Real Double Precision implementation of larscl2///
/// # Errors
///
/// Returns [`LapackError`] if `ldx < m`, or if `d` or `x` are too short for
/// the requested dimensions. The reference performs no such checks; see the
/// note on the private kernel.
pub fn dlarscl2(
    m: i32,
    n: i32,
    d: &FortranArray<f64>,
    x: &mut FortranArray<f64>,
    ldx: i32,
) -> Result<()> {
    larscl2(m, n, d, x, ldx)
}

/// Complex Single Precision implementation of larscl2
///
/// Note that `d` is *real* even though `x` is complex, matching the reference
/// `CLARSCL2`, which declares `REAL D( * )` against `COMPLEX X( LDX, * )`.///
/// # Errors
///
/// Returns [`LapackError`] if `ldx < m`, or if `d` or `x` are too short for
/// the requested dimensions. The reference performs no such checks; see the
/// note on the private kernel.
pub fn clarscl2(
    m: i32,
    n: i32,
    d: &FortranArray<f32>,
    x: &mut FortranArray<num_core::complex::Complex<f32>>,
    ldx: i32,
) -> Result<()> {
    larscl2(m, n, d, x, ldx)
}

/// Complex Double Precision implementation of larscl2
///
/// Note that `d` is *real* even though `x` is complex, matching the reference
/// `ZLARSCL2`, which declares `DOUBLE PRECISION D( * )` against
/// `COMPLEX*16 X( LDX, * )`.///
/// # Errors
///
/// Returns [`LapackError`] if `ldx < m`, or if `d` or `x` are too short for
/// the requested dimensions. The reference performs no such checks; see the
/// note on the private kernel.
pub fn zlarscl2(
    m: i32,
    n: i32,
    d: &FortranArray<f64>,
    x: &mut FortranArray<num_core::complex::Complex<f64>>,
    ldx: i32,
) -> Result<()> {
    larscl2(m, n, d, x, ldx)
}

/// The scaling vector `d` has its own element type `R`: LAPACK scales a
/// complex matrix by a *real* diagonal, so `R` is not always `N`.
fn larscl2<N, R>(
    m: i32,
    n: i32,
    d: &FortranArray<R>,
    x: &mut FortranArray<N>,
    ldx: i32,
) -> Result<()>
where
    N: Number + core::ops::DivAssign<R>,
    R: Number,
{
    // The reference performs no argument validation at all -- SLARSCL2 has no
    // INFO and never calls XERBLA. These checks are a deliberate strengthening
    // over it, catching a caller mistake that would otherwise read past the
    // end of an array. Argument positions follow the reference's numbering.
    if ldx < m {
        return Err(LapackError::invalid_argument(5, "LDX must be at least M"));
    }
    if d.len() < m.to_usize() {
        return Err(LapackError::invalid_argument(
            3,
            "D must hold at least M elements",
        ));
    }
    if x.len() < (ldx * n).to_usize() {
        return Err(LapackError::invalid_argument(
            4,
            "X must hold at least LDX*N elements",
        ));
    }

    // Column j of X is contiguous and every row is divided by the same D(i), so
    // slice iteration (which the optimiser vectorises) replaces the per-element
    // indexing without changing any division.
    let mu = m.unsigned_abs() as usize;
    let ldxu = ldx.unsigned_abs() as usize;
    let d_data = &d.get_data()[..mu];
    let x_data = x.get_data_mut();
    for j in 0..n.unsigned_abs() as usize {
        let off = j * ldxu;
        for (xi, &di) in x_data[off..off + mu].iter_mut().zip(d_data) {
            *xi /= di;
        }
    }
    Ok(())
}
