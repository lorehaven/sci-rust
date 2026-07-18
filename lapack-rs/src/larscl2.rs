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

/// Real Single Precision implementation of larscl2
pub fn slarscl2(
    m: i32,
    n: i32, d: &FortranArray<f32>,
    x: &mut FortranArray<f32>,
    ldx: i32,
) {
    larscl2(m, n, d, x, ldx);
}

/// Real Double Precision implementation of larscl2
pub fn dlarscl2(
    m: i32,
    n: i32,
    d: &FortranArray<f64>,
    x: &mut FortranArray<f64>,
    ldx: i32,
) {
    larscl2(m, n, d, x, ldx);
}

/// Complex Single Precision implementation of larscl2
///
/// Note that `d` is *real* even though `x` is complex, matching the reference
/// `CLARSCL2`, which declares `REAL D( * )` against `COMPLEX X( LDX, * )`.
pub fn clarscl2(
    m: i32,
    n: i32,
    d: &FortranArray<f32>,
    x: &mut FortranArray<num::complex::Complex<f32>>,
    ldx: i32,
) {
    larscl2(m, n, d, x, ldx);
}

/// Complex Double Precision implementation of larscl2
///
/// Note that `d` is *real* even though `x` is complex, matching the reference
/// `ZLARSCL2`, which declares `DOUBLE PRECISION D( * )` against
/// `COMPLEX*16 X( LDX, * )`.
pub fn zlarscl2(
    m: i32,
    n: i32,
    d: &FortranArray<f64>,
    x: &mut FortranArray<num::complex::Complex<f64>>,
    ldx: i32,
) {
    larscl2(m, n, d, x, ldx);
}

/// The scaling vector `d` has its own element type `R`: LAPACK scales a
/// complex matrix by a *real* diagonal, so `R` is not always `N`.
fn larscl2<N, R>(
    m: i32,
    n: i32,
    d: &FortranArray<R>,
    x: &mut FortranArray<N>,
    ldx: i32,
)
where
    N: Number + core::ops::DivAssign<R>,
    R: Number,
{
    assert!(d.len() >= m.to_usize(), "Diagonal vector d length must be at least m");
    assert!(x.len() >= (ldx * n).to_usize(), "Matrix x length must be at least ldx * n");
    assert!(ldx >= m, "Leading dimension ldx must be at least m");

    for j in 1..=n {
        for i in 1..=m {
            x[(i, j)] /= d[i];
        }
    }
}
