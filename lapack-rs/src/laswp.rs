//! Applies a series of row interchanges to a matrix.
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! `laswp` performs a series of row interchanges on `A`. One row interchange
//! is initiated for each of rows `k1` through `k2`, driven by `ipiv`.
//!
//! # Arguments
//! - `n`: The number of columns of `A`.
//! - `a`: The `lda` by `n` matrix (mutable). On exit, the permuted matrix.
//! - `lda`: Leading dimension of `A`.
//! - `k1`: The first element of `ipiv` for which a row interchange is done.
//! - `k2`: `k2 - k1 + 1` is the number of elements of `ipiv` for which a row
//!   interchange is done.
//! - `ipiv`: The pivot indices, dimension `k1 + (k2-k1)*abs(incx)`.
//!   `ipiv[k1 + (k-k1)*abs(incx)] = l` means rows `k` and `l` are
//!   interchanged. Only positions `k1` through `k1+(k2-k1)*abs(incx)` are
//!   read.
//! - `incx`: The stride between successive values of `ipiv` used. Negative
//!   applies the pivots in reverse order. `0` is a no-op.
//!
//! # Note
//! Reference LAPACK processes the row swaps in blocks of 32 columns for
//! cache locality. That blocking changes nothing about *which* elements move
//! where — it is a pure memory-access reordering of independent swaps, not
//! an arithmetic computation, so this port does the same swaps in a single
//! pass per row without reproducing the blocking; the result is identical.
//! This function is part of the LAPACK library.

use fortran_array::prelude::*;

/// Real Single Precision implementation of laswp
pub fn slaswp(
    n: i32,
    a: &mut impl AsMatMut<f32>,
    lda: i32,
    k1: i32,
    k2: i32,
    ipiv: &impl AsMat<i32>,
    incx: i32,
) {
    laswp(n, a, lda, k1, k2, ipiv, incx);
}

/// Real Double Precision implementation of laswp
pub fn dlaswp(
    n: i32,
    a: &mut impl AsMatMut<f64>,
    lda: i32,
    k1: i32,
    k2: i32,
    ipiv: &impl AsMat<i32>,
    incx: i32,
) {
    laswp(n, a, lda, k1, k2, ipiv, incx);
}

/// Complex Single Precision implementation of laswp
pub fn claswp(
    n: i32,
    a: &mut impl AsMatMut<num_core::complex::Complex<f32>>,
    lda: i32,
    k1: i32,
    k2: i32,
    ipiv: &impl AsMat<i32>,
    incx: i32,
) {
    laswp(n, a, lda, k1, k2, ipiv, incx);
}

/// Complex Double Precision implementation of laswp
pub fn zlaswp(
    n: i32,
    a: &mut impl AsMatMut<num_core::complex::Complex<f64>>,
    lda: i32,
    k1: i32,
    k2: i32,
    ipiv: &impl AsMat<i32>,
    incx: i32,
) {
    laswp(n, a, lda, k1, k2, ipiv, incx);
}

/// Generic kernel, shared by all four precisions: pure data movement, no
/// arithmetic, so one function serves real and complex alike.
pub(crate) fn laswp<N: Number>(
    n: i32,
    a: &mut impl AsMatMut<N>,
    lda: i32,
    k1: i32,
    k2: i32,
    ipiv: &impl AsMat<i32>,
    incx: i32,
) {
    let a = &mut a.as_mat_mut();
    let ipiv = &ipiv.as_mat();
    if incx == 0 {
        return;
    }
    let (ix0, i1, i2, inc) = if incx > 0 {
        (k1, k1, k2, 1)
    } else {
        (k1 + (k1 - k2) * incx, k2, k1, -1)
    };
    let nu = n.unsigned_abs() as usize;
    let ldau = lda.unsigned_abs() as usize;
    let a_data = a.get_data_mut();
    let mut ix = ix0;
    let mut i = i1;
    loop {
        if inc > 0 {
            if i > i2 {
                break;
            }
        } else if i < i2 {
            break;
        }
        let ip = ipiv[ix];
        if ip != i {
            let i0 = (i - 1).unsigned_abs() as usize;
            let ip0 = (ip - 1).unsigned_abs() as usize;
            for k in 0..nu {
                a_data.swap(i0 + k * ldau, ip0 + k * ldau);
            }
        }
        ix += incx;
        i += inc;
    }
}
