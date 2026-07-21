//! Finds the index of the last non-zero row of a matrix.
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! `ilalr` returns the 1-based index of the last row of the `m` by `n` matrix
//! `A` that contains a non-zero entry. It is the row counterpart of
//! [`crate::ilalc`], used to trim trailing zero rows before a blocked
//! operation.
//!
//! The reference name encodes the precision: `ILASLR`/`ILADLR` for real,
//! `ILACLR`/`ILAZLR` for complex.
//!
//! # Arguments
//! - `m`: The number of rows of `A`.
//! - `n`: The number of columns of `A`.
//! - `a`: The `m` by `n` matrix `A`.
//! - `lda`: Leading dimension of `A`; carried by the array's shape and kept in
//!   the signature to mirror the reference.
//!
//! # Return value
//! The index of the last non-zero row, `0` if `m == 0` or if every row is
//! entirely zero.
//!
//! # Note
//! Unlike [`crate::ilalc`], a single column need not reach the bottom row, so
//! the routine walks up each column independently and takes the largest index
//! found across all of them. This function is part of the LAPACK library.

use fortran_array::prelude::*;

/// Real Single Precision implementation of ilalr
#[must_use]
pub fn ilaslr(m: i32, n: i32, a: &FortranArray<f32>, lda: i32) -> i32 {
    ilalr(m, n, a, lda)
}

/// Real Double Precision implementation of ilalr
#[must_use]
pub fn iladlr(m: i32, n: i32, a: &FortranArray<f64>, lda: i32) -> i32 {
    ilalr(m, n, a, lda)
}

/// Complex Single Precision implementation of ilalr
#[must_use]
pub fn ilaclr(m: i32, n: i32, a: &FortranArray<num::complex::Complex<f32>>, lda: i32) -> i32 {
    ilalr(m, n, a, lda)
}

/// Complex Double Precision implementation of ilalr
#[must_use]
pub fn ilazlr(m: i32, n: i32, a: &FortranArray<num::complex::Complex<f64>>, lda: i32) -> i32 {
    ilalr(m, n, a, lda)
}

fn ilalr<N: Number>(m: i32, n: i32, a: &FortranArray<N>, _lda: i32) -> i32 {
    let zero = N::zero();
    // An empty matrix has no non-zero row; the reference returns M (0).
    if m == 0 {
        return m;
    }
    // Fast path: if the last row has a non-zero corner it is the answer.
    if a[(m, 1)] != zero || a[(m, n)] != zero {
        return m;
    }
    // Otherwise walk up each column to its last non-zero row and take the
    // largest such index. The reference guards its access with `MAX(I, 1)`; the
    // short-circuit `i >= 1` below makes the same access safe without it.
    let mut result = 0;
    for j in 1..=n {
        let mut i = m;
        while i >= 1 && a[(i, j)] == zero {
            i -= 1;
        }
        result = result.max(i);
    }
    result
}
