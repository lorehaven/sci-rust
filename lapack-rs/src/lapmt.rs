//! Rearranges columns of a matrix as specified by a permutation vector.
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! `lapmt` rearranges the columns of the M by N matrix X as specified
//! by the permutation K(1),K(2),...,K(N) of the integers 1,...,N. The
//! column counterpart of [`crate::lapmr`], which permutes rows; both
//! follow the same in-place cycle-following algorithm, sign-flipping each
//! `K` entry as it's visited and restoring it afterward.
//!
//! If `forwrd = true`, forward permutation:
//! ```text
//! X(*,K(J)) is moved to X(*,J) for J = 1,2,...,N.
//! ```
//!
//! If `forwrd = false`, backward permutation:
//! ```text
//! X(*,J) is moved to X(*,K(J)) for J = 1,2,...,N.
//! ```
//!
//! # Arguments
//! - `forwrd`: `true` for forward permutation, `false` for backward permutation.
//! - `m`: The number of rows of the matrix X. Must be `>= 0`.
//! - `n`: The number of columns of the matrix X. Must be `>= 0`.
//! - `x`: On entry, the M by N matrix X (mutable, shape `[ldx, n]`). On exit, contains the permuted matrix X.
//! - `ldx`: The leading dimension of the array X. Must be `>= max(1, M)`.
//! - `k`: On entry, contains the permutation vector (mutable, length N). Used as internal workspace, but reset to its original value on output.
//!
//! # Note
//! This function is part of the LAPACK library.

use fortran_array::prelude::*;

/// Real Single Precision implementation of lapmt
pub fn slapmt(
    forwrd: bool,
    m: i32,
    n: i32,
    x: &mut FortranArray<f32>,
    ldx: i32,
    k: &mut FortranArray<i32>,
) {
    lapmt(forwrd, m, n, x, ldx, k);
}

/// Real Double Precision implementation of lapmt
pub fn dlapmt(
    forwrd: bool,
    m: i32,
    n: i32,
    x: &mut FortranArray<f64>,
    ldx: i32,
    k: &mut FortranArray<i32>,
) {
    lapmt(forwrd, m, n, x, ldx, k);
}

/// Complex Single Precision implementation of lapmt
pub fn clapmt(
    forwrd: bool,
    m: i32,
    n: i32,
    x: &mut FortranArray<num_core::complex::Complex<f32>>,
    ldx: i32,
    k: &mut FortranArray<i32>,
) {
    lapmt(forwrd, m, n, x, ldx, k);
}

/// Complex Double Precision implementation of lapmt
pub fn zlapmt(
    forwrd: bool,
    m: i32,
    n: i32,
    x: &mut FortranArray<num_core::complex::Complex<f64>>,
    ldx: i32,
    k: &mut FortranArray<i32>,
) {
    lapmt(forwrd, m, n, x, ldx, k);
}

fn lapmt<N: Number>(
    forwrd: bool,
    m: i32,
    n: i32,
    x: &mut FortranArray<N>,
    _ldx: i32,
    k: &mut FortranArray<i32>,
) {
    if n <= 1 {
        return;
    }

    // Negate all elements of K to mark them as unprocessed.
    for j in 1..=n {
        k[j] = -k[j];
    }

    if forwrd {
        // Forward permutation: X(*,K(J)) is moved to X(*,J).
        for i in 1..=n {
            if k[i] > 0 {
                continue;
            }

            let mut j = i;
            k[j] = -k[j];
            let mut in_idx = k[j];

            loop {
                if k[in_idx] > 0 {
                    break;
                }

                for ii in 1..=m {
                    let temp = x[(ii, j)];
                    x[(ii, j)] = x[(ii, in_idx)];
                    x[(ii, in_idx)] = temp;
                }

                k[in_idx] = -k[in_idx];
                j = in_idx;
                in_idx = k[in_idx];
            }
        }
    } else {
        // Backward permutation: X(*,J) is moved to X(*,K(J)).
        for i in 1..=n {
            if k[i] > 0 {
                continue;
            }

            k[i] = -k[i];
            let mut j = k[i];

            loop {
                if j == i {
                    break;
                }

                for ii in 1..=m {
                    let temp = x[(ii, i)];
                    x[(ii, i)] = x[(ii, j)];
                    x[(ii, j)] = temp;
                }

                k[j] = -k[j];
                j = k[j];
            }
        }
    }
}
