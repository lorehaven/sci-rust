//! Rearranges rows of a matrix as specified by a permutation vector.
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! `lapmr` rearranges the rows of the M by N matrix X as specified
//! by the permutation K(1),K(2),...,K(M) of the integers 1,...,M.
//!
//! If `forwrd = true`, forward permutation:
//! ```text
//! X(K(I),*) is moved to X(I,*) for I = 1,2,...,M.
//! ```
//!
//! If `forwrd = false`, backward permutation:
//! ```text
//! X(I,*) is moved to X(K(I),*) for I = 1,2,...,M.
//! ```
//!
//! # Arguments
//! - `forwrd`: `true` for forward permutation, `false` for backward permutation.
//! - `m`: The number of rows of the matrix X. Must be `>= 0`.
//! - `n`: The number of columns of the matrix X. Must be `>= 0`.
//! - `x`: On entry, the M by N matrix X (mutable, shape `[ldx, n]`). On exit, contains the permuted matrix X.
//! - `ldx`: The leading dimension of the array X. Must be `>= max(1, M)`.
//! - `k`: On entry, contains the permutation vector (mutable, length M). Used as internal workspace, but reset to its original value on output.
//!
//! # Note
//! This function is part of the LAPACK library.

use fortran_array::prelude::*;

/// Real Single Precision implementation of lapmr
pub fn slapmr(
    forwrd: bool,
    m: i32,
    n: i32,
    x: &mut FortranArray<f32>,
    ldx: i32,
    k: &mut FortranArray<i32>,
) {
    lapmr(forwrd, m, n, x, ldx, k);
}

/// Real Double Precision implementation of lapmr
pub fn dlapmr(
    forwrd: bool,
    m: i32,
    n: i32,
    x: &mut FortranArray<f64>,
    ldx: i32,
    k: &mut FortranArray<i32>,
) {
    lapmr(forwrd, m, n, x, ldx, k);
}

/// Complex Single Precision implementation of lapmr
pub fn clapmr(
    forwrd: bool,
    m: i32,
    n: i32,
    x: &mut FortranArray<num_core::complex::Complex<f32>>,
    ldx: i32,
    k: &mut FortranArray<i32>,
) {
    lapmr(forwrd, m, n, x, ldx, k);
}

/// Complex Double Precision implementation of lapmr
pub fn zlapmr(
    forwrd: bool,
    m: i32,
    n: i32,
    x: &mut FortranArray<num_core::complex::Complex<f64>>,
    ldx: i32,
    k: &mut FortranArray<i32>,
) {
    lapmr(forwrd, m, n, x, ldx, k);
}

fn lapmr<N: Number>(
    forwrd: bool,
    m: i32,
    n: i32,
    x: &mut FortranArray<N>,
    _ldx: i32,
    k: &mut FortranArray<i32>,
) {
    // Early return for a trivial case
    if m <= 1 {
        return;
    }

    // Negate all elements of K to mark them as unprocessed
    for i in 1..=m {
        k[i] = -k[i];
    }

    if forwrd {
        // Forward permutation: X(K(I),*) is moved to X(I,*)

        for i in 1..=m {
            // Skip if this element has already been processed
            if k[i] > 0 {
                continue;
            }

            // Start of a permutation cycle
            let mut j = i;
            k[j] = -k[j];
            let mut in_idx = k[j];

            // Follow the cycle
            loop {
                if k[in_idx] > 0 {
                    break;
                }

                // Swap rows j and in_idx
                for jj in 1..=n {
                    let temp = x[(j, jj)];
                    x[(j, jj)] = x[(in_idx, jj)];
                    x[(in_idx, jj)] = temp;
                }

                // Mark as processed and move to next in cycle
                k[in_idx] = -k[in_idx];
                j = in_idx;
                in_idx = k[in_idx];
            }
        }
    } else {
        // Backward permutation: X(I,*) is moved to X(K(I),*)

        for i in 1..=m {
            // Skip if this element has already been processed
            if k[i] > 0 {
                continue;
            }

            k[i] = -k[i];
            let mut j = k[i];

            // Follow the cycle
            loop {
                if j == i {
                    break;
                }

                // Swap rows i and j
                for jj in 1..=n {
                    let temp = x[(i, jj)];
                    x[(i, jj)] = x[(j, jj)];
                    x[(j, jj)] = temp;
                }

                // Mark as processed and move to next in cycle
                k[j] = -k[j];
                j = k[j];
            }
        }
    }
}
