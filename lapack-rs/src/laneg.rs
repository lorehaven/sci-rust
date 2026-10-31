//! Computes the Sturm count for a shifted `LDLᵀ` factorization of a
//! tridiagonal matrix.
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! `laneg` computes the Sturm count - the number of negative pivots
//! encountered while factoring `T - sigma*I = L*D*Lᵀ` - working directly
//! on the `L*D*Lᵀ` factors of `T` itself rather than forming `T`. The
//! Sturm count also equals the number of eigenvalues of `T` less than
//! `sigma`. Called from `*larrb` (not yet implemented in this crate).
//!
//! # Arguments
//! - `n`: The order of the matrix.
//! - `d`: The `n` diagonal entries of `D`.
//! - `lld`: The `n - 1` products `L(i)*L(i)*D(i)`.
//! - `sigma`: The shift amount in `T - sigma*I = L*D*Lᵀ`.
//! - `pivmin`: The minimum pivot in the Sturm sequence. Unread here: the
//!   reference's own docs say this routine relies on IEEE-754 Infinity/NaN
//!   propagation instead (`x/0` gives `Inf` for nonzero `x`, `Inf/Inf`
//!   gives `NaN`) and keeps `pivmin` only for architectures where that
//!   doesn't hold - which Rust's `f32`/`f64` always satisfy. Kept in the
//!   signature to mirror the reference.
//! - `r`: The twist index for the twisted factorization used to compute
//!   the count.
//!
//! # Note
//! The upper and lower sweeps process `d`/`lld` in `BLKLEN = 128`-sized
//! chunks with a NaN check after each chunk, only re-running a chunk
//! (substituting `1` for any `Inf/Inf` produced) if a `NaN` was actually
//! seen - the reference's own comment explains this is purely a latency
//! mitigation for architectures where `Inf`/`NaN` propagate slowly through
//! the pipeline, not a correctness requirement, so the chunk size has no
//! effect on the result. This function is part of the LAPACK library.

use fortran_array::prelude::*;

const BLKLEN: i32 = 128;

/// Real Single Precision implementation of `laneg`
#[must_use]
pub fn slaneg(
    n: i32,
    d: &FortranArray<f32>,
    lld: &FortranArray<f32>,
    sigma: f32,
    pivmin: f32,
    r: i32,
) -> i32 {
    let _ = pivmin;
    laneg(n, d, lld, sigma, r)
}

/// Real Double Precision implementation of `laneg`
#[must_use]
pub fn dlaneg(
    n: i32,
    d: &FortranArray<f64>,
    lld: &FortranArray<f64>,
    sigma: f64,
    pivmin: f64,
    r: i32,
) -> i32 {
    let _ = pivmin;
    laneg(n, d, lld, sigma, r)
}

fn laneg<T: Number + num_core::traits::Float>(
    n: i32,
    d: &FortranArray<T>,
    lld: &FortranArray<T>,
    sigma: T,
    r: i32,
) -> i32 {
    let zero = T::zero();
    let one = T::one();
    let mut negcnt = 0;

    // I) Upper part: L*D*Lᵀ - sigma*I = L+ * D+ * L+ᵀ.
    let mut t = -sigma;
    let mut bj = 1;
    while bj < r {
        let hi = (bj + BLKLEN - 1).min(r - 1);
        let mut neg1 = 0;
        let bsav = t;
        for j in bj..=hi {
            let dplus = d[j] + t;
            if dplus < zero {
                neg1 += 1;
            }
            let tmp = t / dplus;
            t = tmp * lld[j] - sigma;
        }
        if t.is_nan() {
            // A NaN should occur only with a zero pivot after an infinite
            // pivot; substituting 1 for T/DPLUS is the correct limit.
            neg1 = 0;
            t = bsav;
            for j in bj..=hi {
                let dplus = d[j] + t;
                if dplus < zero {
                    neg1 += 1;
                }
                let mut tmp = t / dplus;
                if tmp.is_nan() {
                    tmp = one;
                }
                t = tmp * lld[j] - sigma;
            }
        }
        negcnt += neg1;
        bj += BLKLEN;
    }

    // II) Lower part: L*D*Lᵀ - sigma*I = U- * D- * U-ᵀ.
    let mut p = d[n] - sigma;
    let mut bj = n - 1;
    while bj >= r {
        let lo = (bj - BLKLEN + 1).max(r);
        let mut neg2 = 0;
        let bsav = p;
        let mut j = bj;
        while j >= lo {
            let dminus = lld[j] + p;
            if dminus < zero {
                neg2 += 1;
            }
            let tmp = p / dminus;
            p = tmp * d[j] - sigma;
            j -= 1;
        }
        if p.is_nan() {
            neg2 = 0;
            p = bsav;
            let mut j = bj;
            while j >= lo {
                let dminus = lld[j] + p;
                if dminus < zero {
                    neg2 += 1;
                }
                let mut tmp = p / dminus;
                if tmp.is_nan() {
                    tmp = one;
                }
                p = tmp * d[j] - sigma;
                j -= 1;
            }
        }
        negcnt += neg2;
        bj -= BLKLEN;
    }

    // III) Twist index. t was shifted by sigma initially.
    let gamma = (t + sigma) + p;
    if gamma < zero {
        negcnt += 1;
    }
    negcnt
}
