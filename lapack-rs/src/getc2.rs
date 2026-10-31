//! Computes an LU factorization with complete pivoting of a general
//! `n`-by-`n` matrix (unblocked, Level 2).
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! `getc2` computes an LU factorization with **complete** pivoting (both
//! row and column interchanges, unlike [`crate::getf2`]'s partial
//! pivoting) of the `n`-by-`n` matrix `A`:
//!
//! ```text
//! A = P * L * U * Q
//! ```
//!
//! where `P` and `Q` are permutation matrices, `L` is unit lower
//! triangular, and `U` is upper triangular. Used by the generalized Schur
//! solvers ([`crate::gesc2`]) to solve small, possibly near-singular
//! systems robustly.
//!
//! # Arguments
//! - `n`: The order of `A`. `n >= 0`.
//! - `a`: The `n`-by-`n` matrix (mutable). On exit, the factors `L`/`U`;
//!   `L`'s unit diagonal is not stored. If a pivot `U(k,k)` would come out
//!   smaller than the singularity threshold `smin`, it is replaced by
//!   `smin` (a nonsingular perturbation), reported via the return value.
//! - `lda`: Leading dimension of `A`; carried by the array's shape and
//!   kept in the signature to mirror the reference (see
//!   [`crate::ilalr`]'s equivalent note).
//! - `ipiv`, `jpiv`: On exit, the row/column pivot indices, dimension `n`:
//!   row (resp. column) `i` was interchanged with row (resp. column)
//!   `ipiv[i]` (resp. `jpiv[i]`).
//!
//! # Returns
//! `0` on success. `k > 0` means `U(k,k)` was perturbed to `smin` because
//! it was smaller in magnitude - a numerical outcome, not a rejected
//! argument (the reference never validates its arguments here, matching
//! [`crate::laed6`]'s equivalent convention).
//!
//! # Note
//! The reference computes a `BIGNUM = ONE/SMLNUM` that is never referenced
//! again anywhere in the routine - dead code in the reference itself, so
//! not reproduced here (unlike the EBCDIC-style dead branches elsewhere in
//! this crate, this isn't a platform-specific alternative path, just an
//! unused local). The trailing-submatrix rank-1 update (the reference's
//! `GER`/`GERU` call) and the row/column swaps are written out directly
//! against `A`'s own storage rather than calling the public `ger`/`swap`
//! families, for the same reason documented on [`crate::getf2`]: the
//! operands are columns/rows of the very array being updated. The
//! sub-diagonal scale (`A(J,I) := A(J,I)/A(I,I)`) goes through
//! [`Scalar::fortran_div`] rather than plain division, for the same
//! bit-for-bit reason [`Scalar::fortran_div`] itself documents. This
//! function is part of the LAPACK library.

use fortran_array::prelude::*;

/// Real Single Precision implementation of `getc2`
#[must_use]
pub fn sgetc2(
    n: i32,
    a: &mut FortranArray<f32>,
    lda: i32,
    ipiv: &mut FortranArray<i32>,
    jpiv: &mut FortranArray<i32>,
) -> i32 {
    let eps = crate::lamch::slamch(crate::lamch::MachineParam::Precision);
    let safmin = crate::lamch::slamch(crate::lamch::MachineParam::SafeMin);
    getc2(n, a, lda, ipiv, jpiv, eps, safmin)
}

/// Real Double Precision implementation of `getc2`
#[must_use]
pub fn dgetc2(
    n: i32,
    a: &mut FortranArray<f64>,
    lda: i32,
    ipiv: &mut FortranArray<i32>,
    jpiv: &mut FortranArray<i32>,
) -> i32 {
    let eps = crate::lamch::dlamch(crate::lamch::MachineParam::Precision);
    let safmin = crate::lamch::dlamch(crate::lamch::MachineParam::SafeMin);
    getc2(n, a, lda, ipiv, jpiv, eps, safmin)
}

/// Complex Single Precision implementation of `getc2`
#[must_use]
pub fn cgetc2(
    n: i32,
    a: &mut FortranArray<num_core::complex::Complex<f32>>,
    lda: i32,
    ipiv: &mut FortranArray<i32>,
    jpiv: &mut FortranArray<i32>,
) -> i32 {
    let eps = crate::lamch::slamch(crate::lamch::MachineParam::Precision);
    let safmin = crate::lamch::slamch(crate::lamch::MachineParam::SafeMin);
    getc2(n, a, lda, ipiv, jpiv, eps, safmin)
}

/// Complex Double Precision implementation of `getc2`
#[must_use]
pub fn zgetc2(
    n: i32,
    a: &mut FortranArray<num_core::complex::Complex<f64>>,
    lda: i32,
    ipiv: &mut FortranArray<i32>,
    jpiv: &mut FortranArray<i32>,
) -> i32 {
    let eps = crate::lamch::dlamch(crate::lamch::MachineParam::Precision);
    let safmin = crate::lamch::dlamch(crate::lamch::MachineParam::SafeMin);
    getc2(n, a, lda, ipiv, jpiv, eps, safmin)
}

#[allow(clippy::too_many_arguments)]
fn getc2<T: Scalar<Real = R> + Number, R: RealScalar>(
    n: i32,
    a: &mut FortranArray<T>,
    _lda: i32,
    ipiv: &mut FortranArray<i32>,
    jpiv: &mut FortranArray<i32>,
    eps: R,
    safmin: R,
) -> i32 {
    let zero = R::zero();
    let mut info = 0;
    if n == 0 {
        return info;
    }

    let smlnum = safmin / eps;

    if n == 1 {
        ipiv[1] = 1;
        jpiv[1] = 1;
        if a[(1_i32, 1_i32)].modulus() < smlnum {
            info = 1;
            a[(1_i32, 1_i32)] = T::from_real(smlnum);
        }
        return info;
    }

    let mut smin = zero;
    for i in 1..n {
        // Find the largest-magnitude element in the trailing i..=n
        // submatrix.
        let mut xmax = zero;
        let mut ipv = i;
        let mut jpv = i;
        for jp in i..=n {
            for ip in i..=n {
                let m = a[(ip, jp)].modulus();
                if m >= xmax {
                    xmax = m;
                    ipv = ip;
                    jpv = jp;
                }
            }
        }
        if i == 1 {
            smin = (eps * xmax).max(smlnum);
        }

        // Swap rows i and ipv.
        if ipv != i {
            for k in 1..=n {
                let tmp = a[(ipv, k)];
                a[(ipv, k)] = a[(i, k)];
                a[(i, k)] = tmp;
            }
        }
        ipiv[i] = ipv;

        // Swap columns i and jpv.
        if jpv != i {
            for k in 1..=n {
                let tmp = a[(k, jpv)];
                a[(k, jpv)] = a[(k, i)];
                a[(k, i)] = tmp;
            }
        }
        jpiv[i] = jpv;

        if a[(i, i)].modulus() < smin {
            info = i;
            a[(i, i)] = T::from_real(smin);
        }
        let aii = a[(i, i)];
        for j in (i + 1)..=n {
            a[(j, i)] = a[(j, i)].fortran_div(aii);
        }

        // Trailing-submatrix rank-1 update:
        // A(i+1:n, i+1:n) -= A(i+1:n, i) * A(i, i+1:n).
        for col in (i + 1)..=n {
            let y = a[(i, col)];
            if y != T::zero() {
                for row in (i + 1)..=n {
                    let x = a[(row, i)];
                    a[(row, col)] -= x * y;
                }
            }
        }
    }

    if a[(n, n)].modulus() < smin {
        info = n;
        a[(n, n)] = T::from_real(smin);
    }

    ipiv[n] = n;
    jpiv[n] = n;
    info
}
