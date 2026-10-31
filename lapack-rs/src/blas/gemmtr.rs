//! Matrix-matrix product updating one triangle of a square result: `gemmtr`.
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! `gemmtr` computes the upper or lower triangle of
//! `C := alpha * op(A) * op(B) + beta * C` where `C` is `n` by `n`, `op(A)` is
//! `n` by `k` and `op(B)` is `k` by `n`.
//!
//! # Arguments
//! - `uplo`: The triangle of `C` that is referenced and updated.
//! - `transa`, `transb`: The forms of `op(A)` and `op(B)`.
//! - `n`, `k`: The dimensions; both must be `>= 0`.
//! - `alpha`, `beta`: The scalars.
//! - `a`, `lda`, `b`, `ldb`, `c`, `ldc`: The matrices and their leading
//!   dimensions.
//!
//! # Errors
//! Validates `uplo` through the type, `n` (4), `k` (5), `lda` (8), `ldb` (10)
//! and `ldc` (13).

#![allow(
    clippy::assign_op_pattern,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::too_many_arguments,
    clippy::float_cmp,
    clippy::many_single_char_names
)]

use fortran_array::prelude::*;
use num_core::complex::Complex;

use crate::error::{LapackError, Result};
use crate::options::{Trans, Uplo};

macro_rules! gemmtr_wrapper {
    ($(#[$doc:meta])* $name:ident, $t:ty) => {
        $(#[$doc])*
        ///
        /// # Errors
        ///
        /// This function validates its arguments.
        pub fn $name(
            uplo: Uplo,
            transa: Trans,
            transb: Trans,
            n: i32,
            k: i32,
            alpha: $t,
            a: &FortranArray<$t>,
            lda: i32,
            b: &FortranArray<$t>,
            ldb: i32,
            beta: $t,
            c: &mut FortranArray<$t>,
            ldc: i32,
        ) -> Result<()> {
            gemmtr(uplo, transa, transb, n, k, alpha, a, lda, b, ldb, beta, c, ldc)
        }
    };
}

gemmtr_wrapper!(
    /// Real Single Precision implementation of gemmtr
    sgemmtr,
    f32
);
gemmtr_wrapper!(
    /// Real Double Precision implementation of gemmtr
    dgemmtr,
    f64
);
gemmtr_wrapper!(
    /// Complex Single Precision implementation of gemmtr
    cgemmtr,
    Complex<f32>
);
gemmtr_wrapper!(
    /// Complex Double Precision implementation of gemmtr
    zgemmtr,
    Complex<f64>
);

fn gemmtr<T: Scalar + Number>(
    uplo: Uplo,
    transa: Trans,
    transb: Trans,
    n: i32,
    k: i32,
    alpha: T,
    a: &FortranArray<T>,
    lda: i32,
    b: &FortranArray<T>,
    ldb: i32,
    beta: T,
    c: &mut FortranArray<T>,
    ldc: i32,
) -> Result<()> {
    let nota = transa == Trans::NoTranspose;
    let notb = transb == Trans::NoTranspose;
    let conja = transa == Trans::ConjugateTranspose;
    let conjb = transb == Trans::ConjugateTranspose;
    let nrowa = if nota { n } else { k };
    let nrowb = if notb { k } else { n };
    let upper = uplo == Uplo::Upper;
    if n < 0 {
        return Err(LapackError::invalid_argument(4, "N must be non-negative"));
    } else if k < 0 {
        return Err(LapackError::invalid_argument(5, "K must be non-negative"));
    } else if lda < 1.max(nrowa) {
        return Err(LapackError::invalid_argument(8, "LDA is too small"));
    } else if ldb < 1.max(nrowb) {
        return Err(LapackError::invalid_argument(10, "LDB is too small"));
    } else if ldc < 1.max(n) {
        return Err(LapackError::invalid_argument(
            13,
            "LDC must be at least max(1, N)",
        ));
    }
    if n == 0 {
        return Ok(());
    }
    let (zero, one) = (T::zero(), T::one());
    let (lda, ldb, ldc) = (lda as usize, ldb as usize, ldc as usize);
    let (nu, ku) = (n as usize, k as usize);
    let ad = a.get_data();
    let bd = b.get_data();
    let cd = c.get_data_mut();
    let ai = |i: usize, j: usize| i + j * lda; // 0-based
    let bi = |i: usize, j: usize| i + j * ldb;
    let ci = |i: usize, j: usize| i + j * ldc;
    let range = |j: usize| if upper { (0, j + 1) } else { (j, nu) };
    let ca = |z: T| if conja { z.conjugate() } else { z };
    let cb = |z: T| if conjb { z.conjugate() } else { z };
    if alpha == zero {
        for j in 0..nu {
            let (lo, hi) = range(j);
            for i in lo..hi {
                cd[ci(i, j)] = if beta == zero {
                    zero
                } else {
                    beta * cd[ci(i, j)]
                };
            }
        }
        return Ok(());
    }
    if nota {
        // C(i,j) += (alpha * op(B)(l,j)) * A(i,l)
        for j in 0..nu {
            let (lo, hi) = range(j);
            if beta == zero {
                for i in lo..hi {
                    cd[ci(i, j)] = zero;
                }
            } else if beta != one {
                for i in lo..hi {
                    cd[ci(i, j)] = beta * cd[ci(i, j)];
                }
            }
            for l in 0..ku {
                let bl = if notb { bd[bi(l, j)] } else { cb(bd[bi(j, l)]) };
                let temp = alpha * bl;
                for i in lo..hi {
                    cd[ci(i, j)] = cd[ci(i, j)] + temp * ad[ai(i, l)];
                }
            }
        }
    } else {
        for j in 0..nu {
            let (lo, hi) = range(j);
            for i in lo..hi {
                let mut temp = zero;
                for l in 0..ku {
                    let bl = if notb { bd[bi(l, j)] } else { cb(bd[bi(j, l)]) };
                    temp = temp + ca(ad[ai(l, i)]) * bl;
                }
                cd[ci(i, j)] = if beta == zero {
                    alpha * temp
                } else {
                    alpha * temp + beta * cd[ci(i, j)]
                };
            }
        }
    }
    Ok(())
}
